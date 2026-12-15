"""On-screen feedback for pointer control: state tracking and the HUD process.

``FeedbackState`` turns the executor's ``pointer_state`` / ``pointer_debug``
messages into one display state; ``ScreenFeedback`` runs the HUD
(``overlay/hud.py``, system Python + GTK layer-shell) as a helper process and
feeds it. Without Wayland, without the HUD's dependencies or when the helper
dies, it switches itself off and the app carries on.

CODEMAP:
- FeedbackState: update(message) -> Optional[dict]  (only on a change)
- ScreenFeedback: handle(message), close()
"""

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from .common.logging import setup_logger

logger = setup_logger(__name__)

HUD_SCRIPT = Path(__file__).parent / "overlay" / "hud.py"


class FeedbackState:
    """Display state derived from the executor's messages (pure logic)."""

    def __init__(self) -> None:
        self.engaged = False
        self._gated = False  # pointer_state messages seen: an engage gesture is in use
        self._current: Dict[str, Any] = {"state": "idle", "progress": 0.0}

    def _set(self, state: str, progress: float = 0.0) -> Optional[Dict[str, Any]]:
        new = {"state": state, "progress": round(progress, 2)}
        if new == self._current:
            return None
        self._current = new
        return new

    def update(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The new display state if this message changes it, else None."""
        kind = message.get("type")
        if kind == "pointer_state":
            self._gated = True
            was_engaged = self.engaged
            self.engaged = bool(message.get("engaged"))
            if self.engaged:
                if was_engaged:
                    return None  # a heartbeat repeating "engaged": keep the tracker-derived state
                return self._set("engaged")
            progress = float(message.get("progress", 0.0))
            if progress > 0:
                return self._set("holding", progress)
            return self._set("released" if was_engaged else "idle")
        if kind == "pointer_debug":
            if not self._gated:
                # Always-on pointer (action.require_engage = false): no pointer_state is ever
                # sent. The pointer is in use exactly while the tracker is active.
                if not message.get("active"):
                    return self._set("idle")
                return self._set("pressed" if message.get("button") else "engaged")
            if self.engaged:
                if not message.get("active") or message.get("status") == "coast":
                    return self._set("lost")
                return self._set("pressed" if message.get("button") else "engaged")
        return None


def find_system_python() -> Optional[str]:
    """A Python that can import GTK (the backend's virtualenv cannot)."""
    for candidate in ("/usr/bin/python3", shutil.which("python3")):
        if not candidate or not os.path.exists(candidate):
            continue
        probe = (
            "import gi; gi.require_version('Gtk','3.0'); gi.require_version('GtkLayerShell','0.1');"
            "from gi.repository import Gtk, GtkLayerShell"
        )
        try:
            if subprocess.run([candidate, "-c", probe], capture_output=True, timeout=10).returncode == 0:
                return candidate
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


class ScreenFeedback:
    """Runs the HUD helper and feeds it. Writing happens on its own thread, so a HUD that stops
    reading its stdin can never stall the hand-processing thread that calls handle()."""

    MAX_PENDING = 16  # updates waiting for the writer; the oldest are dropped (each is a full state)

    def __init__(self, position: str = "top-right", command: Optional[List[str]] = None) -> None:
        """
        Args:
            position: Corner/edge of the HUD (see overlay/hud.py).
            command: Override for the helper command (tests).
        """
        self._state = FeedbackState()
        self._proc: Optional[subprocess.Popen] = None
        self._cond = threading.Condition()
        self._pending: Deque[bytes] = deque(maxlen=self.MAX_PENDING)
        self._closed = False
        self._writer: Optional[threading.Thread] = None
        self.enabled = False
        if command is None:
            if not os.environ.get("WAYLAND_DISPLAY"):
                logger.info("Screen feedback off: not a Wayland session")
                return
            python = find_system_python()
            if python is None:
                logger.info("Screen feedback off: PyGObject/GTK layer-shell not found for the system Python")
                return
            command = [python, str(HUD_SCRIPT), "--position", position]
        try:
            self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        except OSError as e:
            logger.warning(f"Screen feedback off: cannot start the HUD ({e})")
            return
        self.enabled = True
        self._writer = threading.Thread(target=self._write_loop, name="HudWriter", daemon=True)
        self._writer.start()
        logger.info(f"Screen feedback HUD started (pid {self._proc.pid}, {position})")

    def handle(self, message: Dict[str, Any]) -> None:
        """Feed an executor message (cheap and never blocks; ignores anything unrelated)."""
        if not self.enabled:
            return
        new = self._state.update(message)
        if new is None:
            return
        proc = self._proc
        if proc is None or proc.poll() is not None:
            logger.warning("Screen feedback off: the HUD exited")
            self.enabled = False
            return
        with self._cond:
            self._pending.append((json.dumps(new) + "\n").encode())
            self._cond.notify()

    def _write_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                data = self._pending.popleft()
            proc = self._proc
            try:
                proc.stdin.write(data)  # may block if the HUD stops reading: only this thread waits
                proc.stdin.flush()
            except (OSError, ValueError, AttributeError) as e:
                if not self._closed:
                    logger.warning(f"Screen feedback off: {e}")
                    self.enabled = False
                return

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self.enabled = False
            self._cond.notify_all()
        proc, self._proc = self._proc, None
        if proc is None:
            return
        writer = self._writer
        if writer is not None:
            writer.join(timeout=0.5)
        try:
            if writer is not None and writer.is_alive():
                proc.kill()  # the HUD is not reading; killing also unblocks the writer
            else:
                proc.stdin.close()
                proc.wait(timeout=2)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            proc.kill()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
