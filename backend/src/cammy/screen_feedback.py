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
from typing import Any, Dict, List, Optional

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
    def __init__(self, position: str = "top-right", command: Optional[List[str]] = None) -> None:
        """
        Args:
            position: Corner/edge of the HUD (see overlay/hud.py).
            command: Override for the helper command (tests).
        """
        self._state = FeedbackState()
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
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
            self._proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, bufsize=1
            )
        except OSError as e:
            logger.warning(f"Screen feedback off: cannot start the HUD ({e})")
            return
        self.enabled = True
        logger.info(f"Screen feedback HUD started (pid {self._proc.pid}, {position})")

    def handle(self, message: Dict[str, Any]) -> None:
        """Feed an executor message (cheap; ignores anything unrelated)."""
        if not self.enabled:
            return
        new = self._state.update(message)
        if new is None:
            return
        with self._lock:
            proc = self._proc
            if proc is None:
                return
            try:
                if proc.poll() is not None:
                    raise BrokenPipeError(f"HUD exited with {proc.returncode}")
                proc.stdin.write(json.dumps(new) + "\n")
                proc.stdin.flush()
            except (OSError, ValueError, BrokenPipeError) as e:
                logger.warning(f"Screen feedback off: {e}")
                self.enabled = False
                self._proc = None

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            self.enabled = False
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
