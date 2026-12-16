"""Action executor module for executing actions based on gestures.

This module handles:
- Gesture to action mapping
- Action execution (keyboard, webhook, shell)
- Debouncing to prevent repeated triggers

CODEMAP:
- ActionExecutor: Execute actions based on gesture mappings
- ActionMapper: Map gestures to actions
- KeyPressAction: Keyboard press action
- WebhookAction: HTTP webhook action
- ShellAction: Shell command action
"""

import math
import os
import time
import threading
import json
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Deque, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .common.logging import setup_logger
from .common.trajectory import FingerTracker
from .common.engage import EngageGate
from .common.types import (
    Action,
    ActionType,
    DetectedHand,
    GestureType,
    GESTURE_ACTION_MAPPING,
)
from .common.keys import key_events, parse_combo
from .common.keyboard_layout import LayoutKeys
from .common.commands import CommandDef, CommandsManager


logger = setup_logger(__name__)


# Try to import optional dependencies
def _check_pyautogui():
    """Check if pyautogui is available."""
    try:
        import pyautogui

        # Try to access a function to trigger any runtime errors
        _ = pyautogui.FAILSAFE
        return True
    except (ImportError, Exception):
        return False


def _check_requests():
    """Check if requests is available."""
    try:
        import requests

        return True
    except ImportError:
        return False


PYAUTOGUI_AVAILABLE = _check_pyautogui()
REQUESTS_AVAILABLE = _check_requests()


class ActionResult(Enum):
    """Action execution result."""

    SUCCESS = "success"
    FAILURE = "failure"
    SKIP = "skip"


@dataclass
class ActionConfig:
    """Configuration for a specific action."""

    action_type: ActionType
    action_name: str
    payload: Dict[str, Any]
    cooldown_ms: int = 1000
    label: str = ""
    command_type: str = "keypress"


class ActionMapper:
    """Maps gestures to actions based on configuration."""

    DEFAULT_MAPPING: Dict[GestureType, str] = {
        GestureType.FIST: "media_pause",
        GestureType.OPEN_PALM: "media_play",
        GestureType.THUMBS_UP: "volume_up",
        GestureType.THUMBS_DOWN: "volume_down",
        GestureType.PEACE: "media_next",
    }

    def __init__(
        self,
        mapping: Optional[Dict[GestureType, str]] = None,
        commands_manager: Optional[CommandsManager] = None,
    ):
        """Initialize action mapper.

        Args:
            mapping: Custom gesture to action name mapping (in-memory, for tests)
            commands_manager: Persistent command store; used when provided
        """
        self._commands_manager = commands_manager
        if commands_manager is not None:
            # Persist-backed path: ignore in-memory `mapping` arg
            self._mapping: Optional[Dict[GestureType, str]] = None
            self._action_configs: Optional[Dict[str, ActionConfig]] = None
        else:
            self._mapping = mapping or dict(self.DEFAULT_MAPPING)
            self._action_configs = {}
            self._load_default_configs()

    # ------------------------------------------------------------------ private helpers

    def _gesture_key_to_type(self, key: str) -> Optional[GestureType]:
        try:
            return GestureType[key.upper()]
        except KeyError:
            return None

    def _cmd_to_action_config(self, cmd: CommandDef) -> ActionConfig:
        """Convert a CommandDef to an ActionConfig."""
        cmd_type = cmd.type
        # Resolve ActionType for legacy routing (best-effort)
        action_type_map: Dict[str, ActionType] = {
            "media_play":  ActionType.MEDIA_PLAY,
            "media_pause": ActionType.MEDIA_PAUSE,
            "media_next":  ActionType.MEDIA_NEXT,
            "media_prev":  ActionType.MEDIA_PREV,
            "volume_up":   ActionType.VOLUME_UP,
            "volume_down": ActionType.VOLUME_DOWN,
            "volume_mute": ActionType.VOLUME_MUTE,
        }
        if cmd_type == "webhook":
            action_type = ActionType.WEBHOOK
        elif cmd_type == "shell":
            action_type = ActionType.SHELL
        else:
            action_type = action_type_map.get(cmd.name, ActionType.MEDIA_PLAY)
        return ActionConfig(
            action_type=action_type,
            action_name=cmd.name,
            payload=cmd.payload,
            cooldown_ms=cmd.cooldown_ms,
            label=cmd.label,
            command_type=cmd_type,
        )

    def _load_default_configs(self) -> None:
        """Load default action configurations (in-memory path only)."""
        assert self._action_configs is not None
        self._action_configs = {
            "media_play": ActionConfig(
                action_type=ActionType.MEDIA_PLAY,
                action_name="media_play",
                payload={"key": "play"},
                label="Play",
                command_type="keypress",
            ),
            "media_pause": ActionConfig(
                action_type=ActionType.MEDIA_PAUSE,
                action_name="media_pause",
                payload={"key": "play"},
                label="Pause",
                command_type="keypress",
            ),
            "media_next": ActionConfig(
                action_type=ActionType.MEDIA_NEXT,
                action_name="media_next",
                payload={"key": "nexttrack"},
                label="Next Track",
                command_type="keypress",
            ),
            "media_prev": ActionConfig(
                action_type=ActionType.MEDIA_PREV,
                action_name="media_prev",
                payload={"key": "prevtrack"},
                label="Prev Track",
                command_type="keypress",
            ),
            "volume_up": ActionConfig(
                action_type=ActionType.VOLUME_UP,
                action_name="volume_up",
                payload={"key": "volumeup", "count": 2},
                label="Volume Up",
                command_type="keypress",
            ),
            "volume_down": ActionConfig(
                action_type=ActionType.VOLUME_DOWN,
                action_name="volume_down",
                payload={"key": "volumedown", "count": 2},
                label="Volume Down",
                command_type="keypress",
            ),
            "volume_mute": ActionConfig(
                action_type=ActionType.VOLUME_MUTE,
                action_name="volume_mute",
                payload={"key": "volumemute"},
                label="Mute",
                command_type="keypress",
            ),
        }

    # ------------------------------------------------------------------ public API

    def set_mapping(self, gesture: GestureType, action_name: str) -> None:
        """Set gesture to action mapping."""
        if self._commands_manager is not None:
            self._commands_manager.set_gesture_mapping(gesture.name.lower(), action_name)
        else:
            assert self._mapping is not None
            self._mapping[gesture] = action_name

    def remove_mapping(self, gesture: GestureType) -> None:
        """Remove a gesture's mapping (the gesture then triggers nothing)."""
        if self._commands_manager is not None:
            self._commands_manager.remove_gesture_mapping(gesture.name.lower())
        else:
            assert self._mapping is not None
            self._mapping.pop(gesture, None)

    def get_action(self, gesture: GestureType) -> Optional[ActionConfig]:
        """Get action config for a gesture."""
        if self._commands_manager is not None:
            mappings = self._commands_manager.get_gesture_mappings()
            action_name = mappings.get(gesture.name.lower())
            if not action_name:
                return None
            cmd = self._commands_manager.get_command(action_name)
            if cmd is None:
                return None
            return self._cmd_to_action_config(cmd)
        else:
            assert self._mapping is not None and self._action_configs is not None
            action_name = self._mapping.get(gesture)
            if action_name:
                return self._action_configs.get(action_name)
            return None

    def update_action_config(self, action_name: str, config: ActionConfig) -> None:
        """Update action configuration (in-memory path only; use CommandsManager for persistence)."""
        if self._action_configs is not None:
            self._action_configs[action_name] = config

    def get_all_mappings(self) -> Dict[GestureType, str]:
        """Get all gesture mappings as GestureType→action_name dict."""
        if self._commands_manager is not None:
            result: Dict[GestureType, str] = {}
            for gesture_key, action_name in self._commands_manager.get_gesture_mappings().items():
                g = self._gesture_key_to_type(gesture_key)
                if g is not None:
                    result[g] = action_name
            return result
        assert self._mapping is not None
        return self._mapping.copy()

    def get_all_actions(self) -> Dict[str, ActionConfig]:
        """Get all action configurations."""
        if self._commands_manager is not None:
            return {
                name: self._cmd_to_action_config(cmd)
                for name, cmd in self._commands_manager.get_commands().items()
            }
        assert self._action_configs is not None
        return self._action_configs.copy()


class YdotoolKeyboard:
    """Key presses through ydotool (uinput): works on Wayland and X11 alike.

    Needs the ``ydotool`` binary and a running ``ydotoold`` (its socket).
    """

    def __init__(self, keyboard_layout: str = "auto") -> None:
        import os
        import shutil

        # ydotool presses physical keys: find the key for a character on the layout in use
        self._layout = LayoutKeys(keyboard_layout)
        self._ydotool = shutil.which("ydotool")
        self._env = dict(os.environ)
        self.available = False
        if not self._ydotool or not hasattr(os, "getuid"):
            return
        runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        self._env.setdefault("YDOTOOL_SOCKET", f"{runtime}/.ydotool_socket")
        self.available = os.path.exists(self._env["YDOTOOL_SOCKET"])

    def press(self, key: str, count: int = 1) -> bool:
        """Press a key or "+"-joined combination ``count`` times.

        Raises:
            ValueError: unknown key name.
        """
        import subprocess

        args = key_events(parse_combo(key, self._layout), count)
        r = subprocess.run(
            [self._ydotool, "key", *args], env=self._env, capture_output=True, timeout=2
        )
        return r.returncode == 0


class KeyPressAction:
    """Execute keyboard press actions (ydotool if available, else pyautogui)."""

    def __init__(self, keyboard_layout: str = "auto"):
        """Initialize key press action.

        Args:
            keyboard_layout: "auto" (detect) or a layout such as "de" / "de:nodeadkeys"
        """
        self._pyautogui = None
        self._ydotool: Optional[YdotoolKeyboard] = None
        keyboard = YdotoolKeyboard(keyboard_layout)
        if keyboard.available:
            # Preferred: pyautogui may import under XWayland yet only reach X11 windows
            self._ydotool = keyboard
            logger.info("KeyPressAction initialized with ydotool")
        elif PYAUTOGUI_AVAILABLE:
            import pyautogui

            self._pyautogui = pyautogui
            self._pyautogui.FAILSAFE = True
            self._pyautogui.PAUSE = 0.1
            logger.info("KeyPressAction initialized with pyautogui")
        else:
            logger.warning("No key backend: neither ydotool (with ydotoold) nor pyautogui")

    @property
    def backend(self) -> Optional[str]:
        """Name of the key backend in use, None if key presses cannot be sent."""
        if self._ydotool:
            return "ydotool"
        return "pyautogui" if self._pyautogui else None

    def execute(self, payload: Dict[str, Any]) -> ActionResult:
        """Execute key press.

        Args:
            payload: {"key": "play", "count": 1}

        Returns:
            ActionResult
        """
        if not self._pyautogui and not self._ydotool:
            logger.debug("KeyPress skipped (no key backend)")
            return ActionResult.SKIP

        key = str(payload.get("key", ""))
        count = payload.get("count", 1)

        try:
            if self._ydotool:
                try:
                    ok = self._ydotool.press(key, count)
                except ValueError as e:
                    logger.warning(f"KeyPress: {e}")
                    return ActionResult.FAILURE
                return ActionResult.SUCCESS if ok else ActionResult.FAILURE
            keys = [k.strip() for k in key.split("+")] if "+" in key and key != "+" else [key]
            for _ in range(count):
                if len(keys) > 1:
                    self._pyautogui.hotkey(*keys)
                else:
                    self._pyautogui.press(key)
            logger.debug(f"KeyPress: {key} x{count}")
            return ActionResult.SUCCESS
        except Exception as e:
            logger.error(f"KeyPress failed: {e}")
            return ActionResult.FAILURE


class WebhookAction:
    """Execute webhook actions."""

    def __init__(self):
        """Initialize webhook action."""
        self._requests = None
        if REQUESTS_AVAILABLE:
            import requests

            self._requests = requests
            logger.info("WebhookAction initialized")
        else:
            logger.warning("requests not available")

    def execute(self, payload: Dict[str, Any]) -> ActionResult:
        """Execute webhook.

        Args:
            payload: {"url": "...", "method": "POST", "body": {...}}

        Returns:
            ActionResult
        """
        if not self._requests:
            logger.debug("Webhook skipped (no requests)")
            return ActionResult.SKIP

        url = payload.get("url", "")
        method = payload.get("method", "POST").upper()
        body = payload.get("body", {})

        if not url:
            logger.warning("Webhook missing URL")
            return ActionResult.FAILURE

        try:
            if method == "POST":
                resp = self._requests.post(url, json=body, timeout=5)
            elif method == "GET":
                resp = self._requests.get(url, params=body, timeout=5)
            elif method == "PUT":
                resp = self._requests.put(url, json=body, timeout=5)
            else:
                logger.warning(f"Unsupported method: {method}")
                return ActionResult.FAILURE

            if resp.status_code < 400:
                logger.debug(f"Webhook {url}: {resp.status_code}")
                return ActionResult.SUCCESS
            else:
                logger.warning(f"Webhook {url}: {resp.status_code}")
                return ActionResult.FAILURE
        except Exception as e:
            logger.error(f"Webhook failed: {e}")
            return ActionResult.FAILURE


class ShellAction:
    """Execute shell command actions."""

    def __init__(self):
        """Initialize shell action."""
        import subprocess

        self._subprocess = subprocess
        logger.info("ShellAction initialized")

    def execute(self, payload: Dict[str, Any]) -> ActionResult:
        """Execute shell command.

        Args:
            payload: {"command": "...", "shell": true}

        Returns:
            ActionResult
        """
        command = payload.get("command", "")
        use_shell = payload.get("shell", True)

        if not command:
            logger.warning("Shell command empty")
            return ActionResult.FAILURE

        try:
            result = self._subprocess.run(
                command,
                shell=use_shell,
                capture_output=True,
                timeout=10,
            )
            if result.returncode == 0:
                logger.debug(f"Shell: {command}")
                return ActionResult.SUCCESS
            else:
                logger.warning(f"Shell {command}: exit {result.returncode}")
                return ActionResult.FAILURE
        except Exception as e:
            logger.error(f"Shell failed: {e}")
            return ActionResult.FAILURE


class HyprlandPointer:
    """Cursor control on Hyprland (Wayland) without X11.

    Moves via the Hyprland IPC socket (``dispatch movecursor X Y``, absolute
    layout coordinates) and clicks via ``ydotool`` (needs ydotoold running).
    The camera is mapped onto one monitor (by name, or ``focused``) or onto all
    of them (``all``); ``$CAMMY_MONITOR`` overrides the configured target. The
    layout is re-read every couple of seconds, so plugging a monitor in or out
    or moving focus is picked up while running.
    """

    def __init__(self, target: str = "focused") -> None:
        import os
        import shutil

        self.available = False
        self.target = target or "focused"
        self.monitors: List[Dict[str, Any]] = []
        self.region_generation = 0  # bumped whenever the mapped screen area changes
        # Held while the region changes and while a cursor position is computed from it and sent:
        # a monitor change from an API thread can then never land between the two
        self.region_lock = threading.RLock()
        self._last_refresh = time.monotonic()
        self._sock_path: Optional[str] = None
        self._ydotool: Optional[str] = None
        self._env: Dict[str, str] = {}
        self.origin: Tuple[int, int] = (0, 0)
        self.size: Tuple[int, int] = (1920, 1080)

        # Not on Hyprland: bail out before touching any Unix-only API
        # (os.getuid does not exist on Windows).
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        if not sig:
            return
        runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        self._sock_path = f"{runtime}/hypr/{sig}/.socket.sock"
        self._ydotool = shutil.which("ydotool")
        self._env = dict(os.environ)
        self._env.setdefault("YDOTOOL_SOCKET", f"{runtime}/.ydotool_socket")

        if not os.path.exists(self._sock_path):
            return
        try:
            self._load_monitor(os.environ.get("CAMMY_MONITOR") or target)
        except Exception as e:
            logger.warning(f"Hyprland monitor lookup failed: {e}")
            return
        self.available = True
        if not (self._ydotool and os.path.exists(self._env["YDOTOOL_SOCKET"])):
            logger.warning("ydotool/ydotoold not available: pointer will move but not click")
            self._ydotool = None
        logger.info(f"Hyprland pointer control on {self.monitor} {self.size} at {self.origin}")

    @staticmethod
    def monitor_geometry(monitor: Dict[str, Any]) -> Tuple[int, int, int, int]:
        """(x, y, width, height) of a ``hyprctl monitors -j`` entry in layout pixels."""
        scale = monitor.get("scale", 1.0) or 1.0
        width, height = monitor["width"], monitor["height"]
        # Hyprland reports the untransformed pixel size; for 90/270 degree
        # rotations (transform 1, 3 and the flipped 5, 7) logical width/height swap.
        if int(monitor.get("transform", 0) or 0) % 2 == 1:
            width, height = height, width
        return int(monitor["x"]), int(monitor["y"]), int(width / scale), int(height / scale)

    @classmethod
    def choose_region(
        cls, monitors: List[Dict[str, Any]], target: str
    ) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
        """Pick the screen area the camera maps onto.

        Args:
            monitors: ``hyprctl monitors -j`` entries
            target: ``"all"`` (bounding box of every monitor), ``"focused"``
                (the focused monitor) or a monitor name (falls back to focused
                if there is no such monitor, e.g. it was unplugged)

        Returns:
            (label, origin, size) in layout pixels
        """
        if not monitors:
            raise ValueError("no monitors")
        if target == "all":
            boxes = [cls.monitor_geometry(m) for m in monitors]
            left = min(b[0] for b in boxes)
            top = min(b[1] for b in boxes)
            right = max(b[0] + b[2] for b in boxes)
            bottom = max(b[1] + b[3] for b in boxes)
            return "all", (left, top), (right - left, bottom - top)
        chosen = next((m for m in monitors if m["name"] == target), None)
        chosen = chosen or next((m for m in monitors if m.get("focused")), monitors[0])
        x, y, width, height = cls.monitor_geometry(chosen)
        return chosen["name"], (x, y), (width, height)

    def _load_monitor(self, wanted: Optional[str]) -> None:
        self.target = wanted or "focused"
        self._apply_monitors(json.loads(self._request("j/monitors")))

    def _apply_monitors(self, monitors: List[Dict[str, Any]]) -> bool:
        """Update the mapped region from a monitor list; True if it changed."""
        self.monitors = [
            dict(zip(("x", "y", "width", "height"), self.monitor_geometry(m)),
                 name=m["name"], focused=bool(m.get("focused")))
            for m in monitors
        ]
        label, origin, size = self.choose_region(monitors, self.target)
        with self.region_lock:
            changed = (label, origin, size) != (getattr(self, "monitor", None), self.origin, self.size)
            self.monitor, self.origin, self.size = label, origin, size
            if changed:
                self.region_generation += 1  # lets every consumer notice, whoever triggered the refresh
        return changed

    # Monitors are re-read at most this often (hotplug, layout changes, focus)
    MONITOR_REFRESH_S = 2.0

    def refresh(self, now: float, force: bool = False) -> bool:
        """Re-read the monitor layout (throttled). True if the mapped region changed."""
        if not force and now - self._last_refresh < self.MONITOR_REFRESH_S:
            return False
        self._last_refresh = now
        try:
            changed = self._apply_monitors(json.loads(self._request("j/monitors")))
        except Exception as e:
            logger.debug(f"Monitor refresh failed: {e}")
            return False
        if changed:
            logger.info(f"Pointer now maps to {self.monitor} {self.size} at {self.origin}")
        return changed

    def set_target(self, target: str) -> None:
        """Map the camera onto ``"focused"``, ``"all"`` or a monitor name."""
        self.target = target or "focused"
        self.refresh(time.monotonic(), force=True)

    def _request(self, command: str) -> str:
        """One IPC request; returns the whole answer."""
        import socket

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect(self._sock_path)
            sock.sendall(command.encode())
            chunks = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks).decode()

    def _dispatch(self, command: str) -> bool:
        import socket

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect(self._sock_path)
            sock.sendall(command.encode())
            return sock.recv(256).decode().strip() == "ok"

    def cursor_pos(self) -> Optional[Tuple[int, int]]:
        """Current cursor position in the mapped area (None if unknown)."""
        try:
            data = json.loads(self._request("j/cursorpos"))
            return int(data["x"]) - self.origin[0], int(data["y"]) - self.origin[1]
        except Exception:
            return None

    def move_to(self, x: int, y: int) -> bool:
        return self._dispatch(f"dispatch movecursor {self.origin[0] + x} {self.origin[1] + y}")

    def _ydotool_run(self, *args: str) -> bool:
        if not self._ydotool:
            return False
        import subprocess

        r = subprocess.run(
            [self._ydotool, *args], env=self._env, capture_output=True, timeout=2
        )
        return r.returncode == 0

    def click(self) -> bool:
        # 0xC0 = left button down + up
        return self._ydotool_run("click", "0xC0")

    def button(self, down: bool) -> bool:
        """Press (0x40) or release (0x80) the left button."""
        return self._ydotool_run("click", "0x40" if down else "0x80")

    def scroll(self, steps: int) -> bool:
        """Wheel steps; positive = up."""
        return self._ydotool_run("mousemove", "-w", "--", "0", str(int(steps)))


class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al., "1 Euro Filter").

    A fixed smoothing factor has to pick between jitter and lag. This filter
    smooths hard while the signal is nearly still (no cursor jitter) and
    barely at all while it moves fast (no lag).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 10.0, d_cutoff: float = 1.0):
        """
        Args:
            min_cutoff: Cutoff (Hz) at rest. Lower = steadier but laggier at low speed.
            beta: Cutoff gained per unit of speed. Higher = less lag when moving.
            d_cutoff: Cutoff (Hz) for the speed estimate itself.
        """
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self.value: Optional[float] = None
        self._speed = 0.0
        self._last_time: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.value = None
        self._speed = 0.0
        self._last_time = None

    def __call__(self, new_value: float, timestamp: float) -> float:
        if self.value is None or self._last_time is None or timestamp <= self._last_time:
            self.value = new_value
            self._speed = 0.0
            self._last_time = timestamp
            return new_value
        dt = timestamp - self._last_time
        self._last_time = timestamp
        raw_speed = (new_value - self.value) / dt
        a_d = self._alpha(self._d_cutoff, dt)
        self._speed = a_d * raw_speed + (1 - a_d) * self._speed
        a = self._alpha(self._min_cutoff + self._beta * abs(self._speed), dt)
        self.value = a * new_value + (1 - a) * self.value
        return self.value


class MouseControlAction:
    """Mouse cursor movement and click actions via finger pointer tracking.

    The fingertip goes through a trajectory tracker (Kalman filter with outlier
    gating, coasting through dropouts and a short lookahead, see
    ``common/trajectory.py``). The X axis is mirrored so that moving the finger
    right moves the cursor right, matching the typical mirrored camera preview.
    """

    def __init__(
        self,
        margin: float = 0.12,
        lookahead_ms: float = 20.0,
        mode: str = "absolute",
        gain_min: float = 0.6,
        gain_max: float = 2.5,
        tracker_params: Optional[Dict[str, float]] = None,
        monitor: str = "focused",
    ):
        """Initialize mouse control action.

        Args:
            margin: Fraction of the camera frame, on each side, that is not used.
                The hand is tracked badly at the frame edge, so the screen edges
                are reached from inside the frame instead (0 = whole frame).
            lookahead_ms: How far ahead of the tracked finger the cursor is put,
                to cancel camera-to-cursor delay (0 = off). More than ~40 ms
                makes the cursor jittery.
            mode: "absolute" puts the cursor where the finger is in the frame.
                "relative" moves it by the finger's movement, like a touchpad:
                slow movements are scaled down (precise), fast ones up (reach
                the whole screen), and a re-engaged hand continues from where
                the cursor was.
            gain_min: Relative mode: cursor movement per finger movement at rest.
            gain_max: Relative mode: the same at ``RELATIVE_FAST_SPEED`` and above.
            tracker_params: Overrides for ``FingerTracker`` (unknown keys are ignored)
            monitor: Screen area (Hyprland only): ``"focused"``, ``"all"`` or a monitor name
        """
        self._relative = mode == "relative"
        self._gain_min = gain_min
        self._gain_max = gain_max
        self._rel_pos: Optional[Tuple[float, float]] = None
        self._rel_prev: Optional[Tuple[float, float, float]] = None  # x, y, t
        self._margin = min(max(margin, 0.0), 0.45)
        self._lookahead_s = max(lookahead_ms, 0.0) / 1000.0
        self._last_pixel: Optional[Tuple[int, int]] = None
        self._tracker = FingerTracker(**self._valid_tracker_params(tracker_params))
        self._last_raw: Optional[Tuple[float, float]] = None
        # Where the cursor was lately, to press where the finger was before the
        # pinch moved it (see press())
        self._history: Deque[Tuple[float, float, float]] = deque(maxlen=90)
        # Screen-pixel shift added to the finger-mapped position. It holds the
        # cursor still while a press settles, carries a drag, and fades after it.
        self._offset = (0.0, 0.0)
        self._offset_time = 0.0
        self._cursor = (0.0, 0.0)
        self.button_down = False
        self._press_time = 0.0
        self._offset_pending = False  # a press happened and the offset has not been set yet
        self._press_pos = (0.0, 0.0)
        # Opt-in recording of the raw fingertip stream (t,x,y per line; x already
        # mirrored) to tune the tracker on real finger paths offline.
        self._record = None
        record_path = os.environ.get("CAMMY_POINTER_LOG")
        if record_path:
            self._record = open(record_path, "a", buffering=1)
            logger.info(f"Recording raw pointer samples to {record_path}")
        self._pyautogui = None
        self._screen_size: Optional[Tuple[int, int]] = None
        self._hypr: Optional[HyprlandPointer] = None

        # Prefer the native compositor backend: pyautogui may import fine under
        # XWayland yet only reach X11 windows.
        self._region_gen = 0
        pointer = HyprlandPointer(monitor)
        if pointer.available:
            self._hypr = pointer
            self._region_gen = pointer.region_generation
            logger.info("MouseControlAction using Hyprland backend")

        if self._hypr is None and PYAUTOGUI_AVAILABLE:
            import pyautogui

            self._pyautogui = pyautogui
            self._pyautogui.FAILSAFE = False
            self._pyautogui.PAUSE = 0
            logger.info("MouseControlAction initialized")
        elif self._hypr is None:
            logger.warning("pyautogui not available for mouse control")

    @property
    def backend(self) -> Optional[str]:
        """Pointer backend in use ("hyprland", "pyautogui") or None."""
        if self._hypr:
            return "hyprland"
        return "pyautogui" if self._pyautogui else None

    @property
    def can_click(self) -> bool:
        """False when the pointer can move but has no way to press a button."""
        if self._hypr:
            return self._hypr._ydotool is not None
        return self._pyautogui is not None

    def monitor_info(self) -> Dict[str, Any]:
        """Monitors and the area the camera maps onto (empty without Hyprland)."""
        if not self._hypr:
            return {"supported": False, "target": None, "active": None, "monitors": []}
        self._hypr.refresh(time.monotonic(), force=True)
        return {
            "supported": True,
            "target": self._hypr.target,
            "active": {
                "name": self._hypr.monitor,
                "x": self._hypr.origin[0],
                "y": self._hypr.origin[1],
                "width": self._hypr.size[0],
                "height": self._hypr.size[1],
            },
            "monitors": list(self._hypr.monitors),
        }

    def set_monitor(self, target: str) -> bool:
        """Map the camera onto ``"focused"``, ``"all"`` or a known monitor name."""
        if not self._hypr:
            return False
        names = [m["name"] for m in self._hypr.monitors]
        if target not in ("focused", "all") and target not in names:
            return False
        self._hypr.set_target(target)  # the hand thread notices through region_generation
        return True

    def _sync_region(self) -> None:
        """Pick up a changed screen area (hotplug, focus, or a selection made over the API)."""
        if not self._hypr:
            return
        self._hypr.refresh(time.monotonic())
        if self._hypr.region_generation != self._region_gen:
            self._region_gen = self._hypr.region_generation
            self._rel_pos = None  # relative mode: find the real cursor again
            self._rel_prev = None
            self._last_pixel = None  # absolute mode: the same pixel is a different place now
            self._history.clear()  # positions of the old area must not feed lag-compensated presses
            # A press made in the old area: its pixel position and the offset derived from it
            # mean nothing in the new one (the cursor would stay clamped at an edge). Drop the
            # settle period and the offset; a held button then follows the finger in the new area.
            self._press_time = 0.0
            self._press_pos = (0.0, 0.0)
            self._offset = (0.0, 0.0)
            self._offset_pending = False

    def _get_screen_size(self) -> Tuple[int, int]:
        if self._hypr:
            return self._hypr.size
        if self._screen_size is None and self._pyautogui:
            self._screen_size = self._pyautogui.size()
        return self._screen_size or (1920, 1080)

    @staticmethod
    def _valid_tracker_params(params: Optional[Dict[str, float]]) -> Dict[str, float]:
        import inspect

        if not params:
            return {}
        allowed = set(inspect.signature(FingerTracker.__init__).parameters) - {"self"}
        unknown = set(params) - allowed
        if unknown:
            logger.warning(f"Ignoring unknown tracker parameters: {sorted(unknown)}")
        return {k: v for k, v in params.items() if k in allowed}

    def _to_active(self, value: float) -> float:
        """Stretch the usable part of the frame (inside the margin) to 0-1."""
        span = 1.0 - 2.0 * self._margin
        return min(max((value - self._margin) / span, 0.0), 1.0)

    def move(
        self, norm_x: float, norm_y: float, timestamp: Optional[float] = None
    ) -> ActionResult:
        """Move the cursor to a normalised position (0–1).

        Args:
            norm_x: Normalised X in camera frame (0 = left, 1 = right)
            norm_y: Normalised Y in camera frame (0 = top,  1 = bottom)
            timestamp: Time of the sample in seconds (default: now)

        Returns:
            ActionResult
        """
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP

        now = time.monotonic() if timestamp is None else timestamp
        # Mirror X so that right-in-camera → right-on-screen
        if self._record:
            self._record.write(f"{now:.4f},{1.0 - norm_x:.5f},{norm_y:.5f}\n")
        self._last_raw = (norm_x, norm_y)
        self._tracker.update(1.0 - norm_x, norm_y, now)
        return self._move_to_track(now)

    def debug_state(self) -> Optional[Dict[str, Any]]:
        """What the tracker is doing, in camera coordinates (for the UI debug view)."""
        track = self.tracked_position()
        if track is None:
            return None
        target = self._tracker.predicted(self._lookahead_s)
        status = self._tracker.last_status
        return {
            "raw": None if status == "coast" or self._last_raw is None else list(self._last_raw),
            "track": [round(track[0], 4), round(track[1], 4)],
            "target": None if target is None else [round(1.0 - target[0], 4), round(target[1], 4)],
            "status": status,
            "speed": round(self._tracker.speed, 3),
            "button": self.button_down,
        }

    def tracked_position(self) -> Optional[Tuple[float, float]]:
        """The tracked fingertip in camera coordinates (None if not tracking)."""
        pos = self._tracker.position
        return None if pos is None else (1.0 - pos[0], pos[1])

    def coast(self, timestamp: Optional[float] = None) -> ActionResult:
        """The finger was not seen this frame: carry on along its trajectory."""
        if not self._tracker.active:
            return ActionResult.SKIP
        now = time.monotonic() if timestamp is None else timestamp
        if self._record:
            self._record.write(f"{now:.4f},,\n")  # a frame without a finger
        self._tracker.coast(now)
        return self._move_to_track(now)

    # Seconds the cursor is held still after a press so the pinch closing
    # (the fingertip drifts as the fingers meet) cannot move the click target
    PRESS_SETTLE_S = 0.15
    # Time constant of the offset fade after a drag ends
    OFFSET_FADE_S = 0.25

    def _region_guard(self):
        """Keeps the mapped region fixed while a position is computed and sent."""
        import contextlib

        lock = getattr(self._hypr, "region_lock", None) if self._hypr else None
        return lock if lock is not None else contextlib.nullcontext()

    def _move_to_track(self, now: Optional[float] = None) -> ActionResult:
        with self._region_guard():
            return self._move_to_track_locked(now)

    def _move_to_track_locked(self, now: Optional[float] = None) -> ActionResult:
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP
        target = self._tracker.predicted(self._lookahead_s)
        if target is None:
            return ActionResult.SKIP
        now = time.monotonic() if now is None else now
        self._sync_region()
        screen_w, screen_h = self._get_screen_size()
        if self._relative:
            return self._move_relative(target, now, screen_w, screen_h)
        abs_x = self._to_active(target[0]) * screen_w
        abs_y = self._to_active(target[1]) * screen_h

        if self.button_down and (self._offset_pending or now - self._press_time < self.PRESS_SETTLE_S):
            # Settling: keep the cursor on the press position, whatever the finger does. The very
            # first frame after a press always counts (it may arrive later than the settle time).
            self._offset = (self._press_pos[0] - abs_x, self._press_pos[1] - abs_y)
            self._offset_pending = False
        elif not self.button_down and (self._offset[0] or self._offset[1]):
            fade = math.exp(-max(now - self._offset_time, 0.0) / self.OFFSET_FADE_S)
            self._offset = (self._offset[0] * fade, self._offset[1] * fade)
            if abs(self._offset[0]) < 0.5 and abs(self._offset[1]) < 0.5:
                self._offset = (0.0, 0.0)
        self._offset_time = now

        # Clamp to the last pixel: 1.0 * width is one past the edge, which on a
        # multi-monitor layout is the neighbouring monitor.
        screen_x = min(max(int(abs_x + self._offset[0]), 0), screen_w - 1)
        screen_y = min(max(int(abs_y + self._offset[1]), 0), screen_h - 1)
        self._history.append((now, screen_x, screen_y))
        self._cursor = (screen_x, screen_y)
        return self._send_cursor(screen_x, screen_y)

    # Finger speed (frame units/s) at which the relative gain reaches its maximum
    RELATIVE_FAST_SPEED = 1.5

    def _read_cursor(self, screen_w: int, screen_h: int) -> Tuple[float, float]:
        """The real cursor position (screen centre if it cannot be read)."""
        pos = None
        try:
            if self._hypr:
                pos = self._hypr.cursor_pos()
            elif self._pyautogui:
                pos = tuple(self._pyautogui.position())
        except Exception:
            pos = None
        if pos is None:
            return screen_w / 2.0, screen_h / 2.0
        return float(pos[0]), float(pos[1])

    def _gain(self, speed: float) -> float:
        """Touchpad-like acceleration: low gain when slow, high when fast."""
        s = min(max(speed / self.RELATIVE_FAST_SPEED, 0.0), 1.0)
        s = s * s * (3 - 2 * s)  # smoothstep
        return self._gain_min + (self._gain_max - self._gain_min) * s

    # A relative move after a pause this long is a new acquisition: the hand has been repositioned
    # in the meantime, and the difference to the old sample is not cursor motion
    REL_GAP_S = 0.5

    def _move_relative(
        self, target: Tuple[float, float], now: float, screen_w: int, screen_h: int
    ) -> ActionResult:
        prev = self._rel_prev
        self._rel_prev = (target[0], target[1], now)
        if prev is not None and now - prev[2] > self.REL_GAP_S:
            prev = None  # the finger was away for a while (the tracker starts a new track too)
        if prev is None or self._rel_pos is None:
            # (Re)acquired: continue from wherever the cursor really is
            self._rel_pos = self._read_cursor(screen_w, screen_h)
            # A press in this very frame (pinch right after acquiring) must land where the real
            # cursor is: seed the position and its history, without sending a move
            x, y = int(self._rel_pos[0]), int(self._rel_pos[1])
            self._cursor = (x, y)
            self._history.clear()
            self._history.append((now, x, y))
            return ActionResult.SUCCESS
        if self.button_down and now - self._press_time < self.PRESS_SETTLE_S:
            # hold still while the press settles; keep recording where the cursor is, so a
            # lag-compensated press right after a release finds the held position in the history
            self._history.append((now, int(self._rel_pos[0]), int(self._rel_pos[1])))
            return ActionResult.SUCCESS
        span = 1.0 - 2.0 * self._margin
        dfx, dfy = target[0] - prev[0], target[1] - prev[1]
        speed = math.hypot(dfx, dfy) / max(now - prev[2], 1.0 / 120.0)
        gain = self._gain(speed)
        x = min(max(self._rel_pos[0] + dfx / span * screen_w * gain, 0.0), screen_w - 1.0)
        y = min(max(self._rel_pos[1] + dfy / span * screen_h * gain, 0.0), screen_h - 1.0)
        self._rel_pos = (x, y)
        self._history.append((now, int(x), int(y)))
        self._cursor = (int(x), int(y))
        return self._send_cursor(int(x), int(y))

    def _send_cursor(self, screen_x: int, screen_y: int) -> ActionResult:
        if (screen_x, screen_y) == self._last_pixel:
            return ActionResult.SUCCESS  # cursor is already there
        try:
            if self._hypr:
                ok = self._hypr.move_to(screen_x, screen_y)
                if ok:
                    self._last_pixel = (screen_x, screen_y)
                return ActionResult.SUCCESS if ok else ActionResult.FAILURE
            self._pyautogui.moveTo(screen_x, screen_y, duration=0)
            self._last_pixel = (screen_x, screen_y)
            return ActionResult.SUCCESS
        except Exception as e:
            logger.error(f"Mouse move failed: {e}")
            return ActionResult.FAILURE

    def _position_at(self, when: float) -> Tuple[int, int]:
        """Where the cursor was at ``when`` (oldest known if older, current if none)."""
        best = None
        for stamp, x, y in self._history:
            if stamp <= when:
                best = (int(x), int(y))
            else:
                break
        if best is None:
            best = (int(self._history[0][1]), int(self._history[0][2])) if self._history else (
                int(self._cursor[0]),
                int(self._cursor[1]),
            )
        return best

    def press(self, lag_s: float = 0.15, timestamp: Optional[float] = None) -> ActionResult:
        """Press the left button where the cursor was ``lag_s`` ago.

        A pinch is recognised a few frames after it starts, and the fingertip
        moves while the fingers close: pressing at the *current* position
        misses the target. The cursor is put back to where it was before.
        """
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP
        if self.button_down:
            return ActionResult.SKIP
        now = time.monotonic() if timestamp is None else timestamp
        x, y = self._position_at(now - lag_s)
        try:
            if self._send_cursor(x, y) == ActionResult.FAILURE:
                # The button goes through another channel than the move: pressing now would
                # act on whatever is under the cursor. Stay released; the next frame retries.
                logger.warning("Press aborted: the cursor could not be moved to the press position")
                return ActionResult.FAILURE
            if self._hypr:
                if not self._hypr.button(True):
                    return ActionResult.FAILURE
            else:
                self._pyautogui.mouseDown()
        except Exception as e:
            logger.error(f"Mouse press failed: {e}")
            return ActionResult.FAILURE
        self.button_down = True
        self._press_time = now
        self._offset_pending = True
        self._press_pos = (float(x), float(y))
        self._cursor = (x, y)
        if self._relative:
            self._rel_pos = (float(x), float(y))
        return ActionResult.SUCCESS

    def release(self, timestamp: Optional[float] = None) -> ActionResult:
        """Release the left button (no-op if it is not down)."""
        if not self.button_down:
            return ActionResult.SKIP
        self._offset_time = time.monotonic() if timestamp is None else timestamp
        try:
            if self._hypr:
                ok = self._hypr.button(False)
            else:
                self._pyautogui.mouseUp()
                ok = True
        except Exception as e:
            logger.error(f"Mouse release failed: {e}")
            ok = False
        # Only a successful release clears the held state; after a failure the next
        # release()/cleanup call retries, so the desktop is not left dragging.
        if ok:
            self.button_down = False
            return ActionResult.SUCCESS
        return ActionResult.FAILURE

    def scroll(self, steps: int) -> ActionResult:
        """Scroll the wheel by whole steps (positive = up)."""
        if steps == 0:
            return ActionResult.SKIP
        try:
            if self._hypr:
                return ActionResult.SUCCESS if self._hypr.scroll(steps) else ActionResult.FAILURE
            if self._pyautogui:
                self._pyautogui.scroll(steps)
                return ActionResult.SUCCESS
        except Exception as e:
            logger.error(f"Mouse scroll failed: {e}")
            return ActionResult.FAILURE
        return ActionResult.SKIP

    def click(self) -> ActionResult:
        """Perform a left-click at the current cursor position.

        Returns:
            ActionResult
        """
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP

        try:
            if self._hypr:
                return ActionResult.SUCCESS if self._hypr.click() else ActionResult.FAILURE
            self._pyautogui.click()
            logger.debug("Mouse click")
            return ActionResult.SUCCESS
        except Exception as e:
            logger.error(f"Mouse click failed: {e}")
            return ActionResult.FAILURE

    def reset_smoothing(self) -> None:
        """Reset filter state so the next move starts without lag."""
        self._tracker.reset()
        self._last_pixel = None
        self._history.clear()
        self._rel_prev = None


class ActionExecutor:
    """Main action executor with gesture mapping and debouncing."""

    def __init__(
        self,
        mapper: Optional[ActionMapper] = None,
        cooldown_ms: int = 1000,
        mouse_control_enabled: bool = True,
        pointer_margin: float = 0.12,
        pointer_lookahead_ms: float = 20.0,
        engage_gate: Optional[EngageGate] = None,
        press_lag_ms: float = 150.0,
        scroll_gesture: Optional[GestureType] = GestureType.PEACE,
        scroll_gain: float = 30.0,
        keyboard_layout: str = "auto",
        pointer_mode: str = "absolute",
        pointer_monitor: str = "focused",
        pointer_gain_min: float = 0.6,
        pointer_gain_max: float = 2.5,
        tracker_params: Optional[Dict[str, float]] = None,
    ):
        """Initialize action executor.

        Args:
            mapper: Gesture to action mapper
            cooldown_ms: Default cooldown between triggers
            mouse_control_enabled: Enable finger-pointer mouse control
            pointer_margin: Unused frame border for the pointer (see MouseControlAction)
            pointer_lookahead_ms: Pointer lookahead in milliseconds
            engage_gate: If given, the pointer only works while the gate is
                engaged (its two gestures are reserved for it); None = always on
            press_lag_ms: A pinch presses the button where the cursor was this long ago
            scroll_gesture: Gesture that scrolls with vertical hand movement (None = off)
            scroll_gain: Wheel steps per camera-frame height of hand movement
            keyboard_layout: "auto" or a layout such as "de" / "de:nodeadkeys" for key presses
                (negative inverts the direction)
            pointer_mode: "absolute" or "relative" (see MouseControlAction)
            pointer_gain_min: Relative mode gain at rest
            pointer_gain_max: Relative mode gain at high finger speed
            tracker_params: Overrides for the fingertip tracker
        """
        self._mapper = mapper or ActionMapper()
        self._cooldown_ms = cooldown_ms

        self._key_press = KeyPressAction(keyboard_layout)
        self._webhook = WebhookAction()
        self._shell = ShellAction()
        self._mouse_control = MouseControlAction(
            margin=pointer_margin,
            lookahead_ms=pointer_lookahead_ms,
            mode=pointer_mode,
            monitor=pointer_monitor,
            gain_min=pointer_gain_min,
            gain_max=pointer_gain_max,
            tracker_params=tracker_params,
        )
        self._last_pointing_time = 0.0
        self._engage_gate = engage_gate
        self._press_lag_s = press_lag_ms / 1000.0
        self._scroll_gesture = scroll_gesture
        self._scroll_gain = scroll_gain
        self._scroll_last_y: Optional[float] = None
        self._scroll_acc = 0.0
        self._last_pinch_time = 0.0
        self._pinch_hand_type = None  # which hand pinched last (a lost hand is told from an opened one)
        self._press_started = 0.0
        self._debug_sent: Optional[bool] = None  # last pointer_debug 'active' sent; None = unknown
        # Shell commands and webhooks can take seconds; they must never stall
        # the hand-tracking loop that calls execute().
        self._slow_actions = ThreadPoolExecutor(max_workers=2, thread_name_prefix="SlowAction")
        # Names of slow actions that are queued or running (at most one each)
        self._slow_pending: set = set()

        # Debounce tracking
        self._last_action_time: Dict[str, float] = {}
        self._lock = threading.Lock()

        self._enabled = True
        self._mouse_enabled = mouse_control_enabled

        # Callback called after each successful action
        self._on_action_executed: Optional[Callable[[Dict[str, Any]], None]] = None
        self._notified_progress = 0.0
        self._notified_at = 0.0

    def monitor_info(self) -> Dict[str, Any]:
        return self._mouse_control.monitor_info()

    def set_monitor(self, target: str) -> bool:
        return self._mouse_control.set_monitor(target)

    def set_on_action_executed(self, callback: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Set a callback invoked after each executed action.

        The callback receives a dict with keys:
            type, action_name, label, gesture, timestamp, cooldown_ms
        """
        self._on_action_executed = callback

    def add_on_action_executed(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Also call ``callback`` for every message, after the callback already set."""
        previous = self._on_action_executed

        def both(message: Dict[str, Any]) -> None:
            if previous is not None:
                previous(message)
            callback(message)

        self._on_action_executed = both

    def execute(
        self,
        hands: List[DetectedHand],
    ) -> List[Action]:
        """Execute actions based on detected hands.

        POINTING gesture moves the mouse cursor (continuous, no cooldown).
        OK_SIGN gesture performs a mouse click (with click_cooldown_ms cooldown).
        All other gestures are dispatched through the normal gesture→action mapping.

        Args:
            hands: List of detected hands

        Returns:
            List of executed actions
        """
        self._update_engagement(hands)
        pointer_active = self._pointer_active
        # One hand drives the pointer; only its gesture decides whether the button stays down
        pointer_hand = self._select_pointer_hand(hands) if pointer_active else None
        released = self._release_if_lost(hands, pointer_active, pointer_hand)

        if not self._enabled or not hands:
            # Reset mouse smoothing when no hands are visible
            if not self._enabled:
                self._mouse_control.reset_smoothing()  # disabled: no cursor output, not even coasting
            elif pointer_active:
                self._pointer_lost()
            self._scroll_last_y, self._scroll_acc = None, 0.0  # a returning hand starts afresh
            self._emit_pointer_debug(pointer_active)
            return list(released)

        executed = list(released)

        # Reset smoothing when no hand is pointing (or pinching) this frame
        if pointer_active and not any(
            h.gesture in (GestureType.POINTING, GestureType.OK_SIGN) for h in hands
        ):
            self._pointer_lost()

        scrolled = False
        scroll_hand = self._select_scroll_hand(hands)
        for hand in hands:
            # A motion gesture (swipe, grab) is an event of its own, whatever the hand shows.
            # Like the pointer, it only counts while control is taken.
            if hand.motion is not None and self._motion_allowed:
                self._dispatch_mapped(hand.motion, executed)

            gesture = hand.gesture
            if gesture == GestureType.UNKNOWN or gesture == GestureType.NONE:
                continue

            # The engage/disengage gestures belong to the gate, not to mapped actions
            if (
                self._mouse_enabled
                and self._engage_gate is not None
                and gesture in self._engage_gate.reserved_gestures
            ):
                continue

            # Not engaged: the pointer gestures do nothing
            if (
                self._mouse_enabled
                and not pointer_active
                and gesture in (GestureType.POINTING, GestureType.OK_SIGN)
            ):
                continue

            # One hand drives the pointer: a second pointing/pinching hand would
            # make the cursor jump between the two fingertips every frame
            if (
                self._mouse_enabled
                and gesture in (GestureType.POINTING, GestureType.OK_SIGN)
                and hand is not pointer_hand
            ):
                continue

            # ── Mouse pointer control ──────────────────────────────────────
            if self._mouse_enabled and gesture == GestureType.POINTING:
                if hand.landmarks and len(hand.landmarks) > 8:
                    self._last_pointing_time = time.monotonic()
                    self._mouse_control.move(hand.landmarks[8][0], hand.landmarks[8][1])
                # POINTING is reserved for cursor movement; skip regular actions
                continue

            if self._mouse_enabled and gesture == GestureType.OK_SIGN:
                # Pinch = left button: down while pinching, up when the fingers
                # part. A short pinch is a click, a held one a drag.
                now = time.monotonic()
                self._last_pinch_time = now
                self._pinch_hand_type = hand.hand_type
                if hand.landmarks and len(hand.landmarks) > 8:
                    self._last_pointing_time = now
                    self._mouse_control.move(hand.landmarks[8][0], hand.landmarks[8][1], now)
                if not self._mouse_control.button_down:
                    if self._mouse_control.press(self._press_lag_s, now) == ActionResult.SUCCESS:
                        self._press_started = now
                continue

            # Scroll: vertical movement of the scroll gesture turns the wheel
            if (
                self._mouse_enabled
                and pointer_active
                and self._scroll_gesture is not None
                and gesture == self._scroll_gesture
            ):
                if hand is scroll_hand:  # one hand scrolls; the other is ignored, not mixed in
                    self._scroll(hand)
                    scrolled = True
                continue

            # ── Regular gesture → action dispatch ─────────────────────────
            self._dispatch_mapped(gesture, executed)

        if not scrolled:
            self._scroll_last_y, self._scroll_acc = None, 0.0

        self._emit_pointer_debug(pointer_active)
        return executed

    def trigger(self, gesture: GestureType) -> List[Action]:
        """Run the command mapped to an event that is not tied to a hand (a body pose).

        Unlike hand gestures this does not need pointer control: nothing is
        mapped to a pose by default, and a pose has to be held before it counts.

        Returns:
            The executed actions (empty when disabled, unmapped or on cooldown).
        """
        executed: List[Action] = []
        if self._enabled:
            self._dispatch_mapped(gesture, executed)
        return executed

    @property
    def _motion_allowed(self) -> bool:
        """Motion gestures count: always without an engage gate, else only while engaged."""
        return not self._mouse_enabled or self._engage_gate is None or self._engage_gate.engaged

    def _dispatch_mapped(self, gesture: GestureType, executed: List[Action]) -> None:
        """Run the command mapped to a gesture (if any, and off cooldown); record it in ``executed``."""
        action_config = self._mapper.get_action(gesture)
        if not action_config:
            return

        action_name = action_config.action_name
        # Hands and body poses come from different threads: take the cooldown
        # before running, so two of them cannot both pass the check. It is
        # taken whatever the result, which also prevents rapid retries.
        if not self._take_cooldown(action_name, action_config.cooldown_ms):
            return

        result = self._execute_action(action_config)

        if result != ActionResult.FAILURE:
            action = Action(
                action_type=action_config.action_type,
                action_name=action_name,
                payload=action_config.payload,
                timestamp=time.time(),
            )
            executed.append(action)

            self._notify_executed(
                action_name=action_name,
                label=action_config.label or action_name,
                gesture=gesture,
                timestamp=action.timestamp,
                cooldown_ms=action_config.cooldown_ms,
                result=result,
            )

    def _notify_executed(
        self,
        action_name: str,
        label: str,
        gesture: GestureType,
        timestamp: float,
        cooldown_ms: int,
        result: ActionResult = ActionResult.SUCCESS,
    ) -> None:
        """Tell the action_executed callback (WebSocket broadcast) about an action.

        ``result`` "skip" means the gesture was recognised but nothing could be
        sent (no key backend), so the UI can say so instead of showing success.
        """
        if self._on_action_executed is None:
            return
        try:
            self._on_action_executed({
                "type": "action_executed",
                "action_name": action_name,
                "label": label,
                "gesture": gesture.name.lower(),
                "timestamp": timestamp,
                "cooldown_ms": cooldown_ms,
                "result": result.value,
            })
        except Exception as e:
            logger.warning(f"action_executed callback failed: {e}")

    def _take_cooldown(self, action_name: str, cooldown_ms: int) -> bool:
        """Start the action's cooldown if it is off cooldown; False if it is still on."""
        with self._lock:
            now_ms = time.time() * 1000
            if now_ms - self._last_action_time.get(action_name, 0) < cooldown_ms:
                return False
            self._last_action_time[action_name] = now_ms
            return True

    def _execute_action(self, config: ActionConfig) -> ActionResult:
        """Execute a single action, routing by command_type."""
        cmd_type = config.command_type

        if cmd_type in ("webhook", "shell"):
            # Fire and forget: the handler logs its own failures. An action
            # that is still queued or running is not submitted again, so a
            # command slower than its cooldown cannot pile up a backlog.
            handler = self._webhook if cmd_type == "webhook" else self._shell
            name = config.action_name
            with self._lock:
                if name in self._slow_pending:
                    logger.debug(f"{name} still running, not started again")
                    return ActionResult.FAILURE
                self._slow_pending.add(name)

            def run() -> None:
                try:
                    # Actions may have been disabled while this one was queued
                    if self._enabled:
                        handler.execute(config.payload)
                finally:
                    with self._lock:
                        self._slow_pending.discard(name)

            try:
                self._slow_actions.submit(run)
            except RuntimeError:
                # Pool already shut down: the app is stopping
                with self._lock:
                    self._slow_pending.discard(name)
                return ActionResult.FAILURE
            return ActionResult.SUCCESS
        else:
            # Default: keypress
            return self._key_press.execute(config.payload)

    def reserved_gestures(self) -> Dict[str, str]:
        """Gestures a mapped command can never fire for right now, with the reason.

        The pointer takes them before the gesture -> command mapping is looked at.
        """
        reserved: Dict[str, str] = {}
        if not self._mouse_enabled:
            return reserved
        reserved[GestureType.POINTING.value] = "moves the pointer"
        reserved[GestureType.OK_SIGN.value] = "mouse button (pinch)"
        if self._engage_gate is not None:
            for gesture in self._engage_gate.reserved_gestures:
                reserved[gesture.value] = "takes / releases pointer control"
        if self._scroll_gesture is not None:
            reserved.setdefault(self._scroll_gesture.value, "scrolls")
        return reserved

    @property
    def pointer_backend(self) -> Optional[str]:
        """Pointer backend in use ("hyprland", "pyautogui") or None."""
        return self._mouse_control.backend

    @property
    def pointer_can_click(self) -> bool:
        return self._mouse_control.can_click

    @property
    def key_backend(self) -> Optional[str]:
        """Key backend in use ("ydotool", "pyautogui") or None."""
        return self._key_press.backend

    def set_cooldown(self, action_name: str, cooldown_ms: int) -> None:
        """Set cooldown for a specific action."""
        config = self._mapper._action_configs.get(action_name)
        if config:
            config.cooldown_ms = cooldown_ms

    def enable(self) -> None:
        """Enable action execution."""
        self._enabled = True

    def disable(self) -> None:
        """Disable action execution (the kill switch).

        Also lets go of everything the pointer holds: a pressed button is
        released, the tracker is reset and the engage gate is back to "not
        engaged", so re-enabling starts with a fresh palm hold.
        """
        self._enabled = False
        self._mouse_control.release()
        self._mouse_control.reset_smoothing()
        self._drop_engagement()

    def _drop_engagement(self) -> None:
        """Back to "not engaged" (and tell the UIs), e.g. when the pointer is switched off."""
        if self._engage_gate is not None:
            was_engaged = self._engage_gate.engaged
            self._engage_gate.reset()
            if was_engaged:
                logger.info("Pointer control released")
            self._notify_pointer_state()

    def status(self) -> Dict[str, Any]:
        """Switches and pointer state, for the control CLI and UIs."""
        return {
            "enabled": self._enabled,
            "mouse_control": self._mouse_enabled,
            "engaged": self._enabled and self._mouse_enabled and self.engaged,
            "button_down": self._mouse_control.button_down,
        }

    def shutdown(self) -> None:
        """Stop for good: no new actions, queued slow actions are cancelled.

        A shell command or webhook that is already running is left to finish.
        """
        self._enabled = False
        # Never leave the desktop with a pressed button (a pinch may be in progress at SIGTERM)
        self._mouse_control.release()
        self._mouse_control.reset_smoothing()
        self._slow_actions.shutdown(wait=False, cancel_futures=True)

    @property
    def _pointer_active(self) -> bool:
        """Pointer control is on, and (if a gate is set) engaged."""
        return self._enabled and self._mouse_enabled and (
            self._engage_gate is None or self._engage_gate.engaged
        )

    @property
    def engaged(self) -> bool:
        """Whether pointer control is currently engaged (always True without a gate)."""
        return self._engage_gate is None or self._engage_gate.engaged

    def _update_engagement(self, hands: List[DetectedHand]) -> None:
        gate = self._engage_gate
        if gate is None or not self._mouse_enabled or not self._enabled:
            return
        now = time.monotonic()
        changed = gate.update([h.gesture for h in hands], now)
        if changed:
            logger.info("Pointer control %s", "engaged" if gate.engaged else "released")
            if not gate.engaged:
                self._mouse_control.reset_smoothing()
            self._notify_pointer_state()
        elif self._on_action_executed is not None and (
            gate.progress > 0
            or gate.progress != self._notified_progress
            or now - self._notified_at >= self.POINTER_STATE_HEARTBEAT_S
        ):
            # Show a running hold, tell the UI when it was cancelled (progress back to 0), and
            # repeat the state now and then so a UI that just connected or reloaded catches up
            self._notify_pointer_state()

    def _emit_pointer_debug(self, pointer_active: bool) -> None:
        """Send the tracker state to the UI (WebSocket) while the pointer is in use."""
        if self._on_action_executed is None:
            return
        state = self._mouse_control.debug_state() if pointer_active else None
        if state is None:
            if pointer_active:
                # Engaged but no track (yet): say so once, so a UI can show "point a finger"
                # right after engaging, not only after a track ended
                if self._debug_sent is not False:
                    self._debug_sent = False
                    self._send({"type": "pointer_debug", "active": False})
            else:
                if self._debug_sent:  # tell the UI once that the track ended
                    self._send({"type": "pointer_debug", "active": False})
                self._debug_sent = None  # unknown again: the next engagement reports afresh
            return
        self._debug_sent = True
        state.update({"type": "pointer_debug", "active": True, "engaged": self.engaged})
        self._send(state)

    def _send(self, message: Dict[str, Any]) -> None:
        if self._on_action_executed is None:
            return
        try:
            self._on_action_executed(message)
        except Exception as e:
            logger.warning(f"callback failed: {e}")

    # The pointer state is repeated this often even when nothing changed
    POINTER_STATE_HEARTBEAT_S = 1.0

    def _notify_pointer_state(self) -> None:
        if self._on_action_executed is None or self._engage_gate is None:
            return
        self._notified_progress = self._engage_gate.progress
        self._notified_at = time.monotonic()
        try:
            self._on_action_executed({
                "type": "pointer_state",
                "engaged": self._engage_gate.engaged,
                "progress": round(self._engage_gate.progress, 2),
            })
        except Exception as e:
            logger.warning(f"pointer_state callback failed: {e}")

    # A pinch that is not seen for this long is released (hand lost mid-drag)
    PINCH_LOST_GRACE_S: float = 0.3

    def _release_if_lost(
        self,
        hands: List[DetectedHand],
        pointer_active: bool,
        pointer_hand: Optional[DetectedHand] = None,
    ) -> List[Action]:
        """Let go of the mouse button when the pinch is over or control is lost."""
        if not self._mouse_control.button_down:
            return []
        now = time.monotonic()
        if pointer_active:
            if pointer_hand is not None and pointer_hand.gesture == GestureType.OK_SIGN:
                return []  # the driving hand is still pinching (another hand's pinch does not count)
            # The pinching hand is *lost* when no hand of its type is visible (a visible hand that
            # does not pinch has opened its fingers: that is a release). Another hand being in view
            # does not make the loss any less brief.
            lost = not any(h.hand_type == self._pinch_hand_type for h in hands)
            if lost and now - self._last_pinch_time <= self.PINCH_LOST_GRACE_S:
                return []  # hand lost for a moment: hold the button
        # fingers parted, hand gone for good, or control released
        held = now - self._press_started
        if self._mouse_control.release(now) == ActionResult.FAILURE:
            logger.warning("Mouse button release failed; will retry")
            return []
        action = Action(
            action_type=ActionType.MOUSE_CLICK,
            action_name="mouse_click",
            payload={"held_s": round(held, 2)},
            timestamp=time.time(),
        )
        self._notify_executed(
            action_name="mouse_click",
            label="Mouse drag" if held > 0.4 else "Mouse click",
            gesture=GestureType.OK_SIGN,
            timestamp=action.timestamp,
            cooldown_ms=0,
        )
        return [action]

    def _select_pointer_hand(self, hands: List[DetectedHand]) -> Optional[DetectedHand]:
        """The one hand that moves the cursor this frame.

        Of the hands pointing or pinching, the one closest to where the pointer
        was last tracked (the hand keeps its identity from frame to frame);
        with no track yet, the most confident one.
        """
        candidates = [
            h for h in hands
            if h.gesture in (GestureType.POINTING, GestureType.OK_SIGN)
            and h.landmarks and len(h.landmarks) > 8
        ]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        tracked = self._mouse_control.tracked_position()
        if tracked is None:
            return max(candidates, key=lambda h: h.gesture_confidence)
        return min(
            candidates,
            key=lambda h: math.hypot(h.landmarks[8][0] - tracked[0], h.landmarks[8][1] - tracked[1]),
        )

    def _select_scroll_hand(self, hands: List[DetectedHand]) -> Optional[DetectedHand]:
        """The one hand that scrolls: the one at the height scrolling continues from, else the first."""
        if self._scroll_gesture is None:
            return None
        candidates = [
            h for h in hands
            if h.gesture == self._scroll_gesture and h.landmarks and len(h.landmarks) > 12
        ]
        if not candidates:
            return None
        if self._scroll_last_y is None or len(candidates) == 1:
            return max(candidates, key=lambda h: h.gesture_confidence)
        return min(
            candidates,
            key=lambda h: abs((h.landmarks[8][1] + h.landmarks[12][1]) / 2.0 - self._scroll_last_y),
        )

    def _scroll(self, hand: DetectedHand) -> None:
        if not hand.landmarks or len(hand.landmarks) < 13:
            return
        y = (hand.landmarks[8][1] + hand.landmarks[12][1]) / 2.0
        if self._scroll_last_y is not None:
            dy = self._scroll_last_y - y  # fingers up = positive = scroll up
            if abs(dy) >= 0.002:  # ignore landmark jitter between two frames
                self._scroll_acc += dy * self._scroll_gain
                self._scroll_last_y = y
            else:
                # Too small to tell from jitter: keep the reference, so a slow, steady motion
                # adds up over several frames until it exceeds the dead zone
                y = self._scroll_last_y
            steps = int(self._scroll_acc)
            if steps:
                self._scroll_acc -= steps
                self._mouse_control.scroll(steps)
        self._scroll_last_y = y

    # A pointing hand that vanishes for less than this keeps the cursor where
    # it is and the filter state; only a longer gap restarts the filter.
    POINTER_LOST_GRACE_S: float = 0.3

    def _pointer_lost(self) -> None:
        """Pointing is not seen this frame: restart smoothing after a grace period."""
        if time.monotonic() - self._last_pointing_time > self.POINTER_LOST_GRACE_S:
            self._mouse_control.reset_smoothing()
        else:
            self._mouse_control.coast()  # keep gliding along the finger's path

    def enable_mouse_control(self) -> None:
        """Enable finger-pointer mouse control."""
        self._mouse_enabled = True
        logger.info("Mouse control enabled")

    def disable_mouse_control(self) -> None:
        """Disable finger-pointer mouse control."""
        self._mouse_enabled = False
        self._mouse_control.release()
        self._mouse_control.reset_smoothing()
        self._drop_engagement()
        logger.info("Mouse control disabled")

    @property
    def mapper(self) -> ActionMapper:
        """Get the action mapper."""
        return self._mapper

    @property
    def is_enabled(self) -> bool:
        """Check if enabled."""
        return self._enabled

    @property
    def mouse_control_enabled(self) -> bool:
        """Check if mouse control is enabled."""
        return self._mouse_enabled


def create_action_executor(
    mapping: Optional[Dict[GestureType, str]] = None,
    cooldown_ms: int = 1000,
    commands_manager: Optional[CommandsManager] = None,
    mouse_control_enabled: bool = True,
    pointer_margin: float = 0.12,
    pointer_lookahead_ms: float = 20.0,
    engage_gate: Optional[EngageGate] = None,
    press_lag_ms: float = 150.0,
    scroll_gesture: Optional[GestureType] = GestureType.PEACE,
    scroll_gain: float = 30.0,
    keyboard_layout: str = "auto",
    pointer_mode: str = "absolute",
    pointer_monitor: str = "focused",
    pointer_gain_min: float = 0.6,
    pointer_gain_max: float = 2.5,
    tracker_params: Optional[Dict[str, float]] = None,
) -> ActionExecutor:
    """Factory to create action executor.

    Args:
        mapping: Custom gesture to action mapping (ignored when commands_manager provided)
        cooldown_ms: Default cooldown
        commands_manager: Persistent command store
        mouse_control_enabled: Enable finger-pointer mouse control
        pointer_margin: Unused frame border for the pointer
        pointer_lookahead_ms: Pointer lookahead in milliseconds
        engage_gate: Gate the pointer must be engaged through (None = always on)
        press_lag_ms: Press the button where the cursor was this long ago
        scroll_gesture: Gesture that scrolls (None = off)
        scroll_gain: Wheel steps per frame height of hand movement
        keyboard_layout: "auto" or a layout such as "de" for key presses
        pointer_mode: "absolute" or "relative"
        pointer_monitor: "focused", "all" or a monitor name (Hyprland)
        pointer_gain_min: Relative mode gain at rest
        pointer_gain_max: Relative mode gain at high finger speed
        tracker_params: Overrides for the fingertip tracker

    Returns:
        ActionExecutor instance
    """
    mapper = ActionMapper(mapping, commands_manager=commands_manager)
    return ActionExecutor(
        mapper=mapper,
        cooldown_ms=cooldown_ms,
        mouse_control_enabled=mouse_control_enabled,
        pointer_margin=pointer_margin,
        pointer_lookahead_ms=pointer_lookahead_ms,
        engage_gate=engage_gate,
        press_lag_ms=press_lag_ms,
        scroll_gesture=scroll_gesture,
        scroll_gain=scroll_gain,
        keyboard_layout=keyboard_layout,
        pointer_mode=pointer_mode,
        pointer_monitor=pointer_monitor,
        pointer_gain_min=pointer_gain_min,
        pointer_gain_max=pointer_gain_max,
        tracker_params=tracker_params,
    )
