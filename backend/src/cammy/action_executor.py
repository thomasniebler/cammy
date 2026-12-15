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
from pathlib import Path
from typing import Optional, Dict, Any, Callable, List, Tuple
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


class KeyPressAction:
    """Execute keyboard press actions."""

    def __init__(self):
        """Initialize key press action."""
        self._pyautogui = None
        if PYAUTOGUI_AVAILABLE:
            import pyautogui

            self._pyautogui = pyautogui
            self._pyautogui.FAILSAFE = True
            self._pyautogui.PAUSE = 0.1
            logger.info("KeyPressAction initialized with pyautogui")
        else:
            logger.warning("pyautogui not available")

    def execute(self, payload: Dict[str, Any]) -> ActionResult:
        """Execute key press.

        Args:
            payload: {"key": "play", "count": 1}

        Returns:
            ActionResult
        """
        if not self._pyautogui:
            logger.debug("KeyPress skipped (no pyautogui)")
            return ActionResult.SKIP

        key = payload.get("key", "")
        count = payload.get("count", 1)

        try:
            for _ in range(count):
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
    The camera is mapped onto one monitor: ``$CAMMY_MONITOR`` if set, else the
    monitor that is focused when the backend starts.
    """

    def __init__(self) -> None:
        import os
        import shutil

        self.available = False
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
            self._load_monitor(os.environ.get("CAMMY_MONITOR"))
        except Exception as e:
            logger.warning(f"Hyprland monitor lookup failed: {e}")
            return
        self.available = True
        if not (self._ydotool and os.path.exists(self._env["YDOTOOL_SOCKET"])):
            logger.warning("ydotool/ydotoold not available: pointer will move but not click")
            self._ydotool = None
        logger.info(f"Hyprland pointer control on {self.monitor} {self.size} at {self.origin}")

    def _load_monitor(self, wanted: Optional[str]) -> None:
        import subprocess

        out = subprocess.run(
            ["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=3, check=True
        ).stdout
        monitors = json.loads(out)
        chosen = next((m for m in monitors if m["name"] == wanted), None) if wanted else None
        chosen = chosen or next((m for m in monitors if m.get("focused")), monitors[0])
        scale = chosen.get("scale", 1.0) or 1.0
        self.monitor = chosen["name"]
        self.origin = (int(chosen["x"]), int(chosen["y"]))
        width, height = chosen["width"], chosen["height"]
        # Hyprland reports the untransformed pixel size; for 90/270 degree
        # rotations (transform 1, 3 and the flipped 5, 7) logical width/height swap.
        if int(chosen.get("transform", 0) or 0) % 2 == 1:
            width, height = height, width
        self.size = (int(width / scale), int(height / scale))

    def _dispatch(self, command: str) -> bool:
        import socket

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect(self._sock_path)
            sock.sendall(command.encode())
            return sock.recv(256).decode().strip() == "ok"

    def move_to(self, x: int, y: int) -> bool:
        return self._dispatch(f"dispatch movecursor {self.origin[0] + x} {self.origin[1] + y}")

    def click(self) -> bool:
        if not self._ydotool:
            return False
        import subprocess

        # 0xC0 = left button down + up
        r = subprocess.run(
            [self._ydotool, "click", "0xC0"], env=self._env, capture_output=True, timeout=2
        )
        return r.returncode == 0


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

    def __init__(self, margin: float = 0.12, lookahead_ms: float = 20.0):
        """Initialize mouse control action.

        Args:
            margin: Fraction of the camera frame, on each side, that is not used.
                The hand is tracked badly at the frame edge, so the screen edges
                are reached from inside the frame instead (0 = whole frame).
            lookahead_ms: How far ahead of the tracked finger the cursor is put,
                to cancel camera-to-cursor delay (0 = off). More than ~40 ms
                makes the cursor jittery.
        """
        self._margin = min(max(margin, 0.0), 0.45)
        self._lookahead_s = max(lookahead_ms, 0.0) / 1000.0
        self._last_pixel: Optional[Tuple[int, int]] = None
        self._tracker = FingerTracker()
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
        pointer = HyprlandPointer()
        if pointer.available:
            self._hypr = pointer
            logger.info("MouseControlAction using Hyprland backend")

        if self._hypr is None and PYAUTOGUI_AVAILABLE:
            import pyautogui

            self._pyautogui = pyautogui
            self._pyautogui.FAILSAFE = False
            self._pyautogui.PAUSE = 0
            logger.info("MouseControlAction initialized")
        elif self._hypr is None:
            logger.warning("pyautogui not available for mouse control")

    def _get_screen_size(self) -> Tuple[int, int]:
        if self._hypr:
            return self._hypr.size
        if self._screen_size is None and self._pyautogui:
            self._screen_size = self._pyautogui.size()
        return self._screen_size or (1920, 1080)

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
        self._tracker.update(1.0 - norm_x, norm_y, now)
        return self._move_to_track()

    def coast(self, timestamp: Optional[float] = None) -> ActionResult:
        """The finger was not seen this frame: carry on along its trajectory."""
        if not self._tracker.active:
            return ActionResult.SKIP
        now = time.monotonic() if timestamp is None else timestamp
        if self._record:
            self._record.write(f"{now:.4f},,\n")  # a frame without a finger
        self._tracker.coast(now)
        return self._move_to_track()

    def _move_to_track(self) -> ActionResult:
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP
        target = self._tracker.predicted(self._lookahead_s)
        if target is None:
            return ActionResult.SKIP
        smooth_x = self._to_active(target[0])
        smooth_y = self._to_active(target[1])

        screen_w, screen_h = self._get_screen_size()
        # Clamp to the last pixel: 1.0 * width is one past the edge, which on a
        # multi-monitor layout is the neighbouring monitor.
        screen_x = min(int(max(0.0, min(smooth_x, 1.0)) * screen_w), screen_w - 1)
        screen_y = min(int(max(0.0, min(smooth_y, 1.0)) * screen_h), screen_h - 1)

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


class ActionExecutor:
    """Main action executor with gesture mapping and debouncing."""

    # Cooldown for the built-in mouse click (OK_SIGN gesture), in milliseconds.
    MOUSE_CLICK_COOLDOWN_MS: int = 800

    def __init__(
        self,
        mapper: Optional[ActionMapper] = None,
        cooldown_ms: int = 1000,
        mouse_control_enabled: bool = True,
        pointer_margin: float = 0.12,
        pointer_lookahead_ms: float = 20.0,
        engage_gate: Optional[EngageGate] = None,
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
        """
        self._mapper = mapper or ActionMapper()
        self._cooldown_ms = cooldown_ms

        self._key_press = KeyPressAction()
        self._webhook = WebhookAction()
        self._shell = ShellAction()
        self._mouse_control = MouseControlAction(margin=pointer_margin, lookahead_ms=pointer_lookahead_ms)
        self._last_pointing_time = 0.0
        self._engage_gate = engage_gate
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

    def set_on_action_executed(self, callback: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Set a callback invoked after each executed action.

        The callback receives a dict with keys:
            type, action_name, label, gesture, timestamp, cooldown_ms
        """
        self._on_action_executed = callback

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

        if not self._enabled or not hands:
            # Reset mouse smoothing when no hands are visible
            if not self._enabled:
                self._mouse_control.reset_smoothing()  # disabled: no cursor output, not even coasting
            elif pointer_active:
                self._pointer_lost()
            return []

        executed = []

        # Reset smoothing when no hand is pointing this frame
        if pointer_active and not any(h.gesture == GestureType.POINTING for h in hands):
            if any(h.gesture == GestureType.OK_SIGN for h in hands):
                pass  # a click is requested: hold the cursor where it is, do not glide away from the target
            else:
                self._pointer_lost()

        for hand in hands:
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

            # ── Mouse pointer control ──────────────────────────────────────
            if self._mouse_enabled and gesture == GestureType.POINTING:
                if hand.landmarks and len(hand.landmarks) > 8:
                    self._last_pointing_time = time.monotonic()
                    self._mouse_control.move(hand.landmarks[8][0], hand.landmarks[8][1])
                # POINTING is reserved for cursor movement; skip regular actions
                continue

            if self._mouse_enabled and gesture == GestureType.OK_SIGN:
                # OK_SIGN (pinch) = left click with debounce
                if self._check_cooldown("mouse_click", self.MOUSE_CLICK_COOLDOWN_MS):
                    result = self._mouse_control.click()
                    self._update_cooldown("mouse_click")
                    if result != ActionResult.FAILURE:
                        action = Action(
                            action_type=ActionType.MOUSE_CLICK,
                            action_name="mouse_click",
                            payload={},
                            timestamp=time.time(),
                        )
                        executed.append(action)
                        self._notify_executed(
                            action_name="mouse_click",
                            label="Mouse click",
                            gesture=gesture,
                            timestamp=action.timestamp,
                            cooldown_ms=self.MOUSE_CLICK_COOLDOWN_MS,
                        )
                # OK_SIGN is reserved for click; skip regular actions
                continue

            # ── Regular gesture → action dispatch ─────────────────────────
            action_config = self._mapper.get_action(gesture)
            if not action_config:
                continue

            # Check cooldown
            action_name = action_config.action_name
            if not self._check_cooldown(action_name, action_config.cooldown_ms):
                continue

            # Execute action
            result = self._execute_action(action_config)

            # Update cooldown regardless to prevent rapid retries
            self._update_cooldown(action_name)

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
                )

        return executed

    def _notify_executed(
        self,
        action_name: str,
        label: str,
        gesture: GestureType,
        timestamp: float,
        cooldown_ms: int,
    ) -> None:
        """Tell the action_executed callback (WebSocket broadcast) about an action."""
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
            })
        except Exception as e:
            logger.warning(f"action_executed callback failed: {e}")

    def _check_cooldown(self, action_name: str, cooldown_ms: int) -> bool:
        """Check if action is off cooldown."""
        with self._lock:
            last_time = self._last_action_time.get(action_name, 0)
            elapsed = (time.time() * 1000) - last_time
            return elapsed >= cooldown_ms

    def _update_cooldown(self, action_name: str) -> None:
        """Update last action time."""
        with self._lock:
            self._last_action_time[action_name] = time.time() * 1000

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

    def set_cooldown(self, action_name: str, cooldown_ms: int) -> None:
        """Set cooldown for a specific action."""
        config = self._mapper._action_configs.get(action_name)
        if config:
            config.cooldown_ms = cooldown_ms

    def enable(self) -> None:
        """Enable action execution."""
        self._enabled = True

    def disable(self) -> None:
        """Disable action execution."""
        self._enabled = False

    def shutdown(self) -> None:
        """Stop for good: no new actions, queued slow actions are cancelled.

        A shell command or webhook that is already running is left to finish.
        """
        self._enabled = False
        self._slow_actions.shutdown(wait=False, cancel_futures=True)

    @property
    def _pointer_active(self) -> bool:
        """Pointer control is on, and (if a gate is set) engaged."""
        return self._mouse_enabled and (
            self._engage_gate is None or self._engage_gate.engaged
        )

    @property
    def engaged(self) -> bool:
        """Whether pointer control is currently engaged (always True without a gate)."""
        return self._engage_gate is None or self._engage_gate.engaged

    def _update_engagement(self, hands: List[DetectedHand]) -> None:
        gate = self._engage_gate
        if gate is None or not self._mouse_enabled:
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
        self._mouse_control.reset_smoothing()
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
    )
