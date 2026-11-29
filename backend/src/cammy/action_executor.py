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

import time
import threading
import json
from pathlib import Path
from typing import Optional, Dict, Any, Callable, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .common.logging import setup_logger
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

    # ydotool button codes: low bits pick the button, 0x40 = press, 0x80 = release
    BTN_LEFT_DOWN = "0x40"
    BTN_LEFT_UP = "0x80"
    BTN_LEFT_CLICK = "0xC0"  # down + up

    def click(self, button_code: str = BTN_LEFT_CLICK) -> bool:
        if not self._ydotool:
            return False
        import subprocess

        r = subprocess.run(
            [self._ydotool, "click", button_code], env=self._env, capture_output=True, timeout=2
        )
        return r.returncode == 0


class MouseControlAction:
    """Mouse cursor movement and click actions via finger pointer tracking.

    Uses exponential moving average (EMA) smoothing to reduce jitter.
    The X axis is mirrored so that moving the finger right moves the cursor
    right, matching the typical mirrored camera preview.
    """

    def __init__(self, smoothing: float = 0.2):
        """Initialize mouse control action.

        Args:
            smoothing: EMA alpha (0–1). Lower = smoother but laggier.
        """
        self._smoothing = smoothing
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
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

    def _apply_ema(self, new_value: float, smooth_value: Optional[float]) -> float:
        """Apply one EMA step: alpha * new + (1-alpha) * old."""
        if smooth_value is None:
            return new_value
        return self._smoothing * new_value + (1 - self._smoothing) * smooth_value

    def move(self, norm_x: float, norm_y: float) -> ActionResult:
        """Move the cursor to a normalised position (0–1).

        Args:
            norm_x: Normalised X in camera frame (0 = left, 1 = right)
            norm_y: Normalised Y in camera frame (0 = top,  1 = bottom)

        Returns:
            ActionResult
        """
        if not self._pyautogui and not self._hypr:
            return ActionResult.SKIP

        # Mirror X so that right-in-camera → right-on-screen
        mirrored_x = 1.0 - norm_x

        # EMA smoothing
        self._smooth_x = self._apply_ema(mirrored_x, self._smooth_x)
        self._smooth_y = self._apply_ema(norm_y, self._smooth_y)

        screen_w, screen_h = self._get_screen_size()
        # Clamp to the last pixel: 1.0 * width is one past the edge, which on a
        # multi-monitor layout is the neighbouring monitor.
        screen_x = min(int(max(0.0, min(self._smooth_x, 1.0)) * screen_w), screen_w - 1)
        screen_y = min(int(max(0.0, min(self._smooth_y, 1.0)) * screen_h), screen_h - 1)

        try:
            if self._hypr:
                ok = self._hypr.move_to(screen_x, screen_y)
                return ActionResult.SUCCESS if ok else ActionResult.FAILURE
            self._pyautogui.moveTo(screen_x, screen_y, duration=0)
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

    def set_button(self, pressed: bool) -> ActionResult:
        """Send one left-button transition for a tracked pinch."""
        try:
            if self._hypr:
                code = HyprlandPointer.BTN_LEFT_DOWN if pressed else HyprlandPointer.BTN_LEFT_UP
                return ActionResult.SUCCESS if self._hypr.click(code) else ActionResult.FAILURE
            if self._pyautogui:
                transition = self._pyautogui.mouseDown if pressed else self._pyautogui.mouseUp
                transition(button="left")
                return ActionResult.SUCCESS
            return ActionResult.SKIP
        except Exception as exc:
            logger.error(f"Mouse button transition failed: {exc}")
            return ActionResult.FAILURE

    def reset_smoothing(self) -> None:
        """Reset EMA state so the next move starts without lag."""
        self._smooth_x = None
        self._smooth_y = None


class ActionExecutor:
    """Main action executor with gesture mapping and debouncing."""

    # Cooldown for the built-in mouse click (OK_SIGN gesture), in milliseconds.
    MOUSE_CLICK_COOLDOWN_MS: int = 800

    def __init__(
        self,
        mapper: Optional[ActionMapper] = None,
        cooldown_ms: int = 1000,
        mouse_control_enabled: bool = True,
    ):
        """Initialize action executor.

        Args:
            mapper: Gesture to action mapper
            cooldown_ms: Default cooldown between triggers
            mouse_control_enabled: Enable finger-pointer mouse control
        """
        self._mapper = mapper or ActionMapper()
        self._cooldown_ms = cooldown_ms

        self._key_press = KeyPressAction()
        self._webhook = WebhookAction()
        self._shell = ShellAction()
        self._mouse_control = MouseControlAction()

        # Debounce tracking
        self._last_action_time: Dict[str, float] = {}
        self._lock = threading.Lock()

        self._enabled = True
        self._mouse_enabled = mouse_control_enabled
        self._drag_hand = None
        self._drag_lock = threading.RLock()
        self._release_failures = 0

        # Callback called after each successful action
        self._on_action_executed: Optional[Callable[[Dict[str, Any]], None]] = None

    RELEASE_FAILURE_WARN_AFTER = 3

    def release_drag(self) -> None:
        """Release a held drag button. A failed release stays pending and is retried."""
        with self._drag_lock:
            if self._drag_hand is None:
                return
            if self._mouse_control.set_button(False) == ActionResult.SUCCESS:
                self._drag_hand = None
                self._release_failures = 0
                return
            self._release_failures += 1
            if self._release_failures == self.RELEASE_FAILURE_WARN_AFTER:
                logger.error(
                    "Mouse button release failed %d times; the button may be stuck down",
                    self._release_failures,
                )

    def _press_drag(self, hand_type) -> ActionResult:
        """Press the button unless the executor was disabled meanwhile."""
        with self._drag_lock:
            if not (self._enabled and self._mouse_enabled):
                return ActionResult.SKIP
            result = self._mouse_control.set_button(True)
            if result == ActionResult.SUCCESS:
                self._drag_hand = hand_type
            return result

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
        A tracked OK_SIGN holds the left button until the pinch ends.
        All other gestures are dispatched through the normal gesture→action mapping.

        Args:
            hands: List of detected hands

        Returns:
            List of executed actions
        """
        pinch = next((h for h in hands if h.gesture == GestureType.OK_SIGN
                      and h.landmarks and len(h.landmarks) > 8
                      and self._drag_hand in (None, h.hand_type)), None)
        if pinch is None or not self._enabled or not self._mouse_enabled:
            self.release_drag()
        if not self._enabled or not hands:
            # Reset mouse smoothing when no hands are visible
            if self._mouse_enabled:
                self._mouse_control.reset_smoothing()
            return []

        executed = []

        # Reset smoothing when no hand is pointing this frame
        if self._mouse_enabled and pinch is None and not any(h.gesture == GestureType.POINTING for h in hands):
            self._mouse_control.reset_smoothing()

        for hand in hands:
            gesture = hand.gesture
            if gesture == GestureType.UNKNOWN or gesture == GestureType.NONE:
                continue

            # ── Mouse pointer control ──────────────────────────────────────
            if self._mouse_enabled and gesture == GestureType.POINTING:
                if pinch is None and self._drag_hand is None and hand.landmarks and len(hand.landmarks) > 8:
                    self._mouse_control.move(hand.landmarks[8][0], hand.landmarks[8][1])
                # POINTING is reserved for cursor movement; skip regular actions
                continue

            if self._mouse_enabled and gesture == GestureType.OK_SIGN:
                # Tracked pinches can drag. Gesture-only events use discrete clicks.
                if hand.landmarks and len(hand.landmarks) > 8:
                    if hand is not pinch:
                        continue
                    self._mouse_control.move(*hand.landmarks[8][:2])
                    if self._drag_hand is not None:
                        continue
                    result = self._press_drag(hand.hand_type)
                elif self._check_cooldown("mouse_click", self.MOUSE_CLICK_COOLDOWN_MS):
                    result = self._mouse_control.click()
                else:
                    continue
                if result == ActionResult.SUCCESS:
                    self._update_cooldown("mouse_click")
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

        if cmd_type == "webhook":
            return self._webhook.execute(config.payload)
        elif cmd_type == "shell":
            return self._shell.execute(config.payload)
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
        with self._drag_lock:
            self._enabled = False
            self.release_drag()

    def enable_mouse_control(self) -> None:
        """Enable finger-pointer mouse control."""
        self._mouse_enabled = True
        logger.info("Mouse control enabled")

    def disable_mouse_control(self) -> None:
        """Disable finger-pointer mouse control."""
        with self._drag_lock:
            self._mouse_enabled = False
            self.release_drag()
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
) -> ActionExecutor:
    """Factory to create action executor.

    Args:
        mapping: Custom gesture to action mapping (ignored when commands_manager provided)
        cooldown_ms: Default cooldown
        commands_manager: Persistent command store
        mouse_control_enabled: Enable finger-pointer mouse control

    Returns:
        ActionExecutor instance
    """
    mapper = ActionMapper(mapping, commands_manager=commands_manager)
    return ActionExecutor(mapper=mapper, cooldown_ms=cooldown_ms, mouse_control_enabled=mouse_control_enabled)
