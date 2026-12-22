"""Common config infrastructure.

CODEMAP:
- PerformanceConfig ... CameraConfig: the settings of each section, with their defaults
- CammyConfig: all sections; parse() reads untrusted JSON data and says what it could not use
- ConfigManager: config.json on disk; load_problem says what is wrong with the file,
  and a file with problems is copied aside before it is overwritten
"""

import difflib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field, fields, asdict
from threading import Lock


logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.home() / ".config" / "cammy"


@dataclass
class PerformanceConfig:
    """Performance-related configuration."""

    tier: str = "auto"  # auto, high, medium, low
    target_fps: int = 15
    # Face recognition is heavy and identities change slowly: cap its rate so
    # it does not take CPU away from hand tracking. 0 = every frame.
    face_fps: int = 5
    # Run face recognition in its own low-priority process (hand tracking latency
    # +5 ms instead of +22 ms median while recognising). False = in a thread.
    face_process: bool = True
    face_nice: int = 15
    face_threads: int = 2
    # Body pose detection runs at this rate (it costs about 20 ms of CPU per frame)
    pose_fps: int = 10
    # The second camera (camera.second_device_index) is looked at this often
    depth_fps: int = 15
    frame_skip: int = 1
    detection_resolution: tuple = (320, 240)
    parallel_processing: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DetectionConfig:
    """Detection-related configuration."""

    face_similarity_threshold: float = 0.65
    gesture_confidence_threshold: float = 0.80
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    max_faces: int = 5
    max_hands: int = 2
    # Brighten dark frames before hand detection (the preview and recordings
    # stay untouched): "auto" (only when dark), "on" or "off". Keeps tracking
    # reliable in dim light now that camera.keep_framerate trades brightness
    # for frame rate.
    low_light_boost: str = "auto"
    # Motion gestures: swipes with an open hand (left/right/up/down) and grab
    # (open hand closes to a fist). A swipe has to travel `swipe_min_distance`
    # of the picture; raise it when ordinary movement triggers swipes.
    # Body poses (arms up, one arm up, T-pose, leaning): detect them at all,
    # and how long a pose has to be held before it counts
    pose_enabled: bool = True
    pose_hold_ms: int = 500
    motion_gestures: bool = True
    swipe_min_distance: float = 0.2
    # Push and pull (open hand towards / away from the camera); needs a second camera.
    # The hand has to travel `push_min_distance_cm`.
    depth_gestures: bool = True
    push_min_distance_cm: float = 10.0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ActionConfig:
    """Action-related configuration."""

    cooldown_ms: int = 1000
    enabled: bool = True
    # Small on-screen indicator of the pointer state (Wayland layer-shell HUD):
    # "off" or a position: top-right, top-left, bottom-right, bottom-left, top, bottom.
    screen_feedback: str = "top-right"
    # Border of the camera frame (each side, 0-0.45) the finger pointer ignores:
    # the hand is tracked badly at the edge, so the screen edges are reached
    # from inside the frame.
    pointer_margin: float = 0.12
    # How far ahead of the tracked finger the cursor is placed, to cancel the
    # camera-to-cursor delay. 0 = off; above ~40 the cursor gets jittery.
    pointer_lookahead_ms: float = 20.0
    # Pointer control only works while engaged: hold `engage_gesture` for
    # `engage_hold_ms` to take over the mouse, hold `disengage_gesture` (or leave
    # the camera for `engage_lost_timeout_s`) to release it. The two gestures are
    # then reserved and do not trigger their mapped actions. False = always on.
    # A pinch (thumb tip to index tip) is the left mouse button: a short pinch
    # clicks, a held one drags. The button goes down where the cursor was
    # `press_lag_ms` ago, because the fingertip moves while the fingers close.
    press_lag_ms: float = 150.0
    # "absolute": the cursor is where the finger is in the camera frame.
    # "relative": the cursor moves by the finger's movement, like a touchpad
    # (slow = precise, fast = covers the screen; lift and re-engage the hand
    # to reposition it without moving the cursor).
    pointer_mode: str = "absolute"
    # Screen area the camera maps onto (Hyprland): "focused" (follows focus), "all"
    # (every monitor as one area) or a monitor name such as "DP-1". $CAMMY_MONITOR overrides.
    pointer_monitor: str = "focused"
    # Relative mode: cursor movement per finger movement when slow / when fast
    pointer_gain_min: float = 0.6
    pointer_gain_max: float = 2.5
    # Gesture that scrolls with vertical hand movement ("" = off, e.g. to keep
    # its mapped action) and its speed in wheel steps per camera-frame height
    # (negative inverts the direction).
    # Keyboard layout for key presses through ydotool: "auto" (the layout in use:
    # Hyprland, $XKB_DEFAULT_LAYOUT, localectl, then the locale) or e.g. "de", "de:nodeadkeys"
    keyboard_layout: str = "auto"
    # Virtual keyboard on the table (two cameras): wanted size of a key. Keys get
    # smaller (down to 2.2 cm) when the keyboard does not fit into both pictures.
    keyboard_key_cm: float = 3.0
    scroll_gesture: str = "peace"
    scroll_gain: float = 30.0
    # Overrides for the fingertip tracker (see FingerTracker; written by
    # `python -m cammy.tools.tune_pointer --write-config`), e.g. {"accel_rest": 0.6}
    tracker: Dict[str, float] = field(default_factory=dict)
    require_engage: bool = True
    engage_gesture: str = "open_palm"
    disengage_gesture: str = "fist"
    engage_hold_ms: int = 500
    engage_lost_timeout_s: float = 3.0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ServerConfig:
    """Server-related configuration."""

    host: str = "127.0.0.1"
    port: int = 50765
    ws_heartbeat_interval: int = 30

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class CameraConfig:
    """Camera-related configuration."""

    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    auto_exposure: bool = True
    # Webcams lower their frame rate in dim light (30 -> 10 fps) when auto
    # exposure is on. True keeps the rate and accepts a darker image.
    keep_framerate: bool = True
    # A second camera beside the first one gives each hand a position in space
    # (in cm). None = no second camera. The two calibrate themselves on your
    # hand; baseline_cm is the distance between the two lenses, which you measure.
    second_device_index: Optional[int] = None
    baseline_cm: float = 20.0
    # Horizontal field of view the calibration starts from; it finds the real one
    fov_degrees: float = 65.0

    def to_dict(self) -> Dict:
        return asdict(self)


def _usable_value(value: Any, default: Any) -> Tuple[bool, Any]:
    """Whether a JSON value fits a setting with this default, and the value to use."""
    if default is None:  # second_device_index: a number or nothing
        default = 0 if value is not None else None
    if default is None or (isinstance(default, str) and value is None):
        return True, default if default is None else ""
    if isinstance(default, bool):
        return isinstance(value, bool), value
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, value
        if isinstance(default, int) and isinstance(value, float):
            return value.is_integer(), int(value) if value.is_integer() else value
        return True, value
    if isinstance(default, tuple):
        return isinstance(value, (list, tuple)), value
    return isinstance(value, type(default)), value


def _unknown(name: str, known: List[str]) -> str:
    """Message for a name that does not exist, with the closest one that does."""
    close = difflib.get_close_matches(name.rpartition(".")[2], known, n=1)
    return f"{name} does not exist" + (f" (did you mean {close[0]}?)" if close else "")


@dataclass
class CammyConfig:
    """Main configuration for cammy system."""

    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)

    @classmethod
    def from_dict(cls, data: Dict) -> "CammyConfig":
        """Create from dictionary; what cannot be used keeps its default (see parse())."""
        return cls.parse(data)[0]

    @classmethod
    def parse(cls, data: Any) -> Tuple["CammyConfig", List[str]]:
        """Read settings from JSON data.

        One wrong setting must not cost the others: it keeps its default and is reported.

        Returns:
            The configuration, and one short text for each thing that was ignored.
        """
        config = cls()
        if not isinstance(data, dict):
            return config, ["the file has to contain one { … } object"]
        sections = [f.name for f in fields(cls)]
        ignored: List[str] = []
        for section, values in data.items():
            if section not in sections:
                ignored.append(_unknown(section, sections))
                continue
            if not isinstance(values, dict):
                ignored.append(f"{section} has to be a {{ … }} object")
                continue
            target = getattr(config, section)
            names = [f.name for f in fields(target)]
            for name, value in values.items():
                if name not in names:
                    ignored.append(_unknown(f"{section}.{name}", names))
                    continue
                usable, value = _usable_value(value, getattr(target, name))
                if usable:
                    setattr(target, name, value)
                else:
                    ignored.append(f"{section}.{name} cannot be {json.dumps(value)}")
        return config, ignored

    def to_dict(self) -> Dict:
        return {
            "performance": self.performance.to_dict(),
            "detection": self.detection.to_dict(),
            "action": self.action.to_dict(),
            "server": self.server.to_dict(),
            "camera": self.camera.to_dict(),
        }


class ConfigManager:
    """Thread-safe configuration manager."""

    def __init__(self, config_dir: Optional[Path] = None):
        """Initialize config manager.

        Args:
            config_dir: Custom config directory (default: ~/.config/cammy)
        """
        self._config_dir = config_dir or DEFAULT_CONFIG_DIR
        self._config_file = self._config_dir / "config.json"
        self._config: Optional[CammyConfig] = None
        self._load_problem: Optional[str] = None
        self._backup: Optional[Path] = None  # copy of a file with problems, once it was overwritten
        self._lock = Lock()
        self._ensure_config_dir()

    def _ensure_config_dir(self) -> None:
        """Ensure config directory exists."""
        self._config_dir.mkdir(parents=True, exist_ok=True)

    def _load_from_file(self) -> CammyConfig:
        """Load config from file."""
        self._load_problem = None
        self._backup = None
        if not self._config_file.exists():
            return CammyConfig()

        try:
            with open(self._config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            self._load_problem = (
                f"it is not valid JSON (line {e.lineno}, column {e.colno}: {e.msg}), "
                "so all settings are at their defaults."
            )
            return CammyConfig()
        except (OSError, ValueError) as e:
            self._load_problem = f"it cannot be read ({e}), so all settings are at their defaults."
            return CammyConfig()

        config, ignored = CammyConfig.parse(data)
        if ignored:
            self._load_problem = f"{'; '.join(ignored)}. Ignored; the other settings are used."
        return config

    @property
    def load_problem(self) -> Optional[Tuple[str, str]]:
        """(what is wrong with the config file, how to fix it), None when it was read completely."""
        if self._load_problem is None:
            return None
        if self._backup is not None:
            return self._load_problem, (
                f"The file was saved again since; your version is in {self._backup}. "
                f"Stop the backend, correct it, copy it over {self._config_file}, and start again."
            )
        return self._load_problem, f"Correct {self._config_file} and restart the backend."

    def _back_up_file_with_problems(self) -> None:
        """Keep what the user wrote before a save replaces it."""
        if self._load_problem is None or self._backup is not None or not self._config_file.exists():
            return
        backup = self._config_file.with_name("config.json.broken")
        number = 2
        while backup.exists():
            backup = self._config_file.with_name(f"config.json.broken-{number}")
            number += 1
        shutil.copy2(self._config_file, backup)
        self._backup = backup
        logger.warning("config.json had problems and is saved again; the old file is in %s", backup)

    def _save_to_file(self) -> None:
        """Save config to file."""
        if self._config is None:
            return

        self._back_up_file_with_problems()
        with open(self._config_file, "w", encoding="utf-8") as f:
            json.dump(self._config.to_dict(), f, indent=2)

    def load(self) -> CammyConfig:
        """Load configuration."""
        with self._lock:
            self._config = self._load_from_file()
            return self._config

    def save(self, config: Optional[CammyConfig] = None) -> None:
        """Save configuration."""
        with self._lock:
            if config is not None:
                self._config = config
            self._save_to_file()

    def get(self) -> CammyConfig:
        """Get current configuration."""
        with self._lock:
            if self._config is None:
                self._config = self._load_from_file()
            return self._config

    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with partial updates."""
        with self._lock:
            if self._config is None:
                self._config = self._load_from_file()

            # Apply updates to nested configs
            for key, value in updates.items():
                if key in ("performance", "detection", "action", "server", "camera"):
                    if hasattr(self._config, key):
                        nested = getattr(self._config, key)
                        if isinstance(value, dict):
                            for k, v in value.items():
                                if hasattr(nested, k):
                                    setattr(nested, k, v)

            self._save_to_file()

    @property
    def config_dir(self) -> Path:
        """Get config directory."""
        return self._config_dir

    @property
    def config_file(self) -> Path:
        """Get config file path."""
        return self._config_file


# Global config manager instance
_config_manager: Optional[ConfigManager] = None


def get_config_manager(config_dir: Optional[Path] = None) -> ConfigManager:
    """Get global config manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_dir)
    return _config_manager
