"""Common types for cammy pipeline."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum
import re
import uuid


class HandType(str, Enum):
    """Hand type enumeration."""

    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


class GestureType(str, Enum):
    """Gesture type enumeration."""

    FIST = "fist"
    OPEN_PALM = "open_palm"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    PEACE = "peace"
    POINTING = "pointing"
    OK_SIGN = "ok_sign"
    L_SHAPE = "l_shape"
    ROCK = "rock"
    # Motion gestures (common/motion.py): what a hand does over time
    SWIPE_LEFT = "swipe_left"
    SWIPE_RIGHT = "swipe_right"
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    GRAB = "grab"
    # Depth gestures (common/depth_motion.py): only with a second camera
    PUSH = "push"
    PULL = "pull"
    # Body poses (common/body_pose.py); left/right are the person's own
    ARMS_UP = "arms_up"
    LEFT_ARM_UP = "left_arm_up"
    RIGHT_ARM_UP = "right_arm_up"
    T_POSE = "t_pose"
    LEAN_LEFT = "lean_left"
    LEAN_RIGHT = "lean_right"
    UNKNOWN = "unknown"
    NONE = "none"


class ActionType(str, Enum):
    """Action type enumeration."""

    MEDIA_PLAY = "media_play"
    MEDIA_PAUSE = "media_pause"
    MEDIA_NEXT = "media_next"
    MEDIA_PREV = "media_prev"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    VOLUME_MUTE = "volume_mute"
    KEY_PRESS = "key_press"
    WEBHOOK = "webhook"
    SHELL = "shell"
    MOUSE_MOVE = "mouse_move"
    MOUSE_CLICK = "mouse_click"
    CUSTOM = "custom"


@dataclass
class BoundingBox:
    """Bounding box for detected objects."""

    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "BoundingBox":
        return cls(x=data["x"], y=data["y"], width=data["width"], height=data["height"])


@dataclass
class DetectedFace:
    """Detected face result."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    identity: Optional[str] = None
    confidence: float = 0.0
    embedding: Optional[List[float]] = None
    bbox: Optional[BoundingBox] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"id": self.id}
        if self.identity is not None:
            result["identity"] = self.identity
        if self.confidence > 0:
            result["confidence"] = round(self.confidence, 2)
        if self.bbox is not None:
            result["bbox"] = self.bbox.to_dict()
        return result


@dataclass
class DetectedHand:
    """Detected hand result."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    gesture: GestureType = GestureType.UNKNOWN
    gesture_confidence: float = 0.0
    hand_type: HandType = HandType.UNKNOWN
    landmarks: Optional[List[List[float]]] = None
    # Motion gesture completed in this frame (swipe, grab, push, pull), in addition to `gesture`
    motion: Optional[GestureType] = None
    # Where the palm is in space, in cm, seen from the first camera (x right,
    # y down, z away from it); only with a second camera (stereo_pipeline)
    position_cm: Optional[List[float]] = None
    # All 21 landmarks in space (21 x 3 array, cm), same frame; not sent anywhere
    points_cm: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "id": self.id,
            "type": self.gesture.value if self.gesture else GestureType.UNKNOWN.value,
            "confidence": round(self.gesture_confidence, 2),
            "hand": self.hand_type.value,
        }
        if self.motion is not None:
            result["motion"] = self.motion.value
        if self.position_cm is not None:
            result["position_cm"] = self.position_cm
        if self.landmarks:
            xs = [lm[0] for lm in self.landmarks]
            ys = [lm[1] for lm in self.landmarks]
            pad = 0.02
            x0, y0 = max(0.0, min(xs) - pad), max(0.0, min(ys) - pad)
            x1, y1 = min(1.0, max(xs) + pad), min(1.0, max(ys) + pad)
            # Normalised (0-1) bounding box around the whole hand
            result["bbox"] = {
                "x": round(x0, 4),
                "y": round(y0, 4),
                "width": round(x1 - x0, 4),
                "height": round(y1 - y0, 4),
            }
        if self.landmarks and len(self.landmarks) > 8:
            tip = {
                "x": round(self.landmarks[8][0], 4),
                "y": round(self.landmarks[8][1], 4),
            }
            # Index fingertip for every hand (used by the UI debug overlay)
            result["fingertip"] = tip
            if self.gesture == GestureType.POINTING:
                result["pointer"] = dict(tip)
        return result


@dataclass
class DetectedPose:
    """The person seen by the pose pipeline."""

    # Pose being held right now (a member of POSE_GESTURES), None for no pose
    pose: Optional[GestureType] = None
    # The pose on the one frame it starts to count (held long enough), else None
    started: Optional[GestureType] = None
    # 33 MediaPipe pose landmarks as [x, y, visibility] in picture coordinates
    landmarks: Optional[List[List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"pose": self.pose.value if self.pose else None}
        if self.landmarks:
            result["landmarks"] = [
                [round(p[0], 4), round(p[1], 4), round(p[2] if len(p) > 2 else 1.0, 2)]
                for p in self.landmarks
            ]
        return result


@dataclass
class Action:
    """Action to execute."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    action_type: ActionType = ActionType.CUSTOM
    action_name: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.action_type.value,
            "name": self.action_name,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }


@dataclass
class CameraFrame:
    """Camera frame data."""

    frame: Any  # numpy array
    timestamp: float
    width: int = 0
    height: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class PipelineResult:
    """Combined pipeline result."""

    timestamp: float
    faces: List[DetectedFace] = field(default_factory=list)
    hands: List[DetectedHand] = field(default_factory=list)
    actions: List[Action] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "faces": [f.to_dict() for f in self.faces],
            "hands": [h.to_dict() for h in self.hands],
            "actions": [a.to_dict() for a in self.actions],
        }


# Gestures made by moving the hand (common/motion.py)
MOTION_GESTURES = (
    GestureType.SWIPE_LEFT,
    GestureType.SWIPE_RIGHT,
    GestureType.SWIPE_UP,
    GestureType.SWIPE_DOWN,
    GestureType.GRAB,
)

# Gestures made by moving the hand towards or away from the camera (common/depth_motion.py)
DEPTH_GESTURES = (GestureType.PUSH, GestureType.PULL)

# Body poses (common/body_pose.py)
POSE_GESTURES = (
    GestureType.ARMS_UP,
    GestureType.LEFT_ARM_UP,
    GestureType.RIGHT_ARM_UP,
    GestureType.T_POSE,
    GestureType.LEAN_LEFT,
    GestureType.LEAN_RIGHT,
)

# Gestures the pipelines can produce, i.e. the ones a command can be mapped to
MAPPABLE_GESTURES = (
    GestureType.FIST,
    GestureType.OPEN_PALM,
    GestureType.THUMBS_UP,
    GestureType.THUMBS_DOWN,
    GestureType.PEACE,
    GestureType.POINTING,
    GestureType.OK_SIGN,
) + MOTION_GESTURES + DEPTH_GESTURES + POSE_GESTURES


_IDENTITY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")


def is_valid_identity_name(name: str) -> bool:
    """Identity names become filenames: no separators, no leading dot, no '..'."""
    return bool(_IDENTITY_NAME_RE.match(name)) and ".." not in name
