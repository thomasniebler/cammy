"""Body poses from MediaPipe pose landmarks.

A pose is a way of holding the body: both arms up, one arm up, arms stretched
out sideways (T-pose), leaning to one side. It is read from the 33 pose
landmarks of one frame and has to be held for a moment before it counts.

Left and right are the person's own (MediaPipe names landmarks anatomically),
so no mirroring is involved.

CODEMAP:
- classify_pose(landmarks) -> pose gesture or None (pure, one frame)
- PoseHold: a pose counts once it was held; update() returns it on the frame it starts
- SKELETON: landmark pairs to draw
"""

import math
from typing import Optional, Sequence

from .types import GestureType

# MediaPipe pose landmark indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

# Lines of a simple skeleton drawing (upper body, hips, legs)
SKELETON = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
)

# A landmark the model is less sure about than this is treated as not seen
MIN_VISIBILITY = 0.5
# All distances are in shoulder widths, so they do not depend on the distance to the camera
MIN_SHOULDER_WIDTH = 0.05  # of the picture: smaller = too far away or seen from the side
ARM_UP_ABOVE_NOSE = 0.5  # wrist this far above the nose = above the head
T_POSE_MAX_HEIGHT_OFFSET = 0.4  # wrist and elbow this close to shoulder height
T_POSE_MIN_REACH = 1.0  # wrist this far out from its shoulder
LEAN_MIN_DEGREES = 15.0  # tilt of the shoulder line


def _seen(landmarks: Sequence[Sequence[float]], *indices: int) -> bool:
    return all(len(landmarks[i]) < 3 or landmarks[i][2] >= MIN_VISIBILITY for i in indices)


def classify_pose(landmarks: Optional[Sequence[Sequence[float]]]) -> Optional[GestureType]:
    """Pose shown by one set of landmarks.

    Args:
        landmarks: 33 MediaPipe pose landmarks as [x, y, visibility] in picture
            coordinates (0-1, y grows downwards)

    Returns:
        ARMS_UP, T_POSE, LEFT_ARM_UP, RIGHT_ARM_UP, LEAN_LEFT, LEAN_RIGHT, or
        None for no pose / shoulders not visible.
    """
    if not landmarks or len(landmarks) <= R_HIP or not _seen(landmarks, L_SHOULDER, R_SHOULDER):
        return None
    ls, rs = landmarks[L_SHOULDER], landmarks[R_SHOULDER]
    width = abs(ls[0] - rs[0])
    if width < MIN_SHOULDER_WIDTH:
        return None

    def arm_up(wrist: int) -> bool:
        return (
            _seen(landmarks, wrist, NOSE)
            and landmarks[wrist][1] < landmarks[NOSE][1] - ARM_UP_ABOVE_NOSE * width
        )

    def arm_out(shoulder: int, elbow: int, wrist: int) -> bool:
        if not _seen(landmarks, elbow, wrist):
            return False
        s, e, w = landmarks[shoulder], landmarks[elbow], landmarks[wrist]
        level = max(abs(w[1] - s[1]), abs(e[1] - s[1])) <= T_POSE_MAX_HEIGHT_OFFSET * width
        return level and abs(w[0] - s[0]) >= T_POSE_MIN_REACH * width

    left_up, right_up = arm_up(L_WRIST), arm_up(R_WRIST)
    if left_up and right_up:
        return GestureType.ARMS_UP
    if arm_out(L_SHOULDER, L_ELBOW, L_WRIST) and arm_out(R_SHOULDER, R_ELBOW, R_WRIST):
        return GestureType.T_POSE
    if left_up:
        return GestureType.LEFT_ARM_UP
    if right_up:
        return GestureType.RIGHT_ARM_UP

    # Leaning lowers the shoulder on that side
    tilt = math.degrees(math.atan2(ls[1] - rs[1], width))
    if tilt >= LEAN_MIN_DEGREES:
        return GestureType.LEAN_LEFT
    if tilt <= -LEAN_MIN_DEGREES:
        return GestureType.LEAN_RIGHT
    return None


class PoseHold:
    """A pose counts once it was held for a moment; it is reported once, when it starts."""

    def __init__(self, hold_s: float = 0.5, gap_s: float = 0.25):
        """
        Args:
            hold_s: How long a pose has to be shown before it counts
            gap_s: Frames without the pose for up to this long do not end it
        """
        self._hold_s = hold_s
        self._gap_s = gap_s
        self._candidate: Optional[GestureType] = None
        self._since = 0.0
        self._last_seen = 0.0
        self.current: Optional[GestureType] = None  # the pose being held right now

    def reset(self) -> None:
        self._candidate = self.current = None

    def update(self, pose: Optional[GestureType], now: float) -> Optional[GestureType]:
        """Feed the pose of one frame (None = no pose).

        Returns:
            The pose on the frame it has been held long enough, else None.
        """
        if pose is not None and pose == self._candidate and now - self._last_seen <= self._gap_s:
            self._last_seen = now
            if self.current != pose and now - self._since >= self._hold_s:
                self.current = pose
                return pose
            return None

        if self._candidate is not None and now - self._last_seen <= self._gap_s and pose is None:
            return None  # a short dropout: keep waiting for the pose to come back

        # Another pose, or the pose is gone: start over
        self._candidate, self._since, self._last_seen = pose, now, now
        self.current = None
        return None

