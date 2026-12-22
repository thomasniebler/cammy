"""Depth gestures: an open hand pushed towards the camera or pulled away from it.

Works on positions in space (cm, from two cameras; see stereo_pipeline.py),
not on the picture. A push or pull starts from rest, runs mostly along the
camera's line of sight and comes to rest (or turns round) again, like a swipe
does in the picture (common/motion.py).

CODEMAP:
- DepthMotionDetector.update(...) -> the hand's motion gesture for this frame
- DepthMotionDetector.forget(now): drop hands that left
"""

import math
from collections import deque
from typing import Deque, Dict, Optional, Sequence, Tuple

import numpy as np

from .types import GestureType

# Speeds in cm per second along the line of sight
REST_SPEED = 20.0  # slower than this = at rest
START_SPEED = 35.0  # faster than this, coming from rest = a stroke begins
# Position and speed are read off a straight line through this much history
FIT_WINDOW_S = 0.15
# ... or through the last MIN_FIT_SAMPLES when pictures come slowly, up to this much history
MAX_FIT_SPAN_S = 0.32
MIN_FIT_SAMPLES = 4
MIN_FIT_SPAN_S = 0.08
# A stroke longer than this is a slow movement
MAX_STROKE_S = 0.9
# Sideways movement allowed, as a share of the distance along the line of sight
MAX_DRIFT = 0.7
# A stroke has to stand out from the measured depth noise by this factor
NOISE_FACTOR = 5.0
# Share of the stroke's frames that must show an open hand (fast hands blur)
MIN_OPEN_SHARE = 0.6
# After a push or pull the hand usually travels back: ignore strokes for this long
REFRACTORY_S = 0.6
# A hand not seen for this long is forgotten
FORGET_S = 0.5

_OPEN = GestureType.OPEN_PALM
_BLURRED = (GestureType.UNKNOWN, GestureType.NONE)
_SWIPES = (
    GestureType.SWIPE_LEFT, GestureType.SWIPE_RIGHT, GestureType.SWIPE_UP, GestureType.SWIPE_DOWN,
)


class _Hand:
    """What is remembered about one hand."""

    def __init__(self) -> None:
        self.samples: Deque[Tuple[float, np.ndarray]] = deque(maxlen=64)
        self.rest: Optional[Tuple[float, np.ndarray]] = None  # when and where it last was at rest
        self.stroke: Optional[Tuple[float, np.ndarray]] = None  # when and where the stroke began
        self.direction = 0.0  # sign of the stroke: -1 towards the camera, +1 away from it
        self.open_frames = 0
        self.stroke_frames = 0
        self.blocked_until = -math.inf
        self.last_seen = 0.0

    def cancel(self) -> None:
        self.samples.clear()
        self.rest = None
        self.stroke = None


class DepthMotionDetector:
    """Detect push and pull per hand."""

    def __init__(self, min_distance_cm: float = 10.0):
        """
        Args:
            min_distance_cm: How far a hand has to travel towards or away from the camera
        """
        self._min_distance = min_distance_cm
        self._hands: Dict[str, _Hand] = {}

    def reset(self) -> None:
        self._hands.clear()

    def forget(self, now: float) -> None:
        """Drop hands that have had no position for a while."""
        for hand_id in [k for k, h in self._hands.items() if now - h.last_seen > FORGET_S]:
            del self._hands[hand_id]

    def update(
        self,
        hand_id: str,
        position_cm: Sequence[float],
        gesture: GestureType,
        now: float,
        motion: Optional[GestureType] = None,
        noise_cm: float = 0.0,
    ) -> Optional[GestureType]:
        """Feed one frame of one hand.

        Args:
            hand_id: Stable id of the hand
            position_cm: Where the palm is (x right, y down, z away from the camera)
            gesture: The hand's gesture in this frame
            now: Time of the frame in seconds
            motion: Motion gesture found in the picture in this frame (swipe, grab)
            noise_cm: Measured noise of the depth; small movements do not count above it

        Returns:
            The motion gesture this frame stands for: PUSH or PULL when one was
            completed, else ``motion``. A swipe that is really the sideways part
            of a push or pull is dropped (None).
        """
        hand = self._hands.setdefault(hand_id, _Hand())
        hand.last_seen = now

        if motion in _SWIPES:
            if now < hand.blocked_until or self._mostly_depth(hand, position_cm):
                motion = None
            else:  # the hand swiped: what depth it covered on the way is no push
                hand.cancel()
                hand.blocked_until = now + REFRACTORY_S
                return motion
        if gesture != _OPEN and gesture not in _BLURRED:
            hand.cancel()
            return motion
        return self._stroke(hand, position_cm, gesture, now, noise_cm) or motion

    @staticmethod
    def _mostly_depth(hand: _Hand, position_cm: Sequence[float]) -> bool:
        if hand.stroke is None:
            return False
        dx, dy, dz = np.asarray(position_cm, dtype=np.float64) - hand.stroke[1]
        return abs(dz) > math.hypot(dx, dy)

    @staticmethod
    def _fit(hand: _Hand, now: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(position now, velocity) from a line through the recent samples."""
        samples = list(hand.samples)
        recent = [(t, p) for t, p in samples if now - t <= FIT_WINDOW_S]
        if len(recent) < MIN_FIT_SAMPLES:
            recent = [(t, p) for t, p in samples[-MIN_FIT_SAMPLES:] if now - t <= MAX_FIT_SPAN_S]
        if len(recent) < MIN_FIT_SAMPLES or recent[-1][0] - recent[0][0] < MIN_FIT_SPAN_S:
            return None
        times = np.array([t for t, _ in recent]) - now
        points = np.array([p for _, p in recent])
        centred = times - times.mean()
        velocity = centred @ (points - points.mean(axis=0)) / float(centred @ centred)
        return points.mean(axis=0) - velocity * times.mean(), velocity

    def _stroke(
        self, hand: _Hand, position_cm: Sequence[float], gesture: GestureType,
        now: float, noise_cm: float,
    ) -> Optional[GestureType]:
        if hand.samples and now <= hand.samples[-1][0]:
            return None
        hand.samples.append((now, np.asarray(position_cm, dtype=np.float64)))
        fit = self._fit(hand, now)
        if fit is None:
            return None
        position, velocity = fit
        speed = float(velocity[2])

        if hand.stroke is None:
            if abs(speed) < REST_SPEED:
                if gesture == _OPEN:
                    hand.rest = (now, position)
            elif abs(speed) > START_SPEED:
                if now < hand.blocked_until:
                    hand.rest = None  # the way back: wait until the hand rests again
                elif hand.rest is not None:
                    hand.stroke = hand.rest
                    hand.direction = math.copysign(1.0, speed)
                    hand.open_frames = hand.stroke_frames = 0
            if hand.stroke is None:
                return None

        hand.stroke_frames += 1
        hand.open_frames += gesture == _OPEN
        start_t, start = hand.stroke
        if now - start_t > MAX_STROKE_S:
            hand.cancel()
            return None
        if speed * hand.direction >= REST_SPEED:
            return None  # still on its way

        # The hand came to rest or turned round: was that a push or a pull?
        dx, dy, dz = position - start
        open_share = hand.open_frames / hand.stroke_frames
        hand.stroke = None
        hand.rest = (now, position) if gesture == _OPEN and abs(speed) < REST_SPEED else None
        if open_share < MIN_OPEN_SHARE or dz * hand.direction <= 0:
            return None
        if abs(dz) < max(self._min_distance, NOISE_FACTOR * noise_cm):
            return None
        if math.hypot(dx, dy) > MAX_DRIFT * abs(dz):
            return None
        hand.blocked_until = now + REFRACTORY_S
        return GestureType.PUSH if dz < 0 else GestureType.PULL
