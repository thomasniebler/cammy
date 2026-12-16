"""Motion gestures: what a hand does over time, not how it looks in one frame.

- **Swipe** (left / right / up / down): an open hand that rests, moves fast in
  one direction and slows down again. Directions are the user's: the camera
  picture is mirrored, so a swipe to the user's right moves left in the frame.
- **Grab**: an open hand that closes to a fist.

A swipe has to start from rest and end inside the picture. A hand that is
raised into view or dropped out of it therefore does not count, and neither
does a hand that just travels through.

CODEMAP:
- MotionDetector.update(hand_id, palm, gesture, now) -> motion gesture or None
- MotionDetector.forget(seen_ids): drop hands that left
"""

import math
from collections import deque
from typing import Deque, Dict, Iterable, Optional, Tuple

from .types import GestureType

# Speeds in frame sizes per second (1.0 = across the whole picture in a second)
REST_SPEED = 0.35  # slower than this = at rest
START_SPEED = 0.9  # faster than this, coming from rest = a stroke begins
# The speed is measured over this much history, to smooth single-frame noise
SPEED_WINDOW_S = 0.08
# A stroke longer than this is a slow movement, not a swipe
MAX_STROKE_S = 0.8
# Sideways drift allowed, as a share of the distance along the swipe
MAX_DRIFT = 0.6
# Share of the stroke's frames that must show an open hand (fast hands blur)
MIN_OPEN_SHARE = 0.6
# After a swipe the hand usually travels back: ignore strokes for this long
REFRACTORY_S = 0.6
# A fist counts as a grab when the hand was open at most this long before
GRAB_WINDOW_S = 0.6
# A hand not seen for this long is forgotten
FORGET_S = 0.5

_OPEN = GestureType.OPEN_PALM
# Labels a fast-moving open hand may briefly get; anything else ends a stroke
_BLURRED = (GestureType.UNKNOWN, GestureType.NONE)


class _Hand:
    """What is remembered about one hand."""

    def __init__(self) -> None:
        self.samples: Deque[Tuple[float, float, float]] = deque(maxlen=64)
        # None until the hand was seen at rest once (it may have entered moving)
        self.rest: Optional[Tuple[float, float, float]] = None
        self.stroke: Optional[Tuple[float, float, float]] = None  # where/when it left rest
        self.open_frames = 0
        self.stroke_frames = 0
        self.blocked_until = 0.0
        self.last_open = -math.inf
        self.was_fist = False
        self.last_seen = 0.0


class MotionDetector:
    """Detect swipes and grabs per hand."""

    def __init__(self, min_distance: float = 0.2):
        """
        Args:
            min_distance: How far a swipe has to travel, as a share of the picture
        """
        self._min_distance = min_distance
        self._hands: Dict[str, _Hand] = {}

    def reset(self) -> None:
        self._hands.clear()

    def forget(self, seen_ids: Iterable[str], now: float) -> None:
        """Drop hands that have been out of view for a while."""
        seen = set(seen_ids)
        for hand_id in list(self._hands):
            if hand_id not in seen and now - self._hands[hand_id].last_seen > FORGET_S:
                del self._hands[hand_id]

    def update(
        self,
        hand_id: str,
        palm: Optional[Tuple[float, float]],
        gesture: GestureType,
        now: float,
    ) -> Optional[GestureType]:
        """Feed one frame of one hand.

        Args:
            hand_id: Stable id of the hand (HandTracker)
            palm: Palm centre in frame coordinates (0-1), None if unknown
            gesture: The hand's gesture in this frame
            now: Monotonic time of the frame in seconds

        Returns:
            SWIPE_LEFT / SWIPE_RIGHT / SWIPE_UP / SWIPE_DOWN / GRAB when one was
            completed in this frame, else None.
        """
        hand = self._hands.setdefault(hand_id, _Hand())
        hand.last_seen = now

        grab = self._grab(hand, gesture, now)
        if grab or palm is None:
            self._cancel(hand)
            return grab
        return self._swipe(hand, palm, gesture, now)

    # ── grab ────────────────────────────────────────────────────────────────

    @staticmethod
    def _grab(hand: _Hand, gesture: GestureType, now: float) -> Optional[GestureType]:
        is_fist = gesture == GestureType.FIST
        fired = is_fist and not hand.was_fist and now - hand.last_open <= GRAB_WINDOW_S
        if fired:
            hand.last_open = -math.inf  # the next grab needs a newly opened hand
        elif gesture == _OPEN:
            hand.last_open = now
        if gesture not in _BLURRED:  # an unknown frame between fist frames is still the same fist
            hand.was_fist = is_fist
        return GestureType.GRAB if fired else None

    # ── swipe ───────────────────────────────────────────────────────────────

    @staticmethod
    def _cancel(hand: _Hand) -> None:
        hand.stroke = None
        hand.rest = None
        hand.samples.clear()

    def _swipe(
        self, hand: _Hand, palm: Tuple[float, float], gesture: GestureType, now: float
    ) -> Optional[GestureType]:
        if gesture != _OPEN and gesture not in _BLURRED:
            # Pointing, pinching, a fist...: that hand is doing something else
            self._cancel(hand)
            return None

        hand.samples.append((now, palm[0], palm[1]))
        speed = self._speed(hand, now)
        if speed is None:
            return None

        if hand.stroke is None:
            if speed < REST_SPEED:
                if gesture == _OPEN:
                    hand.rest = (now, palm[0], palm[1])
            elif speed > START_SPEED and hand.rest is not None and now >= hand.blocked_until:
                hand.stroke = hand.rest
                hand.open_frames = hand.stroke_frames = 0
            if hand.stroke is None:
                return None

        hand.stroke_frames += 1
        hand.open_frames += gesture == _OPEN
        start_t, start_x, start_y = hand.stroke
        if now - start_t > MAX_STROKE_S:
            self._cancel(hand)
            return None
        if speed >= REST_SPEED:
            return None  # still moving

        # The hand came to rest: was that a swipe?
        dx, dy = palm[0] - start_x, palm[1] - start_y
        open_share = hand.open_frames / hand.stroke_frames
        hand.stroke = None
        hand.rest = (now, palm[0], palm[1]) if gesture == _OPEN else None
        if open_share < MIN_OPEN_SHARE:
            return None
        along, drift = (abs(dx), abs(dy)) if abs(dx) >= abs(dy) else (abs(dy), abs(dx))
        if along < self._min_distance or drift > MAX_DRIFT * along:
            return None
        hand.blocked_until = now + REFRACTORY_S
        if abs(dx) >= abs(dy):
            # Mirrored picture: the user's right is the frame's left
            return GestureType.SWIPE_RIGHT if dx < 0 else GestureType.SWIPE_LEFT
        return GestureType.SWIPE_DOWN if dy > 0 else GestureType.SWIPE_UP

    @staticmethod
    def _speed(hand: _Hand, now: float) -> Optional[float]:
        """Speed over the last SPEED_WINDOW_S, None with too little history."""
        t1, x1, y1 = hand.samples[-1]
        for t0, x0, y0 in reversed(hand.samples):
            if now - t0 >= SPEED_WINDOW_S:
                return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
        return None
