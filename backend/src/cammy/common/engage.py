"""Engage / disengage gate for pointer control.

Pointer control should not grab the cursor every time a hand points somewhere.
The gate is *engaged* by holding one gesture (default: open palm) for a moment
and *disengaged* by holding another (default: fist) or by no hand being seen
for a while. Time is passed in, so the logic is deterministic to test.

CODEMAP:
- EngageGate: update(gestures, now) -> bool (state changed); engaged, progress
"""

import threading
from typing import Iterable, Optional

from .types import GestureType


class EngageGate:
    def __init__(
        self,
        engage_gesture: GestureType = GestureType.OPEN_PALM,
        disengage_gesture: GestureType = GestureType.FIST,
        engage_hold_s: float = 0.5,
        disengage_hold_s: float = 0.3,
        lost_timeout_s: float = 3.0,
        gap_tolerance_s: float = 0.2,
    ) -> None:
        """
        Args:
            engage_gesture: Gesture that, held, engages pointer control.
            disengage_gesture: Gesture that, held, releases it.
            engage_hold_s: How long the engage gesture must be held.
            disengage_hold_s: How long the disengage gesture must be held.
            lost_timeout_s: No hand seen for this long releases control (0 = never).
            gap_tolerance_s: A hold survives the gesture missing for this long
                (one flickering frame must not restart it).
        """
        self.engage_gesture = engage_gesture
        self.disengage_gesture = disengage_gesture
        self._engage_hold_s = engage_hold_s
        self._disengage_hold_s = disengage_hold_s
        self._lost_timeout_s = lost_timeout_s
        self._gap_s = gap_tolerance_s
        # update() runs on the hand thread, reset() on whichever thread disables the actions
        self._lock = threading.RLock()
        self.engaged = False
        self.progress = 0.0  # 0-1 while a hold is running
        self._hold_start: Optional[float] = None
        self._hold_last_seen = 0.0
        self._interrupted = False  # a frame without the target gesture happened during the hold
        self._last_hand_seen: Optional[float] = None

    @property
    def reserved_gestures(self) -> tuple:
        """Gestures consumed by the gate (they must not trigger mapped actions)."""
        return (self.engage_gesture, self.disengage_gesture)

    def update(self, gestures: Iterable[GestureType], now: float) -> bool:
        with self._lock:
            return self._update(gestures, now)

    def _update(self, gestures: Iterable[GestureType], now: float) -> bool:
        """Feed the gestures of the hands seen this frame (empty = no hand).

        Returns:
            True if the engaged state changed.
        """
        seen = set(gestures)
        if seen:
            self._last_hand_seen = now

        target = self.disengage_gesture if self.engaged else self.engage_gesture
        hold_s = self._disengage_hold_s if self.engaged else self._engage_hold_s

        if target in seen:
            # Only an observed interruption (a frame without the gesture) can break a hold.
            # The spacing of consecutive target frames is just the processing rate: at 4 fps
            # an uninterrupted palm must still count as held.
            if self._hold_start is not None and self._interrupted and now - self._hold_last_seen > self._gap_s:
                self._hold_start = None  # the gesture was gone too long: a new hold begins
            self._interrupted = False
            if self._hold_start is None:
                self._hold_start = now
            self._hold_last_seen = now
            self.progress = min(1.0, (now - self._hold_start) / hold_s) if hold_s > 0 else 1.0
            if self.progress >= 1.0:
                return self._flip()
        elif self._hold_start is not None:
            self._interrupted = True
            if now - self._hold_last_seen > self._gap_s:
                self._hold_start, self.progress = None, 0.0

        if (
            self.engaged
            and self._lost_timeout_s > 0
            and self._last_hand_seen is not None
            and now - self._last_hand_seen > self._lost_timeout_s
        ):
            return self._flip()
        return False

    def _flip(self) -> bool:
        self.engaged = not self.engaged
        self._hold_start, self.progress = None, 0.0
        self._last_hand_seen = None if not self.engaged else self._last_hand_seen
        return True

    def reset(self) -> None:
        with self._lock:
            self.engaged = False
            self.progress = 0.0
            self._hold_start = None
            self._interrupted = False
            self._last_hand_seen = None
