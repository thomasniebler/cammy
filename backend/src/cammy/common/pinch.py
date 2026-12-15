"""Pinch (thumb tip touching index tip) detection with hysteresis.

The rule-based classifier only calls a pinch OK_SIGN under strict finger
rules and flips back and forth near the threshold, which is no basis for a
mouse button. This works on the landmarks directly: the thumb-index distance
relative to the hand size (so it does not depend on how far the hand is from
the camera), with separate close and open thresholds.

CODEMAP:
- pinch_ratio(): thumb-index distance / hand size
- PinchTracker: update(key, landmarks) -> bool (pinching), per hand; forget() keeps the state of a
  hand that vanished for less than ``grace_s`` (a drag survives a dropped frame)
"""

import math
import time
from typing import Dict, List, Optional, Sequence


def pinch_ratio(landmarks: Sequence[Sequence[float]]) -> float:
    """Distance of thumb tip (4) to index tip (8), in units of wrist-to-middle-MCP."""
    scale = math.dist(landmarks[0][:2], landmarks[9][:2])
    if scale < 1e-6:
        return float("inf")
    return math.dist(landmarks[4][:2], landmarks[8][:2]) / scale


class PinchTracker:
    def __init__(self, close_ratio: float = 0.30, open_ratio: float = 0.50, grace_s: float = 0.3) -> None:
        """
        Args:
            close_ratio: Pinch starts when the ratio falls below this.
            open_ratio: Pinch ends when it rises above this (> close_ratio, so
                a ratio hovering near one threshold does not flicker).
        """
        self._close = close_ratio
        self._open = open_ratio
        self._grace = grace_s  # as long as the executor tolerates a lost hand during a press
        self._state: Dict[str, bool] = {}
        self._seen: Dict[str, float] = {}

    def update(self, key: str, landmarks: List[List[float]], now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        last = self._seen.get(key)
        if last is not None and now - last > self._grace:
            self._state.pop(key, None)  # it was gone too long: the pinch has to be closed again
        self._seen[key] = now
        if not landmarks or len(landmarks) < 21:
            self._state[key] = False
            return False
        ratio = pinch_ratio(landmarks)
        pinching = self._state.get(key, False)
        pinching = ratio < (self._open if pinching else self._close)
        self._state[key] = pinching
        return pinching

    def forget(self, keep: List[str], now: Optional[float] = None) -> None:
        """Drop the state of hands that have not been seen for longer than the grace period."""
        now = time.monotonic() if now is None else now
        for key in list(self._state):
            if key not in keep and now - self._seen.get(key, float("-inf")) > self._grace:
                del self._state[key]
                self._seen.pop(key, None)
