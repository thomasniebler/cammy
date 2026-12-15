"""Pinch (thumb tip touching index tip) detection with hysteresis.

The rule-based classifier only calls a pinch OK_SIGN under strict finger
rules and flips back and forth near the threshold, which is no basis for a
mouse button. This works on the landmarks directly: the thumb-index distance
relative to the hand size (so it does not depend on how far the hand is from
the camera), with separate close and open thresholds.

CODEMAP:
- pinch_ratio(): thumb-index distance / hand size
- PinchTracker: update(key, landmarks) -> bool (pinching), per hand
"""

import math
from typing import Dict, List, Sequence


def pinch_ratio(landmarks: Sequence[Sequence[float]]) -> float:
    """Distance of thumb tip (4) to index tip (8), in units of wrist-to-middle-MCP."""
    scale = math.dist(landmarks[0][:2], landmarks[9][:2])
    if scale < 1e-6:
        return float("inf")
    return math.dist(landmarks[4][:2], landmarks[8][:2]) / scale


class PinchTracker:
    def __init__(self, close_ratio: float = 0.30, open_ratio: float = 0.50) -> None:
        """
        Args:
            close_ratio: Pinch starts when the ratio falls below this.
            open_ratio: Pinch ends when it rises above this (> close_ratio, so
                a ratio hovering near one threshold does not flicker).
        """
        self._close = close_ratio
        self._open = open_ratio
        self._state: Dict[str, bool] = {}

    def update(self, key: str, landmarks: List[List[float]]) -> bool:
        if not landmarks or len(landmarks) < 21:
            self._state[key] = False
            return False
        ratio = pinch_ratio(landmarks)
        pinching = self._state.get(key, False)
        pinching = ratio < (self._open if pinching else self._close)
        self._state[key] = pinching
        return pinching

    def forget(self, keep: List[str]) -> None:
        """Drop state of hands no longer seen."""
        for key in list(self._state):
            if key not in keep:
                del self._state[key]
