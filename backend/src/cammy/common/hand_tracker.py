"""Stable identities for hands across frames.

MediaPipe returns the hands of each frame as an unordered list. Its
left/right label can flip from one frame to the next, so it is no identity.
This matches each detection to the nearest hand of the previous frames and
hands out an id that stays the same for as long as the hand stays in view.

CODEMAP:
- palm_center(): centre of the palm (wrist + finger bases), robust to finger motion
- HandTracker: assign(list of landmark lists) -> list of track ids
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

# Wrist and the four finger bases: they barely move when fingers bend
_PALM = (0, 5, 9, 13, 17)


def palm_center(landmarks: Sequence[Sequence[float]]) -> Optional[Tuple[float, float]]:
    """Centre of the palm in normalised frame coordinates (None without landmarks)."""
    if not landmarks or len(landmarks) < 21:
        return None
    return (
        sum(landmarks[i][0] for i in _PALM) / len(_PALM),
        sum(landmarks[i][1] for i in _PALM) / len(_PALM),
    )


class HandTracker:
    """Nearest-neighbour tracker handing out one id per physical hand."""

    def __init__(self, max_distance: float = 0.25, hold_frames: int = 5):
        """
        Args:
            max_distance: Furthest a palm may move between two sightings (in
                frame widths/heights) and still count as the same hand.
            hold_frames: Frames a hand may be missing before its id is retired,
                so a dropped detection does not create a "new" hand.
        """
        self._max_distance = max_distance
        self._hold_frames = hold_frames
        self._next = 1
        # id -> [last palm centre, frames unseen]
        self._tracks: Dict[str, list] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def _new_id(self) -> str:
        track_id = f"hand-{self._next}"
        self._next += 1
        return track_id

    def assign(self, hands: Sequence[Sequence[Sequence[float]]]) -> List[str]:
        """Return one id per hand of this frame, in the order given."""
        centers = [palm_center(lm) for lm in hands]
        ids: List[Optional[str]] = [None] * len(hands)

        # Closest pairs first; each track and each detection is used once
        pairs = sorted(
            (math.dist(center, track[0]), track_id, i)
            for i, center in enumerate(centers)
            if center is not None
            for track_id, track in self._tracks.items()
        )
        taken = set()
        for distance, track_id, i in pairs:
            if distance > self._max_distance:
                break
            if ids[i] is None and track_id not in taken:
                ids[i] = track_id
                taken.add(track_id)

        for i, center in enumerate(centers):
            if ids[i] is None:
                ids[i] = self._new_id()
            if center is not None:
                self._tracks[ids[i]] = [center, 0]

        seen = set(ids)
        for track_id in list(self._tracks):
            if track_id not in seen:
                self._tracks[track_id][1] += 1
                if self._tracks[track_id][1] > self._hold_frames:
                    del self._tracks[track_id]
        return ids  # type: ignore[return-value]
