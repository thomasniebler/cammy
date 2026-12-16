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
    """Palm-distance tracker handing out one id per physical hand."""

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

        # Decide all hands together: keep as many known hands as possible,
        # then prefer the smallest total movement. Matching closest pairs one
        # at a time can hand a hand's id to its neighbour when both move the
        # same way. Hand counts are tiny, so trying every pairing is cheap.
        tracks = list(self._tracks.items())

        def best(i: int, used: frozenset):
            """(matches, -total distance, {detection: track id}) from hand i on."""
            if i == len(centers):
                return 0, 0.0, {}
            result = best(i + 1, used)  # leave hand i unmatched
            center = centers[i]
            if center is None:
                return result
            for track_id, track in tracks:
                if track_id in used:
                    continue
                distance = math.dist(center, track[0])
                if distance > self._max_distance:
                    continue
                count, cost, chosen = best(i + 1, used | {track_id})
                candidate = (count + 1, cost - distance, {**chosen, i: track_id})
                if candidate[:2] > result[:2]:
                    result = candidate
            return result

        for i, track_id in best(0, frozenset())[2].items():
            ids[i] = track_id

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
