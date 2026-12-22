"""Can the positions in space be trusted? Checked while Cammy runs.

A calibration can fit the two pictures perfectly and still give wrong
centimetres: the baseline was typed in wrong, the cameras are of different
models, or the estimate settled on a wrong angle. The hand itself tells. Its
palm is a rigid thing of known size: it has to measure like a human palm, and
the same at every distance. As long as it does not, whatever acts on depth
stays locked and the reason is shown.

What this cannot see: errors of the baseline smaller than hands differ from
each other (about a quarter), and a wrong field of view as long as the palm
faces the camera (it stretches depth only).

CODEMAP:
- DepthTrust.add(...): one slow hand's 21 points in space
- DepthTrust.trusted / .problem / .noise_cm / .palm_cm
- DepthTrust.inconsistent_for(now): how long the size has depended on the distance
"""

import math
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np

TYPICAL_PALM_CM = 9.0  # wrist to the finger bases (index, middle, little), adult
PALM_RANGE_CM = (6.5, 12.0)  # what counts as a human palm
PALM_RANGE_TRUSTED_CM = (6.0, 13.0)  # ... once trusted, so that it does not flicker
MAX_SIZE_CHANGE = 0.2  # allowed difference of the size at one distance from the overall size
MAX_NOISE_CM = 3.0  # jumps of the distance from picture to picture
MIN_SAMPLES = 20  # hands measured before anything is said
MIN_BIN_SAMPLES = 8  # ... and at one distance before it is compared with the others
BIN_SAMPLES = 30  # remembered per distance
MAX_AGE_S = 60.0  # older measurements no longer count
MAX_NOISE_GAP_S = 0.12  # pictures further apart say nothing about noise

_WRIST = 0
_BASES = (5, 9, 17)


class DepthTrust:
    """Watches the measured size of the palm and the noise of its distance."""

    def __init__(self, baseline_cm: float):
        self._baseline_cm = baseline_cm
        self._trusted = False
        self.reset()

    def reset(self) -> None:
        """Start over, e.g. with a new calibration."""
        # Palm sizes by distance: bins that each reach a quarter further than the last
        self._sizes: Dict[int, Deque[Tuple[float, float]]] = {}
        self._depths: Dict[str, Deque[Tuple[float, float]]] = {}
        self._noise: Deque[float] = deque(maxlen=60)
        self._trusted = False
        self._problem: Optional[Tuple[str, str]] = None
        self._inconsistent_since: Optional[float] = None
        self.palm_cm: Optional[float] = None

    @property
    def trusted(self) -> bool:
        return self._trusted

    @property
    def problem(self) -> Optional[Tuple[str, str]]:
        """Why the positions are not trusted, as (what is wrong, how to fix it).

        None when they are trusted and also while there is too little to tell.
        """
        return self._problem

    @property
    def noise_cm(self) -> float:
        """Standard deviation of the distance from picture to picture."""
        if len(self._noise) < MIN_SAMPLES // 2:
            return 0.0
        # The second difference of independent noise is sqrt(6) times as large; median -> sigma
        return 1.4826 * float(np.median(self._noise)) / math.sqrt(6.0)

    def inconsistent_for(self, now: float) -> float:
        """Seconds for which the palm has measured differently at different distances."""
        return 0.0 if self._inconsistent_since is None else now - self._inconsistent_since

    def add(self, hand_id: str, points_cm: np.ndarray, now: float) -> None:
        """A slowly moving hand, as measured.

        Args:
            hand_id: Stable id of the hand
            points_cm: Its 21 landmarks in space
            now: Time of the picture in seconds
        """
        points = np.asarray(points_cm, dtype=np.float64)
        if points.shape != (21, 3) or not np.all(np.isfinite(points)):
            return
        distance = float(np.median(points[:, 2]))
        if distance <= 1.0:
            return
        size = float(np.mean(np.linalg.norm(points[list(_BASES)] - points[_WRIST], axis=1)))
        key = int(math.floor(math.log(distance) / math.log(1.25)))
        self._sizes.setdefault(key, deque(maxlen=BIN_SAMPLES)).append((now, size))

        depths = self._depths.setdefault(hand_id, deque(maxlen=3))
        palm = float(points[[_WRIST, 5, 9, 13, 17], 2].mean())
        if depths and not 0.0 < now - depths[-1][0] <= MAX_NOISE_GAP_S:
            depths.clear()
        depths.append((now, palm))
        if len(depths) == 3:
            (_, a), (_, b), (_, c) = depths
            self._noise.append(abs(a - 2.0 * b + c))
        for other in [k for k, d in self._depths.items() if now - d[-1][0] > 1.0]:
            del self._depths[other]
        self._judge(now)

    def _judge(self, now: float) -> None:
        for key in list(self._sizes):
            sizes = self._sizes[key]
            while sizes and now - sizes[0][0] > MAX_AGE_S:
                sizes.popleft()
            if not sizes:
                del self._sizes[key]
        medians = {k: float(np.median([s for _, s in b])) for k, b in self._sizes.items()
                   if len(b) >= MIN_BIN_SAMPLES}
        if sum(len(b) for b in self._sizes.values()) < MIN_SAMPLES or not medians:
            self._trusted, self._problem = False, None
            return
        self.palm_cm = palm = float(np.median(list(medians.values())))

        consistent = all(abs(m - palm) <= MAX_SIZE_CHANGE * palm for m in medians.values())
        if consistent:
            self._inconsistent_since = None
        elif self._inconsistent_since is None:
            self._inconsistent_since = now

        low, high = PALM_RANGE_TRUSTED_CM if self._trusted else PALM_RANGE_CM
        if not consistent:
            self._problem = (
                f"your palm measures between {min(medians.values()):.0f} and "
                f"{max(medians.values()):.0f} cm depending on its distance.",
                "Use two cameras of the same model, fixed to each other, and move one hand slowly "
                "around the picture so they can calibrate again.",
            )
        elif not low <= palm <= high:
            guess = self._baseline_cm * TYPICAL_PALM_CM / palm if palm > 0 else 0.0
            self._problem = (
                f"your palm measures {palm:.0f} cm, which no hand does.",
                f"Measure the distance between the two lenses and set camera.baseline_cm "
                f"(now {self._baseline_cm:g}; your hand suggests about {guess:.0f}), then restart "
                f"the backend.",
            )
        elif self.noise_cm > MAX_NOISE_CM:
            self._problem = (
                f"the measured distance jumps by {self.noise_cm:.0f} cm from picture to picture.",
                "Give the hands more light, come closer to the cameras, or put them further apart.",
            )
        else:
            self._problem = None
        self._trusted = self._problem is None
