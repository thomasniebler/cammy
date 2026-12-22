"""Stereo pipeline: where a hand is in space, from a second camera.

The first camera's hands come from the hand pipeline. This module looks at the
second camera, finds the same hand there, lets the two cameras calibrate
themselves on it (common/stereo.py) and then gives each hand its position in
centimetres. Before anything may act on a position, the measured hand has to be
of plausible size (common/depth_trust.py); then push and pull are detected.

Layout:
- StereoPipeline: second-camera detection, pairing, calibration, position
- create_stereo_pipeline(): Factory function
"""

from __future__ import annotations

import json
import threading
from collections import deque
from itertools import permutations
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .common.depth_motion import DepthMotionDetector
from .common.depth_trust import DepthTrust
from .common.logging import setup_logger
from .common.stereo import StereoCalibration, StereoCalibrator
from .common.types import DetectedHand, HandType

logger = setup_logger(__name__)

DEFAULT_CALIBRATION_FILE = Path.home() / ".config" / "cammy" / "stereo.json"

MAX_FRAME_GAP_S = 0.1  # the second camera's picture may be this much older or newer
MAX_CALIBRATION_GAP_S = 0.05  # ... and only this much when the pair is used to calibrate
MAX_CALIBRATION_SPEED = 0.25  # picture widths per second: a faster hand is blurred in time
MAX_PAIR_ERROR_PX = 15.0  # a pair further than this from the calibration is not one hand
PAIR_ERROR_FACTOR = 5.0  # ... or this many times the calibration's own error
# The measured hand size depending on the distance for this long = a wrong calibration
REDO_AFTER_S = 10.0
MAX_REDOS = 2  # ... which is redone this often before it is left to the user
PALM = (0, 5, 9, 13, 17)  # wrist and the base of each finger


class _SecondView:
    """The hands of one picture of the second camera."""

    def __init__(self, timestamp: float, hands: List[Dict[str, Any]]):
        self.timestamp = timestamp
        self.landmarks = [np.asarray(h["landmarks"], dtype=np.float64)[:, :2] for h in hands]
        self.hand_types = [h.get("hand_type", HandType.UNKNOWN) for h in hands]


class StereoPipeline:
    """Gives the hands of the first camera a position in space."""

    def __init__(
        self,
        detector: Any,
        baseline_cm: float = 20.0,
        fov_degrees: float = 65.0,
        calibration_file: Optional[Path] = DEFAULT_CALIBRATION_FILE,
        depth_gestures: bool = True,
        push_min_distance_cm: float = 10.0,
    ):
        """
        Args:
            detector: Hand detector for the second camera: ``detect(frame)`` gives
                dicts with ``landmarks`` and ``hand_type``; ``problem`` says why it cannot
            baseline_cm: Distance between the two cameras
            fov_degrees: Horizontal field of view to start the calibration from
            calibration_file: Where the calibration is kept between runs (None = nowhere)
            depth_gestures: Detect push and pull (common/depth_motion.py)
            push_min_distance_cm: How far a push or pull has to travel
        """
        self._detector = detector
        self._calibrator = StereoCalibrator(baseline_cm=baseline_cm, fov_guess=fov_degrees)
        self._baseline_cm = baseline_cm
        self._file = calibration_file
        self._views: Deque[_SecondView] = deque(maxlen=2)
        self._lock = threading.Lock()
        self._saved: Optional[StereoCalibration] = None
        self._last_palms: Dict[str, Tuple[float, np.ndarray]] = {}
        self._trust = DepthTrust(baseline_cm)
        self._redos = 0
        self._depth_motion: Optional[DepthMotionDetector] = (
            DepthMotionDetector(push_min_distance_cm) if depth_gestures else None
        )
        self._load()

    # ── calibration file ────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._file is None or not self._file.exists():
            return
        try:
            data = json.loads(self._file.read_text())
            if abs(float(data.get("baseline_cm", 0.0)) - self._baseline_cm) > 1e-6:
                return  # measured for another camera distance
            calibration = StereoCalibration.from_dict(data)
            self._calibrator.set_aspect(calibration.aspect)
            self._calibrator.restore(calibration)
            self._saved = calibration
            logger.info(f"Stereo calibration loaded from {self._file}")
        except Exception as e:
            logger.warning(f"Could not read {self._file}: {e}")

    def _save_if_new(self) -> None:
        calibration = self._calibrator.calibration
        if calibration is self._saved:
            return
        self._saved = calibration
        # Other centimetres than before: the new ones have to earn their trust
        self._trust.reset()
        if self._depth_motion is not None:
            self._depth_motion.reset()
        if calibration is None:
            logger.info("The cameras no longer match their calibration: calibrating again")
            # Not to be used at the next start either
            if self._file is not None:
                try:
                    self._file.unlink(missing_ok=True)
                except OSError as e:
                    logger.warning(f"Could not remove {self._file}: {e}")
            return
        logger.info(
            f"Cameras calibrated: field of view {calibration.fov_degrees:.0f}°, "
            f"fit {calibration.error_px:.1f} px"
        )
        if self._file is None:
            return
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(
                json.dumps(dict(calibration.to_dict(), baseline_cm=self._baseline_cm), indent=2)
            )
        except OSError as e:
            logger.warning(f"Could not save {self._file}: {e}")

    # ── second camera ───────────────────────────────────────────────────────

    @property
    def problem(self) -> Optional[Tuple[str, str]]:
        """Why the second camera cannot see hands, as (what is wrong, how to fix it)."""
        return getattr(self._detector, "problem", None)

    def process_second(self, frame: np.ndarray, timestamp: float) -> None:
        """Look for hands in a picture of the second camera.

        Args:
            frame: Image frame (BGR)
            timestamp: When the picture was taken (same clock as for ``locate``)
        """
        hands = self._detector.detect(frame)
        with self._lock:
            self._views.append(_SecondView(timestamp, hands))

    def _second_at(self, timestamp: float) -> Optional[Tuple[_SecondView, List[np.ndarray], float]]:
        """The second camera's hands, moved to ``timestamp``; and how far that is in time."""
        with self._lock:
            views = list(self._views)
        if not views:
            return None
        latest = views[-1]
        gap = abs(timestamp - latest.timestamp)
        if gap > MAX_FRAME_GAP_S:
            return None
        landmarks = latest.landmarks
        if len(views) == 2 and len(views[0].landmarks) == len(landmarks) and landmarks:
            before = views[0]
            span = latest.timestamp - before.timestamp
            if 0.0 < span <= MAX_FRAME_GAP_S:
                # Carry each hand on along its own movement. Hands are matched to
                # the picture before by where their palm was.
                factor = max(-1.0, min(1.5, (timestamp - latest.timestamp) / span))
                order = min(
                    permutations(range(len(landmarks))),
                    key=lambda p: sum(
                        float(np.linalg.norm(landmarks[i].mean(axis=0) - before.landmarks[j].mean(axis=0)))
                        for i, j in enumerate(p)
                    ),
                )
                landmarks = [
                    landmarks[i] + (landmarks[i] - before.landmarks[j]) * factor
                    for i, j in enumerate(order)
                ]
        return latest, landmarks, gap

    # ── pairing and position ────────────────────────────────────────────────

    def _pair(
        self, first: List[np.ndarray], first_types: List[HandType],
        second: List[np.ndarray], second_types: List[HandType],
    ) -> Tuple[List[Tuple[int, int]], bool]:
        """Which hand of the first camera is which of the second.

        Returns:
            (pairs of indices, whether the pairing is beyond doubt without the calibration)
        """
        if not first or not second:
            return [], False
        calibration = self._calibrator.calibration
        if len(first) == 1 and len(second) == 1:
            return [(0, 0)], True

        # Left and right hand tell two hands apart without the calibration, if
        # each camera sees one of each. Such pairs also show when a camera moved.
        known = (HandType.LEFT, HandType.RIGHT)
        if (
            len(first) == len(second) == 2
            and set(first_types) == set(known)
            and set(second_types) == set(known)
        ):
            return [(i, second_types.index(t)) for i, t in enumerate(first_types)], True
        if calibration is None:
            return [], False

        small, large = (first, second) if len(first) <= len(second) else (second, first)
        swap = small is not first
        options = [list(enumerate(p)) for p in permutations(range(len(large)), len(small))]
        if swap:
            options = [[(j, i) for i, j in option] for option in options]

        def cost(option: List[Tuple[int, int]]) -> float:
            return sum(float(np.median(calibration.error_of(first[i], second[j]))) for i, j in option)

        return min(options, key=cost), False

    def locate(self, hands: List[DetectedHand], timestamp: float, aspect: float) -> None:
        """Set ``position_cm`` on the hands the second camera sees too, and push / pull.

        ``motion`` becomes PUSH or PULL when a hand completed one, but only while
        the positions are trusted (``depth_problem`` says why they are not).

        Args:
            hands: The first camera's hands, changed in place
            timestamp: When the first camera's picture was taken
            aspect: Width / height of the pictures
        """
        self._calibrator.set_aspect(aspect)
        located = [h for h in hands if h.landmarks]
        first = [np.asarray(h.landmarks, dtype=np.float64)[:, :2] for h in located]

        # How fast each hand moves, to keep blurred-in-time pairs out of the calibration
        speeds = []
        palms: Dict[str, Tuple[float, np.ndarray]] = {}
        for hand, points in zip(located, first):
            palm = points[list(PALM)].mean(axis=0)
            palms[hand.id] = (timestamp, palm)
            last = self._last_palms.get(hand.id)
            if last is not None and timestamp > last[0]:
                speeds.append(float(np.linalg.norm(palm - last[1])) / (timestamp - last[0]))
            else:
                speeds.append(float("inf"))
        self._last_palms = palms

        view = self._second_at(timestamp)
        if view is None or not first:
            return
        latest, second, gap = view

        pairs, certain = self._pair(first, [h.hand_type for h in located], second, latest.hand_types)
        for i, j in pairs:
            if certain and gap <= MAX_CALIBRATION_GAP_S and speeds[i] <= MAX_CALIBRATION_SPEED:
                self._calibrator.add(first[i], second[j])
        self._save_if_new()

        calibration = self._calibrator.calibration
        if calibration is None:
            return
        limit = max(MAX_PAIR_ERROR_PX, PAIR_ERROR_FACTOR * calibration.error_px)
        for i, j in pairs:
            if float(np.median(calibration.error_of(first[i], second[j]))) > limit:
                continue  # not the same hand, or one camera sees it badly
            points = calibration.triangulate(first[i], second[j])
            position = points[list(PALM)].mean(axis=0)
            if not np.all(np.isfinite(position)) or position[2] <= 0:
                continue
            hand = located[i]
            hand.points_cm = points
            hand.position_cm = [round(float(v), 1) for v in position]
            if speeds[i] <= MAX_CALIBRATION_SPEED:
                self._trust.add(hand.id, points, timestamp)
            self._detect_motion(hand, position, timestamp)
        if self._depth_motion is not None:
            self._depth_motion.forget(timestamp)
        self._redo_if_inconsistent(timestamp)

    def _detect_motion(self, hand: DetectedHand, position: np.ndarray, timestamp: float) -> None:
        if self._depth_motion is None:
            return
        if not self._trust.trusted:
            self._depth_motion.reset()  # nothing measured before counts later
            return
        hand.motion = self._depth_motion.update(
            hand.id, position, hand.gesture, timestamp, hand.motion, self._trust.noise_cm
        )

    def _redo_if_inconsistent(self, timestamp: float) -> None:
        """A hand that changes its size with the distance: throw the calibration away."""
        if self._trust.trusted:
            self._redos = 0
        elif self._trust.inconsistent_for(timestamp) > REDO_AFTER_S and self._redos < MAX_REDOS:
            self._redos += 1
            logger.warning("The hand measures differently near and far: calibrating again")
            self._calibrator.reset()
            self._save_if_new()

    @property
    def calibration(self) -> Optional[StereoCalibration]:
        return self._calibrator.calibration

    @property
    def lock_reason(self) -> Optional[str]:
        """Why nothing may act on the positions right now, None = it may."""
        if self._calibrator.calibration is None:
            return (
                "The cameras are not calibrated yet: move one hand slowly around the picture, "
                "near and far."
            )
        if self._trust.problem is not None:
            return f"Locked: {self._trust.problem[0]}"
        if not self._trust.trusted:
            return "Checking the measurement: hold one hand still in both pictures."
        return None

    def hold_calibration(self, hold: bool) -> None:
        """Keep the calibration as it is (a moved camera still ends it) while something rests on it."""
        self._calibrator.hold = hold

    @property
    def depth_problem(self) -> Optional[Tuple[str, str]]:
        """Why nothing may act on the positions, as (what is wrong, how to fix it).

        None when they are fine and while there is nothing to judge yet.
        """
        return self._trust.problem

    def status(self) -> Dict[str, Any]:
        """State of the calibration, for the UI."""
        calibration = self._calibrator.calibration
        status: Dict[str, Any] = {
            "calibrated": calibration is not None,
            "progress": round(self._calibrator.progress, 2),
        }
        if calibration is not None:
            status["fov_degrees"] = round(calibration.fov_degrees, 1)
            status["error_px"] = round(calibration.error_px, 1)
            status["trusted"] = self._trust.trusted
            if self._trust.problem is not None:
                status["locked"] = self._trust.problem[0]
        return status

    def close(self) -> None:
        close = getattr(self._detector, "close", None)
        if close is not None:
            close()


def create_stereo_pipeline(
    detector: Any,
    baseline_cm: float = 20.0,
    fov_degrees: float = 65.0,
    calibration_file: Optional[Path] = DEFAULT_CALIBRATION_FILE,
    depth_gestures: bool = True,
    push_min_distance_cm: float = 10.0,
) -> StereoPipeline:
    """Factory function to create a stereo pipeline.

    Args:
        detector: Hand detector for the second camera
        baseline_cm: Distance between the two cameras
        fov_degrees: Horizontal field of view to start the calibration from
        calibration_file: Where the calibration is kept between runs
        depth_gestures: Detect push and pull
        push_min_distance_cm: How far a push or pull has to travel

    Returns:
        Configured StereoPipeline
    """
    return StereoPipeline(
        detector, baseline_cm, fov_degrees, calibration_file, depth_gestures, push_min_distance_cm
    )
