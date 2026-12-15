"""Gesture recognition learned from the user's own examples.

The rule-based classifier guesses from fixed thresholds and fails when a
finger points towards the camera or the hand is tilted. This one compares the
hand's shape with examples the user recorded themselves (k nearest
neighbours), so it adapts to their hand, camera angle and light.

The shape is made independent of where the hand is, how big it looks and how
it is rotated in the image (wrist at the origin, wrist-to-middle-knuckle
scaled to 1 and pointing up).

Samples live in ``~/.config/cammy/gesture_samples.json``. With fewer than two
trained gestures the classifier is inactive and the rule-based one is used.

CODEMAP:
- hand_features(): landmarks -> normalised shape vector
- LearnedGestures: add/clear samples, predict(), capture bookkeeping
"""

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEFAULT_CONFIG_DIR
from .logging import setup_logger
from .types import GestureType

logger = setup_logger(__name__)

# A class the user can teach for "this is no gesture" (relaxed hand): predicting
# it makes the hand count as UNKNOWN instead of being forced into a gesture
NEUTRAL = "unknown"


def hand_features(landmarks: Sequence[Sequence[float]]) -> Optional[np.ndarray]:
    """Shape vector of a hand (40 numbers), or None if the landmarks are unusable."""
    if not landmarks or len(landmarks) != 21:
        return None
    pts = np.array([[lm[0], lm[1]] for lm in landmarks], dtype=np.float64)
    pts -= pts[0]  # wrist at the origin
    axis = pts[9]  # wrist -> middle finger knuckle
    scale = float(np.hypot(axis[0], axis[1]))
    if scale < 1e-6:
        return None
    pts /= scale
    # Rotate so that the axis points up (-y in image coordinates)
    angle = np.arctan2(axis[0], -axis[1])
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s], [-s, c]])  # rotation by -angle
    return (pts @ rot.T)[1:].reshape(-1)


class LearnedGestures:
    """User-taught gestures with a k-nearest-neighbour predictor."""

    def __init__(
        self,
        path: Optional[Path] = None,
        k: int = 7,
        min_samples: int = 10,
    ) -> None:
        self._path = path if path is not None else DEFAULT_CONFIG_DIR / "gesture_samples.json"
        self._k = k
        self._min_samples = min_samples
        self._lock = threading.Lock()
        self._samples: Dict[str, List[np.ndarray]] = {}
        self._matrix: Optional[np.ndarray] = None
        self._labels: List[str] = []
        self._reject = 1.0
        self._capture: Optional[Tuple[str, int]] = None  # (gesture, frames left)
        self._load()

    # ── Storage ────────────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text())
            self._samples = {
                name: [np.array(v, dtype=np.float64) for v in vectors if len(v) == 40]
                for name, vectors in data.items()
            }
        except (OSError, ValueError, TypeError):
            self._samples = {}
        self._rebuild()

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps({k: [np.round(v, 4).tolist() for v in vs] for k, vs in self._samples.items()})
            )
        except OSError as e:
            logger.warning(f"Could not save gesture samples: {e}")

    def _rebuild(self) -> None:
        trained = {k: v for k, v in self._samples.items() if len(v) >= self._min_samples}
        if len(trained) < 2:
            self._matrix, self._labels = None, []
            return
        self._labels = [name for name, vs in trained.items() for _ in vs]
        self._matrix = np.array([v for vs in trained.values() for v in vs])
        # Reject threshold: shapes much farther from every example than the
        # examples are from each other are not any taught gesture
        sample = self._matrix[:: max(1, len(self._matrix) // 200)]
        d = np.linalg.norm(sample[:, None, :] - self._matrix[None, :, :], axis=2)
        d[d < 1e-9] = np.inf  # a sample is not its own neighbour
        nearest = np.min(d, axis=1)
        nearest = nearest[np.isfinite(nearest)]
        self._reject = max(0.6, 3.0 * float(np.median(nearest))) if len(nearest) else 1.0

    # ── Samples ────────────────────────────────────────────────────────────
    @staticmethod
    def is_valid_gesture(name: str) -> bool:
        if name == NEUTRAL:
            return True
        try:
            return GestureType(name) not in (GestureType.UNKNOWN, GestureType.NONE)
        except ValueError:
            return False

    def add_sample(self, gesture: str, landmarks: Sequence[Sequence[float]]) -> bool:
        feats = hand_features(landmarks)
        if feats is None or not self.is_valid_gesture(gesture):
            return False
        with self._lock:
            self._samples.setdefault(gesture, []).append(feats)
            self._rebuild()
            self._save()
        return True

    def clear(self, gesture: str) -> None:
        with self._lock:
            self._samples.pop(gesture, None)
            self._rebuild()
            self._save()

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {k: len(v) for k, v in self._samples.items()}

    @property
    def active(self) -> bool:
        return self._matrix is not None

    # ── Capture (frames fed by the hand pipeline) ───────────────────────────
    def start_capture(self, gesture: str, frames: int = 40) -> bool:
        if not self.is_valid_gesture(gesture) or frames < 1:
            return False
        with self._lock:
            self._capture = (gesture, frames)
        return True

    def capture_status(self) -> Optional[Dict[str, object]]:
        with self._lock:
            return None if self._capture is None else {"gesture": self._capture[0], "frames_left": self._capture[1]}

    def offer_frame(self, landmarks: Sequence[Sequence[float]]) -> None:
        """Called with the first hand of every frame; stores it while capturing."""
        with self._lock:
            capture = self._capture
        if capture is None:
            return
        gesture, left = capture
        if self.add_sample(gesture, landmarks):
            with self._lock:
                left -= 1
                self._capture = (gesture, left) if left > 0 else None

    # ── Prediction ─────────────────────────────────────────────────────────
    def predict(self, landmarks: Sequence[Sequence[float]]) -> Optional[Tuple[GestureType, float]]:
        """The taught gesture the hand shape matches, or None (inactive / no match).

        Returns (UNKNOWN, confidence) when it matches the neutral class.
        """
        matrix, labels, reject = self._matrix, self._labels, self._reject  # snapshot
        if matrix is None:
            return None
        feats = hand_features(landmarks)
        if feats is None:
            return None
        dist = np.linalg.norm(matrix - feats, axis=1)
        order = np.argsort(dist)[: self._k]
        if dist[order[0]] > reject:
            return None
        votes: Dict[str, float] = {}
        for i in order:
            votes[labels[i]] = votes.get(labels[i], 0.0) + 1.0 / (dist[i] + 1e-3)
        best = max(votes, key=votes.get)
        share = votes[best] / sum(votes.values())
        confidence = 0.6 + 0.4 * share
        return (GestureType.UNKNOWN if best == NEUTRAL else GestureType(best)), float(confidence)
