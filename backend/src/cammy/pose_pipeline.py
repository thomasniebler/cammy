"""Body pose pipeline using MediaPipe.

This module handles:
- Body landmark detection (one person, 33 landmarks)
- Pose classification (arms up, T-pose, leaning) with a hold time

CODEMAP:
- PoseDetector: MediaPipe PoseLandmarker in video mode
- PosePipeline: detection + classification + hold; process(frame, now) -> DetectedPose or None
- create_pose_pipeline(): factory
"""

import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .common.body_pose import PoseHold, classify_pose
from .common.logging import setup_logger
from .common.metrics import LatencyTracker, SystemMetrics
from .common.types import DetectedPose

logger = setup_logger(__name__)

_POSE_MODEL_PATH = "~/.config/cammy/models/pose_landmarker_lite.task"
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def _check_mediapipe() -> bool:
    try:
        import mediapipe  # noqa: F401

        return True
    except ImportError:
        return False


MEDIAPIPE_AVAILABLE = _check_mediapipe()


class PoseDetector:
    """Detect the body landmarks of one person."""

    def __init__(self, min_confidence: float = 0.5):
        """
        Args:
            min_confidence: MediaPipe detection, presence and tracking confidence
        """
        self._min_confidence = min_confidence
        self._detector = None
        self._mp = None
        self._last_timestamp_ms = 0
        # Why no body can be detected, as (what is wrong, how to fix it); None = it works
        self.problem: Optional[Tuple[str, str]] = None
        self._initialize()

    def _initialize(self) -> None:
        if not MEDIAPIPE_AVAILABLE:
            self.problem = (
                "the 'mediapipe' package is not installed.",
                "Run `task install-backend` and restart the backend.",
            )
            logger.warning("MediaPipe not available for body pose detection")
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            model_path = os.path.expanduser(_POSE_MODEL_PATH)
            if not os.path.exists(model_path):
                self.problem = (
                    f"the model file {model_path} is missing.",
                    "Run `task download-models` (or: curl -L --create-dirs "
                    f"{_POSE_MODEL_URL} -o {model_path}) and restart the backend.",
                )
                logger.warning(f"Pose model not found at {model_path}")
                return

            options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self._min_confidence,
                min_pose_presence_confidence=self._min_confidence,
                min_tracking_confidence=self._min_confidence,
            )
            self._detector = vision.PoseLandmarker.create_from_options(options)
            self._mp = mp
            logger.info("Pose detector initialized (video tracking)")
        except Exception as e:
            self.problem = (f"MediaPipe could not start ({e}).", "See the backend log.")
            logger.warning(f"MediaPipe pose init failed: {e}")

    def detect(self, frame: np.ndarray) -> Optional[List[List[float]]]:
        """Landmarks of the person in the frame as [x, y, visibility], None if nobody is seen."""
        if self._detector is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # Video mode needs strictly increasing timestamps
        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._detector.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        return [[lm.x, lm.y, getattr(lm, "visibility", 1.0)] for lm in result.pose_landmarks[0]]

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None


class PosePipeline:
    """Body landmarks, the pose they show, and whether it was held long enough."""

    def __init__(
        self,
        metrics: Optional[SystemMetrics] = None,
        min_confidence: float = 0.5,
        hold_s: float = 0.5,
    ):
        """
        Args:
            metrics: Shared system metrics
            min_confidence: MediaPipe confidence
            hold_s: How long a pose has to be held before it counts
        """
        self._metrics = metrics or SystemMetrics()
        self._detector = PoseDetector(min_confidence=min_confidence)
        self._hold = PoseHold(hold_s=hold_s)
        logger.info("PosePipeline initialized")

    @property
    def problem(self) -> Optional[Tuple[str, str]]:
        """Why no body can be detected, as (what is wrong, how to fix it); None = it works."""
        return self._detector.problem

    def process(self, frame: np.ndarray, now: Optional[float] = None) -> Optional[DetectedPose]:
        """Process a frame.

        Args:
            frame: Image frame (BGR)
            now: Monotonic time of the frame (default: the current time)

        Returns:
            The person seen (landmarks, held pose, pose that started in this
            frame), or None when nobody is seen.
        """
        if now is None:
            now = time.monotonic()
        with LatencyTracker(self._metrics, "pose_detection"):
            landmarks = self._detector.detect(frame)
        if landmarks is None:
            self._hold.update(None, now)
            return None
        started = self._hold.update(classify_pose(landmarks), now)
        return DetectedPose(pose=self._hold.current, started=started, landmarks=landmarks)

    def close(self) -> None:
        self._detector.close()
        logger.info("Pose pipeline closed")


def create_pose_pipeline(
    metrics: Optional[SystemMetrics] = None,
    min_confidence: float = 0.5,
    hold_s: float = 0.5,
) -> PosePipeline:
    """Factory to create the pose pipeline."""
    return PosePipeline(metrics=metrics, min_confidence=min_confidence, hold_s=hold_s)
