"""Hand gesture detection pipeline.

This module handles:
- Hand landmark detection using MediaPipe Hands
- Gesture classification (built-in or custom)
- Multi-hand detection

CODEMAP:
- HandDetector: Detect hands and landmarks
- GestureClassifier: Classify gestures from landmarks
- HandPipeline: Combined detection + classification
"""

import time
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from .common.logging import setup_logger
from .common.pinch import PinchTracker
from .common.learned_gestures import LearnedGestures
from .common.queue import ThreadSafeQueue
from .common.metrics import SystemMetrics, LatencyTracker
from .common.hand_tracker import HandTracker, palm_center
from .common.motion import MotionDetector
from .common.types import (
    DetectedHand,
    GestureType,
    HandType,
)


logger = setup_logger(__name__)


# Check MediaPipe availability
def _check_mediapipe():
    """Check if MediaPipe is available."""
    try:
        import mediapipe as mp

        return True
    except Exception:
        return False


MEDIAPIPE_AVAILABLE = _check_mediapipe()


_HAND_MODEL_PATH = "~/.config/cammy/models/hand_landmarker.task"
_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


# Gestures reserved for mouse control and their minimum classifier confidence
# Raw labels a pinch may take over (the others have their own meaning)
PINCH_OVERRIDABLE = (GestureType.POINTING, GestureType.OK_SIGN, GestureType.UNKNOWN)
MOUSE_GESTURES = (GestureType.POINTING, GestureType.OK_SIGN)
MOUSE_GESTURE_MIN_CONFIDENCE = 0.65


class HandDetector:
    """Hand landmark detector using MediaPipe HandLandmarker (Tasks API)."""

    def __init__(
        self,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self._max_hands = max_hands
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._detector = None
        self._mp = None
        self._last_timestamp_ms = 0
        # Why no hands can be detected, as (what is wrong, how to fix it); None = it works
        self.problem: Optional[Tuple[str, str]] = None
        self._initialize()

    def _initialize(self) -> None:
        if not MEDIAPIPE_AVAILABLE:
            logger.warning("MediaPipe not available for hand detection")
            self.problem = (
                "the 'mediapipe' package is not installed.",
                "Run `task install-backend` and restart the backend.",
            )
            return

        try:
            import os
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            model_path = os.path.expanduser(_HAND_MODEL_PATH)
            if not os.path.exists(model_path):
                logger.warning(
                    f"Hand landmarker model not found at {model_path}. "
                    f"Download with: curl -L {_HAND_MODEL_URL} -o {model_path}"
                )
                self.problem = (
                    f"the model file {model_path} is missing.",
                    "Run `task download-models` (or: curl -L --create-dirs "
                    f"{_HAND_MODEL_URL} -o {model_path}) and restart the backend.",
                )
                return

            base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                # VIDEO mode tracks hands from frame to frame: the (slow) palm
                # detector only runs when tracking is lost, not on every frame.
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self._max_hands,
                min_hand_detection_confidence=self._min_detection_confidence,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self._mp = mp
            logger.info(
                f"Hand detector initialized (max_hands={self._max_hands}, video tracking)"
            )
        except Exception as e:
            logger.warning(f"MediaPipe hand init failed: {e}")
            self.problem = (f"MediaPipe could not start ({e}).", "See the backend log.")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect hands in a frame.

        Args:
            frame: Image frame (BGR)

        Returns:
            List of detection dicts with landmarks and hand type
        """
        if self._detector is None:
            return []

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb_frame
        )
        # VIDEO mode needs strictly increasing timestamps
        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._detector.detect_for_video(mp_image, timestamp_ms)

        hands = []
        for idx, landmarks in enumerate(result.hand_landmarks):
            hand_type = HandType.UNKNOWN
            confidence = 1.0
            if idx < len(result.handedness) and result.handedness[idx]:
                h = result.handedness[idx][0]
                hand_type = HandType.LEFT if h.category_name == "Left" else HandType.RIGHT
                confidence = h.score

            landmark_list = [[lm.x, lm.y, lm.z] for lm in landmarks]
            hands.append(
                {
                    "landmarks": landmark_list,
                    "hand_type": hand_type,
                    "confidence": confidence,
                }
            )

        return hands

    def draw_landmarks(
        self, frame: np.ndarray, landmarks: List[List[float]]
    ) -> np.ndarray:
        return frame

    def close(self) -> None:
        """Close the detector."""
        if self._detector:
            self._detector.close()
            self._detector = None


class GestureClassifier:
    """Gesture classifier using MediaPipe or rule-based."""

    def __init__(self, use_builtin: bool = True, learned: Optional[LearnedGestures] = None):
        """Initialize gesture classifier.

        Args:
            use_builtin: Use MediaPipe built-in gesture recognizer
        """
        self._use_builtin = use_builtin
        self._learned = learned
        self._recognizer = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the classifier."""
        if not MEDIAPIPE_AVAILABLE or not self._use_builtin:
            logger.info("Using rule-based gesture classification")
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            # Initialize gesture recognizer
            # Note: Requires downloading the gesture model
            logger.info("MediaPipe gesture classifier ready (using rule-based)")
        except Exception as e:
            logger.warning(f"MediaPipe gesture init failed: {e}")

    def classify(
        self,
        landmarks: List[List[float]],
        hand_type: HandType,
    ) -> Tuple[GestureType, float]:
        """Classify gesture from landmarks.

        Args:
            landmarks: 21 hand landmarks [[x,y,z], ...]
            hand_type: Left or right hand

        Returns:
            Tuple of (gesture_type, confidence)
        """
        if self._learned is not None:
            taught = self._learned.predict(landmarks)
            if taught is not None:
                return taught
        return self._classify_rule_based(landmarks)

    def _classify_rule_based(
        self,
        landmarks: List[List[float]],
    ) -> Tuple[GestureType, float]:
        """Rule-based gesture classification.

        Classifies based on finger states.

        Args:
            landmarks: 21 hand landmarks (normalized 0-1)

        Returns:
            Tuple of (gesture_type, confidence)
        """
        if not landmarks or len(landmarks) != 21:
            return GestureType.UNKNOWN, 0.0

        # Extract key points for classification
        # Landmark indices:
        # Thumb: 1 (MCP), 2 (IP), 3 (tip), 4 (tip direction)
        # Index: 5 (MCP), 6 (PIP), 7 (DIP), 8 (tip)
        # Middle: 9 (MCP), 10 (PIP), 11 (DIP), 12 (tip)
        # Ring: 13 (MCP), 14 (PIP), 15 (DIP), 16 (tip)
        # Pinky: 17 (MCP), 18 (PIP), 19 (DIP), 20 (tip)
        # Wrist: 0

        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]

        # Finger extension is measured along the finger, not up the image: a tip
        # counts as extended when it is clearly farther from the wrist than its
        # PIP joint. That also works for a tilted or sideways hand (the old
        # "tip above joint" test only held for an upright one).
        def _dist(a, b):
            return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

        def is_extended(tip, pip):
            return _dist(tip, wrist) > _dist(pip, wrist) * 1.12

        index_ext = is_extended(index_tip, landmarks[6])
        middle_ext = is_extended(middle_tip, landmarks[10])
        ring_ext = is_extended(ring_tip, landmarks[14])
        pinky_ext = is_extended(pinky_tip, landmarks[18])

        # Thumb extension: use euclidean distance from MCP so thumbs-up/down
        # (vertical thumb) is detected as reliably as a sideways-spread thumb.
        thumb_mcp = landmarks[2]
        thumb_ext = (
            (thumb_tip[0] - thumb_mcp[0]) ** 2 + (thumb_tip[1] - thumb_mcp[1]) ** 2
        ) ** 0.5 > 0.12

        # Count extended fingers
        fingers_extended = sum([index_ext, middle_ext, ring_ext, pinky_ext, thumb_ext])

        # Determine gesture based on finger pattern
        if fingers_extended == 0:
            return GestureType.FIST, 0.85
        elif fingers_extended == 5:
            return GestureType.OPEN_PALM, 0.85
        elif (
            fingers_extended == 2
            and index_ext
            and middle_ext
            and not ring_ext
            and not pinky_ext
        ):
            return GestureType.PEACE, 0.80
        elif fingers_extended == 1 and index_ext:
            return GestureType.POINTING, 0.75
        elif thumb_ext and fingers_extended == 1:
            # Check thumb direction
            if thumb_tip[1] < wrist[1]:
                return GestureType.THUMBS_UP, 0.80
            else:
                return GestureType.THUMBS_DOWN, 0.80
        elif (
            index_ext
            and thumb_ext
            and not middle_ext
            and not ring_ext
            and not pinky_ext
        ):
            # Check if thumb and index form OK sign
            thumb_index_dist = (
                (thumb_tip[0] - index_tip[0]) ** 2 + (thumb_tip[1] - index_tip[1]) ** 2
            ) ** 0.5
            if thumb_index_dist < 0.08:
                return GestureType.OK_SIGN, 0.70

        return GestureType.UNKNOWN, 0.3


class GestureStabilizer:
    """Debounce per-frame gesture labels so one noisy frame cannot flip them.

    The rule-based classifier looks at a single frame and flickers between a
    gesture and UNKNOWN while a hand moves. A new label must be seen
    ``switch_frames`` frames in a row before it replaces the current one; a
    hand that disappears keeps its state for ``hold_frames`` frames, so a
    one-frame tracking loss does not restart the gesture.
    """

    def __init__(self, switch_frames: int = 3, hold_frames: int = 5):
        self._switch_frames = max(1, switch_frames)
        self._hold_frames = hold_frames
        # key -> [stable gesture, candidate, candidate count, frames unseen]
        self._state: dict = {}

    def reset(self) -> None:
        self._state.clear()

    def update(self, observed: dict) -> dict:
        """Feed this frame's raw gestures; return the stable ones.

        Args:
            observed: hand key (e.g. its hand type) -> raw GestureType

        Returns:
            hand key -> stable GestureType, for the hands seen this frame
        """
        stable = {}
        for key, raw in observed.items():
            state = self._state.get(key)
            if state is None:
                # First sighting: no history to protect, take it as is
                self._state[key] = [raw, raw, 0, 0]
                stable[key] = raw
                continue
            state[3] = 0
            if raw == state[0]:
                state[1], state[2] = raw, 0
            else:
                # Count consecutive frames of the same challenger
                state[2] = state[2] + 1 if raw == state[1] else 1
                state[1] = raw
                if state[2] >= self._switch_frames:
                    state[0], state[2] = raw, 0
            stable[key] = state[0]
        for key in list(self._state):
            if key not in observed:
                self._state[key][3] += 1
                if self._state[key][3] > self._hold_frames:
                    del self._state[key]
        return stable


class HandPipeline:
    """Combined hand detection and gesture classification."""

    def __init__(
        self,
        max_hands: int = 2,
        min_confidence: float = 0.5,
        use_builtin_gestures: bool = True,
        metrics: Optional[SystemMetrics] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        motion_gestures: bool = True,
        swipe_min_distance: float = 0.2,
    ):
        """Initialize hand pipeline.

        Args:
            max_hands: Maximum hands to detect
            min_confidence: Minimum confidence threshold
            use_builtin_gestures: Use MediaPipe built-in gestures
            metrics: System metrics
            min_detection_confidence: MediaPipe palm detection confidence
            min_tracking_confidence: MediaPipe landmark tracking confidence
            motion_gestures: Detect swipes and grabs (common/motion.py)
            swipe_min_distance: How far a swipe has to travel, as a share of the picture
        """
        self._max_hands = max_hands
        self._min_confidence = min_confidence
        self._metrics = metrics or SystemMetrics()

        self._detector = HandDetector(
            max_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.learned = LearnedGestures()
        self._classifier = GestureClassifier(use_builtin=use_builtin_gestures, learned=self.learned)
        self._stabilizer = GestureStabilizer()
        self._tracker = HandTracker()
        self._motion: Optional[MotionDetector] = (
            MotionDetector(min_distance=swipe_min_distance) if motion_gestures else None
        )
        # Also report hands whose gesture is unclear (the virtual keyboard needs every hand)
        self.report_all = False
        self._held_conf: Dict[str, float] = {}  # last score of each hand's stable gesture

        self._pinch = PinchTracker()

        self._running = False
        self._input_queue: Optional[ThreadSafeQueue] = None
        self._output_queue: Optional[ThreadSafeQueue] = None

        logger.info(
            f"HandPipeline initialized (max_hands={max_hands}, min_conf={min_confidence})"
        )

    def start(
        self,
        input_queue: ThreadSafeQueue,
        output_queue: ThreadSafeQueue,
    ) -> None:
        """Start the pipeline.

        Args:
            input_queue: Queue to read frames from
            output_queue: Queue to write results to
        """
        self._input_queue = input_queue
        self._output_queue = output_queue
        self._running = True
        logger.info("Hand pipeline started")

    def stop(self) -> None:
        """Stop the pipeline."""
        self._running = False
        logger.info("Hand pipeline stopped")

    def process(self, frame: np.ndarray, now: Optional[float] = None) -> List[DetectedHand]:
        """Process a frame and detect gestures.

        Args:
            frame: Image frame (BGR)
            now: Monotonic time of the frame (default: the current time)

        Returns:
            List of detected hands with gestures
        """
        if now is None:
            now = time.monotonic()
        with LatencyTracker(self._metrics, "hand_detection"):
            detections = self._detector.detect(frame)

        # Teach mode: the first hand of this frame becomes a training example
        if detections and self.learned.capture_status() is not None:
            self.learned.offer_frame(detections[0].get("landmarks", []))

        # Classify every hand first, then debounce the labels across frames
        classified = []
        detections = detections[: self._max_hands]
        # One id per physical hand, kept while it stays in view. MediaPipe's
        # left/right label can flip between frames, so it is not used as identity.
        track_ids = self._tracker.assign([det.get("landmarks", []) for det in detections])
        for key, det in zip(track_ids, detections):
            landmarks = det.get("landmarks", [])
            hand_type = det.get("hand_type", HandType.UNKNOWN)
            confidence = det.get("confidence", 1.0)
            gesture, gesture_conf = self._classifier.classify(landmarks, hand_type)
            classified.append((key, landmarks, hand_type, confidence, gesture, gesture_conf))

        stable = self._stabilizer.update({c[0]: c[4] for c in classified})

        for gone in [k for k in self._held_conf if k not in stable]:
            del self._held_conf[gone]

        self._pinch.forget([c[0] for c in classified])
        motion_detector = getattr(self, "_motion", None)
        if motion_detector is not None:
            motion_detector.forget([c[0] for c in classified], now)
        hands = []
        for key, landmarks, hand_type, confidence, raw_gesture, gesture_conf in classified:
            gesture = stable[key]
            if gesture != raw_gesture:
                # Holding the previous gesture through a noisy frame: its confidence is the one
                # it was last seen with (never raised: a gesture below the configured threshold
                # must not fire just because a noisy frame followed it)
                gesture_conf = self._held_conf.get(key, 0.0)
            else:
                self._held_conf[key] = gesture_conf
            # A pinch is read from the landmarks directly (with hysteresis), so a
            # mouse press starts and ends on the frame the fingers touch/part
            # rather than after the label debounce. Hands showing a clearly
            # different gesture (fist, open palm, ...) are left alone.
            pinching = self._pinch.update(key, landmarks)
            if pinching and raw_gesture in PINCH_OVERRIDABLE:
                gesture, gesture_conf = GestureType.OK_SIGN, max(gesture_conf, 0.8)
            elif not pinching and GestureType.OK_SIGN in (gesture, raw_gesture):
                # The tracker (with hysteresis) decides what a pinch is: the raw OK label, which
                # uses a fixed distance, must not start or prolong a press on its own. Pinch
                # over: do not hold the OK label through the debounce either.
                gesture = raw_gesture if raw_gesture != GestureType.OK_SIGN else GestureType.UNKNOWN

            # Store combined confidence for informational purposes; filter by gesture confidence only
            combined_conf = gesture_conf * confidence

            # Mouse-control gestures score below the default threshold (0.75/0.70
            # vs 0.80), so they get their own floor; otherwise they never fire.
            threshold = self._min_confidence
            if gesture in MOUSE_GESTURES:
                threshold = min(threshold, MOUSE_GESTURE_MIN_CONFIDENCE)

            known = gesture_conf >= threshold and gesture not in (GestureType.UNKNOWN, GestureType.NONE)
            # Motion gestures look at the hand over time. A label below the threshold counts
            # as unknown there too, so a doubtful "open palm" cannot make a swipe.
            motion = None
            if motion_detector is not None:
                motion = motion_detector.update(
                    key, palm_center(landmarks), gesture if known else GestureType.UNKNOWN, now
                )

            if known or motion is not None or getattr(self, "report_all", False):
                # A hand that completed a motion is reported even when its shape is unclear
                # in this very frame (a fast hand blurs)
                hands.append(
                    DetectedHand(
                        id=key,
                        gesture=gesture if known else GestureType.UNKNOWN,
                        gesture_confidence=combined_conf,
                        hand_type=hand_type,
                        landmarks=landmarks,
                        motion=motion,
                    )
                )

        return hands

    @property
    def is_running(self) -> bool:
        """Check if running."""
        return self._running

    @property
    def problem(self) -> Optional[Tuple[str, str]]:
        """Why no hands can be detected, as (what is wrong, how to fix it); None = it works."""
        return self._detector.problem

    def close(self) -> None:
        """Close the pipeline."""
        self._detector.close()
        logger.info("Hand pipeline closed")


def create_hand_pipeline(
    max_hands: int = 2,
    min_confidence: float = 0.5,
    metrics: Optional[SystemMetrics] = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    motion_gestures: bool = True,
    swipe_min_distance: float = 0.2,
) -> HandPipeline:
    """Factory to create hand pipeline.

    Args:
        max_hands: Maximum hands to detect
        min_confidence: Minimum confidence
        metrics: Shared system metrics
        min_detection_confidence: MediaPipe palm detection confidence
        min_tracking_confidence: MediaPipe landmark tracking confidence
        motion_gestures: Detect swipes and grabs
        swipe_min_distance: How far a swipe has to travel, as a share of the picture

    Returns:
        HandPipeline instance
    """
    return HandPipeline(
        max_hands=max_hands,
        min_confidence=min_confidence,
        metrics=metrics,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        motion_gestures=motion_gestures,
        swipe_min_distance=swipe_min_distance,
    )
