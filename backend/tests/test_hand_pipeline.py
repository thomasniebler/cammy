"""Unit tests for hand_pipeline module."""

import unittest
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from cammy.hand_pipeline import (
    HandPipeline,
    HandDetector,
    GestureClassifier,
    create_hand_pipeline,
)
from cammy.common.types import GestureType, HandType
from tests.common import create_test_frame, create_mock_landmarks


class TestGestureClassifier(unittest.TestCase):
    """Tests for GestureClassifier."""

    def test_create_builtin(self):
        """Test creation with builtin."""
        classifier = GestureClassifier(use_builtin=True)
        self.assertIsNotNone(classifier)

    def test_create_rule_based(self):
        """Test creation with rule-based."""
        classifier = GestureClassifier(use_builtin=False)
        self.assertIsNotNone(classifier)

    def test_classify_with_landmarks(self):
        """Test classification with landmarks."""
        classifier = GestureClassifier(use_builtin=False)
        landmarks = create_mock_landmarks()

        gesture, confidence = classifier.classify(landmarks, "right")

        self.assertIsNotNone(gesture)
        self.assertIsInstance(confidence, float)

    def test_classify_empty_landmarks(self):
        """Test classification with empty landmarks."""
        classifier = GestureClassifier(use_builtin=False)

        gesture, confidence = classifier.classify([], "right")

        self.assertEqual(gesture.value, "unknown")
        self.assertEqual(confidence, 0.0)

    def test_classify_rule_based_fist(self):
        """Test rule-based fist detection."""
        classifier = GestureClassifier(use_builtin=False)

        # Create landmarks for closed fist
        landmarks = [[0.5, 0.5, 0.0]] * 21

        gesture, confidence = classifier.classify(landmarks, "right")

        # Should detect as some gesture
        self.assertIsNotNone(gesture)


class TestHandDetector(unittest.TestCase):
    """Tests for HandDetector."""

    def test_create(self):
        """Test detector creation."""
        detector = HandDetector()
        self.assertIsNotNone(detector)

    def test_detect(self):
        """Test hand detection."""
        detector = HandDetector()
        frame = create_test_frame()

        hands = detector.detect(frame)

        self.assertIsInstance(hands, list)


class TestCreateHandPipeline(unittest.TestCase):
    """Tests for create_hand_pipeline factory."""

    def test_create_default(self):
        """Test default creation."""
        pipeline = create_hand_pipeline()
        self.assertIsInstance(pipeline, HandPipeline)

    def test_create_with_params(self):
        """Test creation with params."""
        pipeline = create_hand_pipeline(max_hands=1, min_confidence=0.7)

        self.assertIsInstance(pipeline, HandPipeline)


class TestHandPipeline(unittest.TestCase):
    """Tests for HandPipeline."""

    def test_create(self):
        """Test pipeline creation."""
        pipeline = HandPipeline()
        self.assertIsNotNone(pipeline)
        self.assertFalse(pipeline.is_running)

    def test_process(self):
        """Test frame processing."""
        pipeline = HandPipeline()
        frame = create_test_frame()

        hands = pipeline.process(frame)

        self.assertIsInstance(hands, list)

    def test_start_stop(self):
        """Test start and stop."""
        from cammy.common import ThreadSafeQueue

        pipeline = HandPipeline()
        input_queue = ThreadSafeQueue(maxsize=2)
        output_queue = ThreadSafeQueue(maxsize=2)

        pipeline.start(input_queue, output_queue)
        self.assertTrue(pipeline.is_running)

        pipeline.stop()
        self.assertFalse(pipeline.is_running)


if __name__ == "__main__":
    unittest.main()


class TestGestureStabilizer(unittest.TestCase):
    def setUp(self):
        from cammy.hand_pipeline import GestureStabilizer
        self.stab = GestureStabilizer(switch_frames=3, hold_frames=5)

    def feed(self, *gestures, key="Right"):
        return [self.stab.update({key: g})[key] for g in gestures]

    def test_single_noisy_frame_is_ignored(self):
        P, U = GestureType.POINTING, GestureType.UNKNOWN
        self.assertEqual(self.feed(P, P, U, P, P), [P] * 5)

    def test_needs_consecutive_frames_to_switch(self):
        P, F = GestureType.POINTING, GestureType.FIST
        self.assertEqual(self.feed(P, F, F, F), [P, P, P, F])

    def test_alternating_challengers_never_switch(self):
        P, F, U = GestureType.POINTING, GestureType.FIST, GestureType.UNKNOWN
        self.assertEqual(self.feed(P, F, U, F, U, F), [P] * 6)

    def test_state_survives_short_hand_loss_only(self):
        P, F = GestureType.POINTING, GestureType.FIST
        self.feed(P)
        for _ in range(3):
            self.stab.update({})
        self.assertEqual(self.stab.update({"Right": F})["Right"], P)  # state kept
        stab = type(self.stab)(switch_frames=3, hold_frames=2)
        stab.update({"Right": P})
        for _ in range(4):
            stab.update({})
        self.assertEqual(stab.update({"Right": F})["Right"], F)  # forgotten: first sight

    def test_hands_are_independent(self):
        P, F = GestureType.POINTING, GestureType.FIST
        out = self.stab.update({"Left": P, "Right": F})
        self.assertEqual(out, {"Left": P, "Right": F})


class TestTiltedHandClassification(unittest.TestCase):
    def _hand(self, extended, angle_deg):
        """Landmarks of a hand with the given fingers extended, rotated."""
        import math
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        pts = [[0.0, 0.0]] * 21
        pts[0] = [0.0, 0.0]
        for finger, base in zip(("index", "middle", "ring", "pinky"), (5, 9, 13, 17)):
            x = (base - 13) * 0.03
            ext = finger in extended
            # up the hand: MCP, PIP, DIP, TIP (y grows downward, "up" = -y)
            ys = (-0.2, -0.3, -0.38, -0.46) if ext else (-0.2, -0.3, -0.25, -0.2)
            for i, y in enumerate(ys):
                pts[base + i] = [x, y]
        pts[1], pts[2], pts[3], pts[4] = [0.0, -0.05], [-0.03, -0.1], [-0.02, -0.12], [-0.02, -0.14]
        out = [[0.5 + (x * c - y * s), 0.5 + (x * s + y * c), 0.0] for x, y in pts]
        return out

    def test_pointing_at_any_angle(self):
        clf = GestureClassifier(use_builtin=False)
        for angle in (0, 35, -35, 70):
            gesture, _ = clf.classify(self._hand({"index"}, angle), HandType.RIGHT)
            self.assertEqual(gesture, GestureType.POINTING, f"angle {angle}")
