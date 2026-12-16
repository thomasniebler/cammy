"""Tests for motion gestures: swipes and grab."""

import unittest

import numpy as np

from cammy.action_executor import create_action_executor
from cammy.common.engage import EngageGate
from cammy.common.hand_tracker import HandTracker
from cammy.common.metrics import SystemMetrics
from cammy.common.motion import MotionDetector, REFRACTORY_S
from cammy.common.pinch import PinchTracker
from cammy.common.types import MAPPABLE_GESTURES, MOTION_GESTURES, DetectedHand, GestureType, HandType
from cammy.hand_pipeline import GestureStabilizer, HandPipeline

OPEN, FIST, UNKNOWN, POINTING = (
    GestureType.OPEN_PALM, GestureType.FIST, GestureType.UNKNOWN, GestureType.POINTING,
)
FPS = 30.0


def play(detector, path, gesture=OPEN, start=0.0, hand="h"):
    """Feed palm positions at 30 fps; returns (motions found, time after the last frame)."""
    found, t = [], start
    for item in path:
        pos, g = (item, gesture) if isinstance(item[0], float) else item
        motion = detector.update(hand, pos, g, t)
        if motion:
            found.append(motion)
        t += 1 / FPS
    return found, t


def rest(x, y, frames=8):
    return [(x, y)] * frames


def stroke(x0, y0, x1, y1, frames=6):
    return [(x0 + (x1 - x0) * i / frames, y0 + (y1 - y0) * i / frames) for i in range(1, frames + 1)]


def swipe(x0, y0, x1, y1, frames=6):
    return rest(x0, y0) + stroke(x0, y0, x1, y1, frames) + rest(x1, y1)


class TestSwipe(unittest.TestCase):
    def test_four_directions_from_the_users_point_of_view(self):
        cases = {
            # the picture is mirrored: moving left in the frame is the user's right
            GestureType.SWIPE_RIGHT: (0.7, 0.5, 0.3, 0.5),
            GestureType.SWIPE_LEFT: (0.3, 0.5, 0.7, 0.5),
            GestureType.SWIPE_UP: (0.5, 0.7, 0.5, 0.3),
            GestureType.SWIPE_DOWN: (0.5, 0.3, 0.5, 0.7),
        }
        for expected, path in cases.items():
            found, _ = play(MotionDetector(), swipe(*path))
            self.assertEqual(found, [expected])

    def test_fires_once_when_the_hand_stops(self):
        found, _ = play(MotionDetector(), swipe(0.7, 0.5, 0.3, 0.5) + rest(0.3, 0.5, 30))
        self.assertEqual(found, [GestureType.SWIPE_RIGHT])

    def test_too_short_a_movement_is_no_swipe(self):
        found, _ = play(MotionDetector(), swipe(0.5, 0.5, 0.4, 0.5, frames=3))
        self.assertEqual(found, [])

    def test_slow_movement_is_no_swipe(self):
        found, _ = play(MotionDetector(), swipe(0.7, 0.5, 0.3, 0.5, frames=60))
        self.assertEqual(found, [])

    def test_diagonal_movement_is_no_swipe(self):
        found, _ = play(MotionDetector(), swipe(0.7, 0.7, 0.4, 0.4))
        self.assertEqual(found, [])

    def test_hand_entering_the_picture_moving_is_no_swipe(self):
        # raised into view: never seen at rest before it moves
        found, _ = play(MotionDetector(), stroke(0.5, 1.0, 0.5, 0.5) + rest(0.5, 0.5))
        self.assertEqual(found, [])

    def test_hand_leaving_the_picture_is_no_swipe(self):
        # dropped out of view: the stroke never ends inside the picture
        found, _ = play(MotionDetector(), rest(0.5, 0.4) + stroke(0.5, 0.4, 0.5, 0.95))
        self.assertEqual(found, [])

    def test_return_stroke_is_ignored(self):
        there = swipe(0.7, 0.5, 0.3, 0.5)
        back = stroke(0.3, 0.5, 0.7, 0.5) + rest(0.7, 0.5)
        found, _ = play(MotionDetector(), there + back)
        self.assertEqual(found, [GestureType.SWIPE_RIGHT])

    def test_a_second_swipe_after_a_pause_counts(self):
        detector = MotionDetector()
        _, t = play(detector, swipe(0.7, 0.5, 0.3, 0.5))
        found, _ = play(detector, swipe(0.3, 0.5, 0.7, 0.5), start=t + REFRACTORY_S)
        self.assertEqual(found, [GestureType.SWIPE_LEFT])

    def test_blurred_frames_during_the_stroke_are_tolerated(self):
        moving = [(p, UNKNOWN if i in (2, 3) else OPEN) for i, p in enumerate(stroke(0.7, 0.5, 0.3, 0.5))]
        path = [(p, OPEN) for p in rest(0.7, 0.5)] + moving + [(p, OPEN) for p in rest(0.3, 0.5)]
        found, _ = play(MotionDetector(), path)
        self.assertEqual(found, [GestureType.SWIPE_RIGHT])

    def test_a_pointing_hand_never_swipes(self):
        found, _ = play(MotionDetector(), swipe(0.7, 0.5, 0.3, 0.5), gesture=POINTING)
        self.assertEqual(found, [])

    def test_mostly_unknown_hand_is_no_swipe(self):
        moving = [(p, UNKNOWN) for p in stroke(0.7, 0.5, 0.3, 0.5)]
        path = [(p, OPEN) for p in rest(0.7, 0.5)] + moving + [(p, UNKNOWN) for p in rest(0.3, 0.5)]
        found, _ = play(MotionDetector(), path)
        self.assertEqual(found, [])

    def test_min_distance_is_configurable(self):
        path = swipe(0.6, 0.5, 0.3, 0.5)
        self.assertEqual(play(MotionDetector(min_distance=0.5), path)[0], [])
        self.assertEqual(play(MotionDetector(min_distance=0.2), path)[0], [GestureType.SWIPE_RIGHT])

    def test_hands_are_tracked_separately(self):
        detector = MotionDetector()
        left, right = swipe(0.3, 0.3, 0.3, 0.7), rest(0.8, 0.5, len(swipe(0.3, 0.3, 0.3, 0.7)))
        found = []
        for i, (a, b) in enumerate(zip(left, right)):
            found.append((detector.update("a", a, OPEN, i / FPS), detector.update("b", b, OPEN, i / FPS)))
        self.assertEqual([f for f in found if f != (None, None)], [(GestureType.SWIPE_DOWN, None)])

    def test_forgotten_hand_starts_afresh(self):
        detector = MotionDetector()
        _, t = play(detector, rest(0.7, 0.5))
        detector.forget([], t + 5)
        # the same id returns already moving: no rest seen since
        found, _ = play(detector, stroke(0.7, 0.5, 0.3, 0.5) + rest(0.3, 0.5), start=t + 5)
        self.assertEqual(found, [])


class TestGrab(unittest.TestCase):
    def _frames(self, *gestures):
        return [((0.5, 0.5), g) for g in gestures]

    def test_open_hand_closing_is_a_grab(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, *[FIST] * 5))
        self.assertEqual(found, [GestureType.GRAB])

    def test_unclear_frames_while_closing_are_tolerated(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, UNKNOWN, UNKNOWN, *[FIST] * 5))
        self.assertEqual(found, [GestureType.GRAB])

    def test_a_fist_without_an_open_hand_before_is_no_grab(self):
        found, _ = play(MotionDetector(), self._frames(*[FIST] * 10))
        self.assertEqual(found, [])

    def test_fist_long_after_the_open_hand_is_no_grab(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, *[POINTING] * 30, *[FIST] * 5))
        self.assertEqual(found, [])

    def test_held_fist_grabs_once_even_through_an_unclear_frame(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, FIST, FIST, UNKNOWN, FIST, FIST))
        self.assertEqual(found, [GestureType.GRAB])

    def test_fist_pointing_fist_without_reopening_grabs_once(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, FIST, FIST, POINTING, POINTING, FIST, FIST))
        self.assertEqual(found, [GestureType.GRAB])

    def test_open_close_open_close_grabs_twice(self):
        found, _ = play(MotionDetector(), self._frames(*[OPEN] * 5, *[FIST] * 5, *[OPEN] * 5, *[FIST] * 5))
        self.assertEqual(found, [GestureType.GRAB, GestureType.GRAB])


class TestTypes(unittest.TestCase):
    def test_motion_gestures_can_be_mapped(self):
        for gesture in MOTION_GESTURES:
            self.assertIn(gesture, MAPPABLE_GESTURES)

    def test_motion_is_sent_to_the_ui(self):
        hand = DetectedHand(gesture=OPEN, motion=GestureType.SWIPE_LEFT)
        self.assertEqual(hand.to_dict()["motion"], "swipe_left")
        self.assertNotIn("motion", DetectedHand(gesture=OPEN).to_dict())


def hand_landmarks(x, y):
    """21 landmarks whose palm centre is (x, y)."""
    return [[x, y, 0.0] for _ in range(21)]


class TestPipelineMotion(unittest.TestCase):
    def _pipeline(self, frames, motion=True):
        """frames: list of (x, y, gesture, confidence) for one hand per frame."""
        frames = iter(frames)
        current = {}

        class Det:
            def detect(_, frame):
                x, y, current["g"], current["c"] = next(frames)
                return [{"landmarks": hand_landmarks(x, y), "hand_type": HandType.RIGHT, "confidence": 1.0}]

        class Cls:
            def classify(_, landmarks, hand_type):
                return current["g"], current["c"]

        class Learned:
            def capture_status(_):
                return None

        p = HandPipeline.__new__(HandPipeline)
        p._detector, p._classifier, p.learned = Det(), Cls(), Learned()
        p._max_hands, p._min_confidence = 2, 0.8
        p._metrics = SystemMetrics()
        p._stabilizer, p._pinch, p._tracker = GestureStabilizer(), PinchTracker(), HandTracker()
        p._held_conf = {}
        p._motion = MotionDetector() if motion else None
        return p

    def _run(self, pipeline, n):
        frame = np.zeros((4, 4, 3), np.uint8)
        return [pipeline.process(frame, now=i / FPS) for i in range(n)]

    def test_swipe_is_reported_on_the_hand(self):
        path = swipe(0.7, 0.5, 0.3, 0.5)
        out = self._run(self._pipeline([(x, y, OPEN, 0.9) for x, y in path]), len(path))
        motions = [h.motion for hands in out for h in hands if h.motion]
        self.assertEqual(motions, [GestureType.SWIPE_RIGHT])

    def test_grab_is_reported_with_the_fist(self):
        frames = [(0.5, 0.5, OPEN, 0.9)] * 6 + [(0.5, 0.5, FIST, 0.9)] * 6
        out = self._run(self._pipeline(frames), len(frames))
        grabbed = [h for hands in out for h in hands if h.motion]
        self.assertEqual([(h.motion, h.gesture) for h in grabbed], [(GestureType.GRAB, FIST)])

    def test_low_confidence_open_hand_does_not_swipe(self):
        path = swipe(0.7, 0.5, 0.3, 0.5)
        out = self._run(self._pipeline([(x, y, OPEN, 0.3) for x, y in path]), len(path))
        self.assertEqual([h for hands in out for h in hands], [])

    def test_switched_off(self):
        path = swipe(0.7, 0.5, 0.3, 0.5)
        out = self._run(self._pipeline([(x, y, OPEN, 0.9) for x, y in path], motion=False), len(path))
        self.assertEqual([h.motion for hands in out for h in hands if h.motion], [])


class TestExecutorMotion(unittest.TestCase):
    def _executor(self, gate=None):
        executor = create_action_executor(
            mapping={GestureType.SWIPE_LEFT: "media_prev", GestureType.GRAB: "volume_mute"},
            engage_gate=gate,
        )
        ran = []
        executor._execute_action = lambda config: ran.append(config.action_name) or \
            __import__("cammy.action_executor", fromlist=["ActionResult"]).ActionResult.SUCCESS
        return executor, ran

    def test_swipe_runs_its_command_without_a_gate(self):
        executor, ran = self._executor()
        executor.execute([DetectedHand(gesture=OPEN, motion=GestureType.SWIPE_LEFT)])
        self.assertIn("media_prev", ran)

    def test_unmapped_motion_does_nothing(self):
        executor, ran = self._executor()
        executor.execute([DetectedHand(gesture=UNKNOWN, motion=GestureType.SWIPE_UP)])
        self.assertEqual(ran, [])

    def test_motion_on_a_hand_of_unknown_shape_still_counts(self):
        executor, ran = self._executor()
        executor.execute([DetectedHand(gesture=UNKNOWN, motion=GestureType.SWIPE_LEFT)])
        self.assertEqual(ran, ["media_prev"])

    def test_motion_needs_control_when_a_gate_is_set(self):
        gate = EngageGate()
        executor, ran = self._executor(gate)
        executor.execute([DetectedHand(gesture=POINTING, motion=GestureType.SWIPE_LEFT)])
        self.assertEqual(ran, [])
        gate.engaged = True
        executor.execute([DetectedHand(gesture=POINTING, motion=GestureType.SWIPE_LEFT)])
        self.assertEqual(ran, ["media_prev"])

    def test_grab_is_reported_to_the_ui_by_name(self):
        executor, _ = self._executor()
        sent = []
        executor.set_on_action_executed(sent.append)
        executor.execute([DetectedHand(gesture=FIST, motion=GestureType.GRAB)])
        self.assertIn("grab", [m.get("gesture") for m in sent if m.get("type") == "action_executed"])
