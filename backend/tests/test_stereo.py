"""Tests for depth from two self-calibrating cameras (common/stereo.py)."""

import math
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from cammy.common.config import CameraConfig
from cammy.common.diagnostics import find_problems

from cammy.common.stereo import (
    StereoCalibration,
    StereoCalibrator,
    direction_difference,
    estimate_calibration,
    rotation_difference,
)
from cammy.common.types import DetectedHand, HandType
from cammy.stereo_pipeline import StereoPipeline

ASPECT = 4.0 / 3.0


class Rig:
    """Two simulated cameras looking at a hand that wanders around."""

    def __init__(self, fov=65.0, baseline=20.0, angles=(3.0, 8.0, 1.5), noise_px=1.5, seed=1):
        self.focal = 0.5 / math.tan(math.radians(fov) / 2)
        self.rotation, _ = cv2.Rodrigues(np.radians(angles))
        centre = np.array([1.0, 0.05, 0.1])
        centre = centre / np.linalg.norm(centre) * baseline
        self.translation = -self.rotation @ centre
        self.noise = noise_px / 640.0
        self.rng = np.random.default_rng(seed)

    def _project(self, points):
        xy = points[:, :2] / points[:, 2:] * self.focal
        xy += self.rng.normal(0, self.noise, xy.shape)
        return np.column_stack([xy[:, 0] + 0.5, xy[:, 1] * ASPECT + 0.5])

    def hand(self, i):
        """Frame i: the hand's 21 points in space and in both pictures (None if out of view)."""
        centre = np.array([22 * math.sin(i / 17), 12 * math.sin(i / 11), 60 + 22 * math.sin(i / 23)])
        points = centre + self.rng.normal(0, 4, (21, 3)) * [1, 1, 0.4]
        a = self._project(points)
        b = self._project((self.rotation @ points.T).T + self.translation)
        if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
            return None
        return points, a, b

    def frames(self, n, start=0):
        return [h for h in (self.hand(i) for i in range(start, start + n)) if h is not None]


def stack(frames):
    return np.vstack([f[1] for f in frames]), np.vstack([f[2] for f in frames])


class TestEstimate(unittest.TestCase):
    def test_finds_the_second_camera_and_the_field_of_view(self):
        rig = Rig()
        a, b = stack(rig.frames(200))
        cal = estimate_calibration(a, b, baseline_cm=20.0, aspect=ASPECT, fov_guess=78.0)
        self.assertIsNotNone(cal)
        self.assertLess(rotation_difference(cal.rotation, rig.rotation), 1.0)
        self.assertLess(direction_difference(cal.translation_cm, rig.translation), 2.0)
        self.assertAlmostEqual(np.linalg.norm(cal.translation_cm), 20.0, places=6)
        self.assertAlmostEqual(cal.fov_degrees, 65.0, delta=3.0)
        self.assertLess(cal.error_px, 3.0)

    def test_depth_is_right_to_a_few_percent(self):
        rig = Rig()
        frames = rig.frames(200)
        cal = estimate_calibration(*stack(frames), baseline_cm=20.0, aspect=ASPECT)
        test = rig.frames(60, start=300)
        truth = np.vstack([f[0] for f in test])
        found = cal.triangulate(*stack(test))
        relative = np.abs(found[:, 2] - truth[:, 2]) / truth[:, 2]
        self.assertLess(np.median(relative), 0.03)
        self.assertLess(np.median(np.linalg.norm(found - truth, axis=1)), 3.0)

    def test_wrong_pairs_among_the_right_ones_are_ignored(self):
        rig = Rig()
        a, b = stack(rig.frames(200))
        wrong = rig.rng.random(len(a)) < 0.1
        b[wrong] += rig.rng.normal(0, 0.08, (int(wrong.sum()), 2))
        cal = estimate_calibration(a, b, baseline_cm=20.0, aspect=ASPECT)
        self.assertIsNotNone(cal)
        self.assertLess(rotation_difference(cal.rotation, rig.rotation), 1.0)

    def test_too_few_points_give_nothing(self):
        a, b = stack(Rig().frames(5))
        self.assertIsNone(estimate_calibration(a, b, baseline_cm=20.0, aspect=ASPECT))

    def test_unrelated_points_give_nothing(self):
        rng = np.random.default_rng(3)
        a, b = rng.random((2000, 2)), rng.random((2000, 2))
        self.assertIsNone(estimate_calibration(a, b, baseline_cm=20.0, aspect=ASPECT))

    def test_baseline_sets_the_scale(self):
        rig = Rig()
        frames = rig.frames(200)
        near = estimate_calibration(*stack(frames), baseline_cm=10.0, aspect=ASPECT)
        far = estimate_calibration(*stack(frames), baseline_cm=20.0, aspect=ASPECT)
        a, b = stack(frames[:5])
        np.testing.assert_allclose(far.triangulate(a, b), 2 * near.triangulate(a, b), rtol=1e-3)


class TestCalibrationData(unittest.TestCase):
    def test_survives_saving(self):
        rig = Rig()
        cal = estimate_calibration(*stack(rig.frames(200)), baseline_cm=20.0, aspect=ASPECT)
        again = StereoCalibration.from_dict(cal.to_dict())
        np.testing.assert_allclose(again.rotation, cal.rotation)
        np.testing.assert_allclose(again.translation_cm, cal.translation_cm)
        self.assertEqual(again.fov_degrees, cal.fov_degrees)

    def test_error_of_right_pairs_is_small_and_of_wrong_ones_large(self):
        rig = Rig()
        frames = rig.frames(200)
        cal = estimate_calibration(*stack(frames), baseline_cm=20.0, aspect=ASPECT)
        _, a, b = frames[0]
        self.assertLess(np.median(cal.error_of(a, b)), 4.0)
        self.assertGreater(np.median(cal.error_of(a, b + [0.0, 0.1])), 20.0)


class TestCalibrator(unittest.TestCase):
    def _feed(self, calibrator, rig, n, start=0):
        for _, a, b in rig.frames(n, start):
            calibrator.add(a, b)

    def test_nothing_before_the_hand_has_been_around(self):
        rig = Rig()
        calibrator = StereoCalibrator(aspect=ASPECT)
        self.assertEqual(calibrator.progress, 0.0)
        _, a, b = rig.hand(0)
        for _ in range(200):  # a hand that stays in one place says too little
            calibrator.add(a, b)
        self.assertIsNone(calibrator.calibration)
        self.assertLess(calibrator.progress, 1.0)

    def test_calibrates_while_the_hand_moves_around(self):
        rig = Rig()
        calibrator = StereoCalibrator(baseline_cm=20.0, aspect=ASPECT)
        self._feed(calibrator, rig, 400)
        cal = calibrator.calibration
        self.assertIsNotNone(cal)
        self.assertEqual(calibrator.progress, 1.0)
        self.assertLess(rotation_difference(cal.rotation, rig.rotation), 1.5)
        self.assertAlmostEqual(cal.fov_degrees, 65.0, delta=4.0)

    def test_moved_camera_starts_a_new_calibration(self):
        rig = Rig()
        calibrator = StereoCalibrator(baseline_cm=20.0, aspect=ASPECT)
        self._feed(calibrator, rig, 400)
        self.assertIsNotNone(calibrator.calibration)

        moved = Rig(angles=(-4.0, -6.0, 0.0), seed=2)
        self._feed(calibrator, moved, 60)
        self.assertEqual(calibrator.recalibrations, 1)
        self._feed(calibrator, moved, 400, start=60)
        cal = calibrator.calibration
        self.assertIsNotNone(cal)
        self.assertLess(rotation_difference(cal.rotation, moved.rotation), 1.5)

    def test_steady_cameras_keep_their_calibration(self):
        rig = Rig()
        calibrator = StereoCalibrator(baseline_cm=20.0, aspect=ASPECT)
        self._feed(calibrator, rig, 1500)
        self.assertIsNotNone(calibrator.calibration)
        self.assertEqual(calibrator.recalibrations, 0)

    def test_restored_calibration_is_used_at_once_and_dropped_if_it_no_longer_fits(self):
        rig = Rig()
        cal = estimate_calibration(*stack(rig.frames(200)), baseline_cm=20.0, aspect=ASPECT)
        calibrator = StereoCalibrator(baseline_cm=20.0, aspect=ASPECT)
        calibrator.restore(cal)
        self.assertIs(calibrator.calibration, cal)
        self._feed(calibrator, Rig(angles=(-4.0, -6.0, 0.0), seed=2), 40)
        self.assertIsNone(calibrator.calibration)

    def test_other_picture_format_starts_over(self):
        rig = Rig()
        calibrator = StereoCalibrator(baseline_cm=20.0, aspect=ASPECT)
        self._feed(calibrator, rig, 400)
        calibrator.set_aspect(16 / 9)
        self.assertIsNone(calibrator.calibration)
        self.assertEqual(calibrator.progress, 0.0)


class FakeDetector:
    """Stands in for the hand detector of the second camera."""

    problem = None

    def __init__(self):
        self.hands = []

    def detect(self, frame):
        return self.hands


def detected(landmarks, hand_type=HandType.RIGHT, hand_id="h"):
    return DetectedHand(id=hand_id, hand_type=hand_type, landmarks=[[x, y, 0.0] for x, y in landmarks])


class TestStereoPipeline(unittest.TestCase):
    def setUp(self):
        self.file = Path(tempfile.mkdtemp()) / "stereo.json"
        self.detector = FakeDetector()
        self.pipeline = StereoPipeline(self.detector, baseline_cm=20.0, calibration_file=self.file)
        self.rig = Rig()

    def _show(self, pipeline, frame, t, hand_type=HandType.RIGHT):
        """One moment: the second camera's picture, then the first camera's hand."""
        points, a, b = frame
        self.detector.hands = [{"landmarks": b.tolist(), "hand_type": hand_type}]
        pipeline.process_second(None, t)
        hand = detected(a, hand_type)
        pipeline.locate([hand], t, ASPECT)
        return points, hand

    def _calibrate(self, pipeline=None, n=400):
        pipeline = pipeline or self.pipeline
        # 10 pictures a second of a hand that moves slowly enough to be used
        for i, frame in enumerate(self.rig.frames(n)):
            self._show(pipeline, frame, i * 0.5)
        return n * 0.5

    def test_no_position_before_the_cameras_are_calibrated(self):
        _, hand = self._show(self.pipeline, self.rig.hand(0), 0.0)
        self.assertIsNone(hand.position_cm)
        self.assertFalse(self.pipeline.status()["calibrated"])

    def test_hand_gets_its_position_in_centimetres(self):
        t = self._calibrate()
        status = self.pipeline.status()
        self.assertTrue(status["calibrated"])
        self.assertAlmostEqual(status["fov_degrees"], 65.0, delta=4.0)
        points, hand = self._show(self.pipeline, self.rig.hand(500), t + 1)
        palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
        self.assertIsNotNone(hand.position_cm)
        self.assertLess(np.linalg.norm(np.array(hand.position_cm) - palm), 4.0)
        self.assertEqual(hand.to_dict()["position_cm"], hand.position_cm)

    def test_fast_hand_is_not_used_to_calibrate(self):
        for i, frame in enumerate(self.rig.frames(400)):
            self._show(self.pipeline, frame, i * 0.001)  # the same path in a fraction of the time
        self.assertEqual(self.pipeline.status()["progress"], 0.0)

    def test_old_picture_of_the_second_camera_gives_no_position(self):
        t = self._calibrate()
        points, a, b = self.rig.hand(500)
        self.detector.hands = [{"landmarks": b.tolist(), "hand_type": HandType.RIGHT}]
        self.pipeline.process_second(None, t + 1)
        hand = detected(a)
        self.pipeline.locate([hand], t + 2, ASPECT)
        self.assertIsNone(hand.position_cm)

    def test_hand_the_second_camera_does_not_see_gets_no_position(self):
        t = self._calibrate()
        self.detector.hands = []
        self.pipeline.process_second(None, t + 1)
        hand = detected(self.rig.hand(500)[1])
        self.pipeline.locate([hand], t + 1, ASPECT)
        self.assertIsNone(hand.position_cm)

    def test_two_hands_are_told_apart(self):
        t = self._calibrate()
        one, two = self.rig.frames(1, start=500)[0], self.rig.frames(40, start=530)[-1]
        # The second camera lists the hands the other way round
        self.detector.hands = [
            {"landmarks": two[2].tolist(), "hand_type": HandType.RIGHT},
            {"landmarks": one[2].tolist(), "hand_type": HandType.RIGHT},
        ]
        self.pipeline.process_second(None, t + 1)
        hands = [detected(one[1], hand_id="a"), detected(two[1], hand_id="b")]
        self.pipeline.locate(hands, t + 1, ASPECT)
        for (points, _, _), hand in zip((one, two), hands):
            palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
            self.assertLess(np.linalg.norm(np.array(hand.position_cm) - palm), 4.0)

    def test_second_camera_between_two_pictures_is_carried_on(self):
        t = self._calibrate()
        # The hand moves to the right; the second camera saw it 30 and 60 ms ago
        still = self.rig.hand(500)[0]

        def at(dx):
            points = still + [dx, 0.0, 0.0]
            a = self.rig._project(points)
            b = self.rig._project((self.rig.rotation @ points.T).T + self.rig.translation)
            return points, a, b

        for dx, when in ((-12.0, t + 0.94), (-6.0, t + 0.97)):
            self.detector.hands = [{"landmarks": at(dx)[2].tolist(), "hand_type": HandType.RIGHT}]
            self.pipeline.process_second(None, when)
        points, a, _ = at(0.0)
        hand = detected(a)
        self.pipeline.locate([hand], t + 1.0, ASPECT)
        palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
        self.assertLess(np.linalg.norm(np.array(hand.position_cm) - palm), 4.0)

    def test_calibration_is_kept_for_the_next_start(self):
        self._calibrate()
        self.assertTrue(self.file.exists())
        again = StereoPipeline(FakeDetector(), baseline_cm=20.0, calibration_file=self.file)
        self.assertTrue(again.status()["calibrated"])

    def _show_two(self, rig, i, t):
        """A left and a right hand, seen by both cameras."""
        left, right = rig.frames(60, start=i)[0], rig.frames(60, start=i + 60)[-1]
        self.detector.hands = [
            {"landmarks": right[2].tolist(), "hand_type": HandType.RIGHT},
            {"landmarks": left[2].tolist(), "hand_type": HandType.LEFT},
        ]
        self.pipeline.process_second(None, t)
        hands = [detected(left[1], HandType.LEFT, "l"), detected(right[1], HandType.RIGHT, "r")]
        self.pipeline.locate(hands, t, ASPECT)
        return hands

    def test_moved_camera_is_noticed_with_both_hands_in_view(self):
        t = self._calibrate()
        moved = Rig(angles=(-4.0, -6.0, 0.0), seed=2)
        for k in range(20):
            self._show_two(moved, 500, t + 1 + k * 0.5)
        self.assertFalse(self.pipeline.status()["calibrated"])

    def test_moved_camera_forgets_the_saved_calibration(self):
        t = self._calibrate()
        self.assertTrue(self.file.exists())
        moved = Rig(angles=(-4.0, -6.0, 0.0), seed=2)
        for k, frame in enumerate(moved.frames(40)):
            self._show(self.pipeline, frame, t + 1 + k * 0.5)
        self.assertFalse(self.pipeline.status()["calibrated"])
        self.assertFalse(self.file.exists())
        again = StereoPipeline(FakeDetector(), baseline_cm=20.0, calibration_file=self.file)
        self.assertFalse(again.status()["calibrated"])

    def test_calibration_for_another_camera_distance_is_not_used(self):
        self._calibrate()
        again = StereoPipeline(FakeDetector(), baseline_cm=12.0, calibration_file=self.file)
        self.assertFalse(again.status()["calibrated"])

    def test_broken_calibration_file_is_ignored(self):
        self.file.write_text("not json")
        again = StereoPipeline(FakeDetector(), calibration_file=self.file)
        self.assertFalse(again.status()["calibrated"])

    def test_problem_is_the_detectors(self):
        self.detector.problem = ("no model", "download it")
        self.assertEqual(self.pipeline.problem, ("no model", "download it"))


class TestDepthDiagnostics(unittest.TestCase):
    def test_depth_problem_is_a_warning(self):
        problems = find_problems(
            camera_index=0, frame_age_s=0.1, hand_problem=None, key_backend="ydotool",
            pointer_backend="hyprland", pointer_can_click=True, websocket_available=True,
            depth_problem=("camera 2 (the second camera) delivers no picture.", "Check it."),
        )
        self.assertEqual([(p.id, p.severity) for p in problems], [("depth", "warning")])

    def test_config_has_no_second_camera_by_default(self):
        self.assertIsNone(CameraConfig().second_device_index)
        self.assertEqual(CameraConfig().baseline_cm, 20.0)


class TestServerDepth(unittest.TestCase):
    def _problem(self, second, stereo=None):
        from types import SimpleNamespace
        from cammy.server import RestAPI

        now = time.time()
        api = RestAPI()
        api.set_dependencies(
            camera=SimpleNamespace(device_index=0, get_latest_frame=lambda: SimpleNamespace(timestamp=now)),
            second_camera=second and SimpleNamespace(
                device_index=second[0],
                get_latest_frame=lambda: second[1] and SimpleNamespace(timestamp=second[1]),
            ),
            stereo_pipeline=stereo,
        )
        return api._depth_problem()

    def test_no_second_camera_is_no_problem(self):
        self.assertIsNone(self._problem(None))

    def test_second_camera_with_a_fresh_picture_is_no_problem(self):
        self.assertIsNone(self._problem((2, time.time())))

    def test_second_camera_without_a_picture(self):
        self.assertIn("camera 2", self._problem((2, None))[0])
        self.assertIn("camera 2", self._problem((2, time.time() - 60))[0])

    def test_second_camera_that_is_the_first_one(self):
        self.assertIn("same as the first", self._problem((0, time.time()))[0])

    def test_detector_problem_is_passed_on(self):
        from types import SimpleNamespace

        stereo = SimpleNamespace(problem=("the model file is missing.", "Run it."))
        self.assertEqual(self._problem((2, time.time()), stereo), stereo.problem)

    def test_gestures_message_carries_the_calibration_state(self):
        from cammy.server import WebSocketServer

        server = WebSocketServer()
        sent = []
        server.broadcast = sent.append
        hand = DetectedHand(position_cm=[1.0, 2.0, 50.0])
        server.broadcast_gestures([hand], {"calibrated": True, "progress": 1.0})
        server.broadcast_gestures([hand])
        self.assertEqual(sent[0]["depth"], {"calibrated": True, "progress": 1.0})
        self.assertEqual(sent[0]["gestures"][0]["position_cm"], [1.0, 2.0, 50.0])
        self.assertNotIn("depth", sent[1])


if __name__ == "__main__":
    unittest.main()
