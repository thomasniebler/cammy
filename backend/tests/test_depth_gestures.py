"""Tests for push / pull and for the check that locks them (depth_motion.py, depth_trust.py)."""

import unittest
from types import SimpleNamespace

import numpy as np

from cammy.common.config import DetectionConfig
from cammy.common.depth_motion import DepthMotionDetector
from cammy.common.depth_trust import DepthTrust
from cammy.common.diagnostics import find_problems
from cammy.common.stereo import StereoCalibration
from cammy.common.types import DEPTH_GESTURES, MAPPABLE_GESTURES, GestureType
from cammy.stereo_pipeline import MAX_REDOS, StereoPipeline

from tests.sim_hands import (
    ASPECT, OPEN_HAND, Film, HandDetectorStub, TwoCameras, glide, motions,
)

PUSH, PULL, OPEN = GestureType.PUSH, GestureType.PULL, GestureType.OPEN_PALM


class TestDepthMotion(unittest.TestCase):
    """The detector alone, on exact positions."""

    def _play(self, path, seconds=3.0, detector=None, gesture=OPEN, noise_cm=0.0, motion_at=None, start=0.0, fps=30):
        detector = detector or DepthMotionDetector(10.0)
        found = []
        for i in range(int(seconds * fps)):
            t = i / fps
            label = gesture(t) if callable(gesture) else gesture
            motion = detector.update(
                "h", path(t), label, start + t, motion_at(i) if motion_at else None, noise_cm
            )
            if motion is not None:
                found.append(motion)
        return found

    def test_towards_the_camera_is_push_and_away_is_pull(self):
        self.assertEqual(self._play(glide([0, 0, 65], [1, 1, 48], 1, 0.35)), [PUSH])
        self.assertEqual(self._play(glide([0, 0, 48], [1, 1, 65], 1, 0.35)), [PULL])

    def test_works_at_low_frame_rates(self):
        for fps in (10, 12, 15, 20, 60):
            with self.subTest(fps=fps):
                self.assertEqual(self._play(glide([0, 0, 65], [1, 1, 48], 1, 0.4), fps=fps), [PUSH])
                self.assertEqual(self._play(glide([0, 0, 48], [1, 1, 65], 1, 0.4), fps=fps), [PULL])
                self.assertEqual(self._play(glide([0, 0, 70], [0, 0, 45], 1, 2.0), 4, fps=fps), [])

    def test_short_slow_and_sideways_movements_do_not_count(self):
        self.assertEqual(self._play(glide([0, 0, 60], [0, 0, 53], 1, 0.25)), [])
        self.assertEqual(self._play(glide([0, 0, 70], [0, 0, 45], 1, 2.0), 4), [])
        self.assertEqual(self._play(glide([-12, 0, 60], [12, 0, 48], 1, 0.35)), [])

    def test_hand_that_enters_moving_does_not_count(self):
        self.assertEqual(self._play(lambda t: [0, 0, max(45.0, 80 - 80 * t)]), [])

    def test_only_an_open_hand_counts(self):
        path = glide([0, 0, 65], [0, 0, 45], 1, 0.35)
        self.assertEqual(self._play(path, gesture=GestureType.POINTING), [])
        blurred = lambda t: GestureType.UNKNOWN if 1.1 < t < 1.2 else OPEN
        self.assertEqual(self._play(path, gesture=blurred), [PUSH])

    def test_the_way_back_does_not_count(self):
        def there_and_back(t):
            return glide([0, 0, 65], [0, 0, 48], 1, 0.35)(t) if t < 1.4 else \
                glide([0, 0, 48], [0, 0, 65], 1.4, 0.4)(t)
        self.assertEqual(self._play(there_and_back), [PUSH])

    def test_movement_has_to_stand_out_from_the_noise(self):
        path = glide([0, 0, 65], [0, 0, 51], 1, 0.35)
        self.assertEqual(self._play(path, noise_cm=1.0), [PUSH])
        self.assertEqual(self._play(path, noise_cm=4.0), [])

    def test_swipe_of_the_same_movement_is_reported_once(self):
        swipe = GestureType.SWIPE_UP
        path = glide([0, 0, 65], [0, -5, 48], 1, 0.35)
        # ... in the middle of the push, and shortly after it
        for frame in (36, 50):
            self.assertEqual(self._play(path, motion_at=lambda i: swipe if i == frame else None), [PUSH])

    def test_real_swipe_passes_and_blocks_the_push(self):
        swipe = GestureType.SWIPE_LEFT
        found = self._play(
            glide([0, 0, 60], [25, 0, 45], 1, 0.35), motion_at=lambda i: swipe if i == 41 else None
        )
        self.assertEqual(found, [swipe])

    def test_grab_passes_through(self):
        grab = GestureType.GRAB
        found = self._play(lambda t: [0, 0, 60], motion_at=lambda i: grab if i == 20 else None)
        self.assertEqual(found, [grab])

    def test_forgets_a_hand_that_left(self):
        detector = DepthMotionDetector()
        detector.update("h", [0, 0, 60], OPEN, 0.0)
        detector.forget(1.0)
        self.assertEqual(detector._hands, {})


class TestDepthTrust(unittest.TestCase):
    def _measure(self, trust, scale_at=lambda z: 1.0, distances=(45, 60, 80), noise=0.0, start=0.0):
        rng = np.random.default_rng(1)
        t = start
        for z in distances:
            for _ in range(30):
                points = OPEN_HAND * scale_at(z) + [0, 0, z + rng.normal(0, noise or 1e-9)]
                t += 1 / 30
                trust.add("h", points, t)
        return t

    def test_no_verdict_before_there_is_enough(self):
        trust = DepthTrust(20.0)
        self.assertFalse(trust.trusted)
        trust.add("h", OPEN_HAND + [0, 0, 60], 0.0)
        self.assertFalse(trust.trusted)
        self.assertIsNone(trust.problem)

    def test_hand_of_human_size_is_trusted(self):
        for scale in (0.8, 1.0, 1.2):
            trust = DepthTrust(20.0)
            self._measure(trust, lambda z: scale)
            self.assertTrue(trust.trusted, scale)
            self.assertIsNone(trust.problem)

    def test_wrong_baseline_locks_and_suggests_the_right_one(self):
        trust = DepthTrust(40.0)
        self._measure(trust, lambda z: 2.0)
        self.assertFalse(trust.trusted)
        what, fix = trust.problem
        self.assertIn("palm measures", what)
        self.assertIn("baseline_cm", fix)
        self.assertIn("about 20)", fix)

    def test_size_that_depends_on_the_distance_locks(self):
        trust = DepthTrust(20.0)
        t = self._measure(trust, lambda z: z / 60)
        self.assertFalse(trust.trusted)
        self.assertIn("depending on its distance", trust.problem[0])
        self.assertGreater(trust.inconsistent_for(t), 0.0)

    def test_noisy_distance_locks_and_quiet_one_is_measured(self):
        trust = DepthTrust(20.0)
        self._measure(trust, noise=6.0)
        self.assertIn("jumps", trust.problem[0])
        trust = DepthTrust(20.0)
        self._measure(trust, noise=1.0)
        self.assertTrue(trust.trusted)
        self.assertAlmostEqual(trust.noise_cm, 1.0, delta=0.4)

    def test_old_measurements_are_dropped(self):
        trust = DepthTrust(20.0)
        t = self._measure(trust, lambda z: 2.0)
        self._measure(trust, start=t + 120)
        self.assertTrue(trust.trusted)

    def test_reset_takes_the_trust_away(self):
        trust = DepthTrust(20.0)
        self._measure(trust)
        trust.reset()
        self.assertFalse(trust.trusted)


class TestThroughTheCameras(unittest.TestCase):
    """The whole way: pictures' landmarks of two cameras -> calibration -> gestures."""

    @classmethod
    def setUpClass(cls):
        cls.cameras = TwoCameras()
        cls.film = Film(StereoPipeline(HandDetectorStub(), calibration_file=None), None, cls.cameras)
        cls.film.detector = cls.film.pipeline._detector
        cls.film.calibrate()

    def setUp(self):
        self.film.now += 5.0  # the hand was away

    def _known(self, baseline_cm=20.0, cameras=None, **kwargs):
        """A pipeline that starts with the exact calibration, scaled to the configured baseline."""
        cameras = cameras or self.cameras
        detector = HandDetectorStub()
        pipeline = StereoPipeline(detector, baseline_cm=baseline_cm, calibration_file=None, **kwargs)
        pipeline._calibrator.restore(StereoCalibration(
            cameras.rotation, cameras.translation * baseline_cm / 20.0, 65.0, ASPECT, 1.5
        ))
        pipeline._save_if_new()
        return Film(pipeline, detector, cameras)

    def test_cameras_that_calibrated_themselves_are_trusted(self):
        status = self.film.pipeline.status()
        self.assertTrue(status["calibrated"])
        self.assertTrue(status["trusted"])
        self.assertNotIn("locked", status)

    def test_push_and_pull(self):
        for start, end, expected in (
            ([0, 9, 65], [1, 9, 48], PUSH), ([0, 9, 50], [2, 9, 68], PULL), ([5, 9, 65], [8, 9, 45], PUSH),
        ):
            self.film.now += 5.0
            self.assertEqual(motions(self.film.run(glide(start, end, 1, 0.35), 2.5)), [expected])

    def test_other_movements_are_neither(self):
        for start, end, duration in (
            ([0, 9, 65], [0, 9, 65], 1), ([-12, 9, 60], [12, 9, 56], 0.35),
            ([0, 9, 60], [0, 9, 55], 0.25), ([0, 9, 70], [0, 9, 45], 2.0),
        ):
            self.film.now += 5.0
            self.assertEqual(motions(self.film.run(glide(start, end, 1, duration), 3.5)), [])

    def test_wrong_baseline_locks_the_gestures(self):
        film = self._known(baseline_cm=40.0)
        film.run(lambda t: [0, 9, 60], 2.0)
        self.assertEqual(motions(film.run(glide([0, 9, 65], [0, 9, 45], 1, 0.35), 2.5)), [])
        self.assertIn("palm measures", film.pipeline.depth_problem[0])
        self.assertEqual(film.pipeline.status()["locked"], film.pipeline.depth_problem[0])

    def test_first_push_counts_only_after_the_hand_was_measured(self):
        film = self._known()
        self.assertEqual(motions(film.run(glide([0, 9, 65], [0, 9, 45], 0.3, 0.35), 0.8)), [])
        self.assertEqual(motions(film.run(glide([0, 9, 45], [0, 9, 65], 1.5, 0.35), 3.0)), [PULL])

    def test_switched_off(self):
        film = self._known(depth_gestures=False)
        film.run(lambda t: [0, 9, 60], 2.0)
        seen = film.run(glide([0, 9, 65], [0, 9, 45], 1, 0.35), 2.5)
        self.assertEqual(motions(seen), [])
        self.assertIsNotNone(seen[-1][1].position_cm)

    def test_inconsistent_calibration_is_redone_a_few_times(self):
        film = self._known()
        pipeline = film.pipeline
        for n in range(1, MAX_REDOS + 2):
            calibration = StereoCalibration(
                self.cameras.rotation, self.cameras.translation, 65.0, ASPECT, 1.5
            )
            pipeline._calibrator.restore(calibration)
            pipeline._save_if_new()
            pipeline._trust._inconsistent_since = 0.0
            pipeline._redo_if_inconsistent(5.0)
            self.assertIs(pipeline._calibrator.calibration, calibration)
            pipeline._redo_if_inconsistent(11.0)
            if n <= MAX_REDOS:
                self.assertIsNone(pipeline._calibrator.calibration)
            else:
                self.assertIs(pipeline._calibrator.calibration, calibration)


class TestWiring(unittest.TestCase):
    def test_push_and_pull_can_be_mapped(self):
        for gesture in DEPTH_GESTURES:
            self.assertIn(gesture, MAPPABLE_GESTURES)

    def test_config_defaults(self):
        self.assertTrue(DetectionConfig().depth_gestures)
        self.assertEqual(DetectionConfig().push_min_distance_cm, 10.0)

    def _problems(self, **kwargs):
        return [(p.id, p.severity) for p in find_problems(
            camera_index=0, frame_age_s=0.1, hand_problem=None, key_backend="ydotool",
            pointer_backend="hyprland", pointer_can_click=True, websocket_available=True, **kwargs,
        )]

    def test_lock_is_reported_unless_the_camera_is_the_problem(self):
        lock = ("your palm measures 17 cm.", "Measure.")
        self.assertEqual(self._problems(depth_lock=lock), [("depth_lock", "warning")])
        self.assertEqual(
            self._problems(depth_lock=lock, depth_problem=("no picture.", "Check.")), [("depth", "warning")]
        )

    def test_server_passes_the_lock_on(self):
        from cammy.server import RestAPI

        api = RestAPI()
        api.set_dependencies(stereo_pipeline=SimpleNamespace(problem=None, depth_problem=("x.", "y.")))
        self.assertIn("depth_lock", [p.id for p in api.find_problems()])


if __name__ == "__main__":
    unittest.main()
