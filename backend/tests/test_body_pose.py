"""Tests for body poses: classification, hold time, pipeline and dispatch."""

import unittest
from unittest import mock

import numpy as np

from cammy.action_executor import ActionResult, create_action_executor
from cammy.common.body_pose import PoseHold, classify_pose
from cammy.common.diagnostics import find_problems
from cammy.common.engage import EngageGate
from cammy.common.types import MAPPABLE_GESTURES, POSE_GESTURES, DetectedPose, GestureType
from cammy import pose_pipeline
from cammy.pose_pipeline import PosePipeline

G = GestureType


def body(**moved):
    """33 landmarks of a person facing the camera, arms hanging; override by name.

    The person's left side is on the right of the (unmirrored) picture.
    """
    points = {
        "nose": (0.50, 0.30),
        "l_shoulder": (0.60, 0.45), "r_shoulder": (0.40, 0.45),
        "l_elbow": (0.63, 0.60), "r_elbow": (0.37, 0.60),
        "l_wrist": (0.64, 0.75), "r_wrist": (0.36, 0.75),
        "l_hip": (0.57, 0.80), "r_hip": (0.43, 0.80),
    }
    index = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
             "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24}
    points.update(moved)
    landmarks = [[0.5, 0.5, 0.0] for _ in range(33)]  # everything else: not seen
    for name, value in points.items():
        landmarks[index[name]] = [value[0], value[1], value[2] if len(value) > 2 else 1.0]
    return landmarks


class TestClassifyPose(unittest.TestCase):
    def test_arms_hanging_is_no_pose(self):
        self.assertIsNone(classify_pose(body()))

    def test_both_arms_up(self):
        self.assertEqual(classify_pose(body(l_wrist=(0.62, 0.10), r_wrist=(0.38, 0.10))), G.ARMS_UP)

    def test_one_arm_up_is_the_persons_own_side(self):
        self.assertEqual(classify_pose(body(l_wrist=(0.62, 0.10))), G.LEFT_ARM_UP)
        self.assertEqual(classify_pose(body(r_wrist=(0.38, 0.10))), G.RIGHT_ARM_UP)

    def test_hand_at_face_height_is_not_an_arm_up(self):
        # where a hand is while pointing at the camera
        self.assertIsNone(classify_pose(body(r_wrist=(0.38, 0.32))))

    def test_t_pose(self):
        pose = body(l_elbow=(0.72, 0.45), l_wrist=(0.85, 0.46), r_elbow=(0.28, 0.45), r_wrist=(0.15, 0.44))
        self.assertEqual(classify_pose(pose), G.T_POSE)

    def test_one_arm_out_is_no_t_pose(self):
        self.assertIsNone(classify_pose(body(l_elbow=(0.72, 0.45), l_wrist=(0.85, 0.46))))

    def test_leaning_lowers_the_shoulder_on_that_side(self):
        self.assertEqual(classify_pose(body(l_shoulder=(0.60, 0.52), r_shoulder=(0.40, 0.42))), G.LEAN_LEFT)
        self.assertEqual(classify_pose(body(l_shoulder=(0.60, 0.42), r_shoulder=(0.40, 0.52))), G.LEAN_RIGHT)

    def test_slight_tilt_is_no_lean(self):
        self.assertIsNone(classify_pose(body(l_shoulder=(0.60, 0.47), r_shoulder=(0.40, 0.45))))

    def test_unseen_wrist_does_not_count(self):
        self.assertIsNone(classify_pose(body(l_wrist=(0.62, 0.10, 0.2))))

    def test_no_shoulders_no_pose(self):
        self.assertIsNone(classify_pose(body(l_shoulder=(0.60, 0.45, 0.1), l_wrist=(0.62, 0.10))))
        self.assertIsNone(classify_pose(None))
        self.assertIsNone(classify_pose([]))

    def test_person_seen_from_the_side_is_no_pose(self):
        self.assertIsNone(classify_pose(body(l_shoulder=(0.51, 0.45), r_shoulder=(0.50, 0.45), l_wrist=(0.5, 0.1))))

    def test_size_in_the_picture_does_not_matter(self):
        far = [[0.5 + (x - 0.5) * 0.3, 0.5 + (y - 0.5) * 0.3, v] for x, y, v in body(l_wrist=(0.62, 0.10))]
        self.assertEqual(classify_pose(far), G.LEFT_ARM_UP)


class TestPoseHold(unittest.TestCase):
    def _feed(self, hold, poses, dt=0.1):
        return [hold.update(p, i * dt) for i, p in enumerate(poses)]

    def test_pose_counts_after_the_hold_time_and_once(self):
        hold = PoseHold(hold_s=0.5)
        out = self._feed(hold, [G.ARMS_UP] * 12)
        self.assertEqual([o for o in out if o], [G.ARMS_UP])
        self.assertEqual(out.index(G.ARMS_UP), 5)
        self.assertEqual(hold.current, G.ARMS_UP)

    def test_short_pose_does_not_count(self):
        hold = PoseHold(hold_s=0.5)
        self.assertEqual([o for o in self._feed(hold, [G.ARMS_UP] * 3 + [None] * 10) if o], [])
        self.assertIsNone(hold.current)

    def test_short_dropout_does_not_restart_the_hold(self):
        hold = PoseHold(hold_s=0.5, gap_s=0.25)
        out = self._feed(hold, [G.T_POSE, G.T_POSE, None, G.T_POSE, G.T_POSE, G.T_POSE, G.T_POSE])
        self.assertEqual([o for o in out if o], [G.T_POSE])

    def test_pose_has_to_be_left_before_it_counts_again(self):
        hold = PoseHold(hold_s=0.3)
        out = self._feed(hold, [G.ARMS_UP] * 8 + [None] * 5 + [G.ARMS_UP] * 8)
        self.assertEqual([o for o in out if o], [G.ARMS_UP, G.ARMS_UP])

    def test_pose_seen_again_after_a_long_break_starts_a_new_hold(self):
        hold = PoseHold(hold_s=0.5, gap_s=0.25)
        hold.update(G.ARMS_UP, 0.0)
        hold.update(None, 0.1)
        out = [hold.update(G.ARMS_UP, 10.0 + i * 0.125) for i in range(6)]  # e.g. the camera stalled
        self.assertEqual(out, [None, None, None, None, G.ARMS_UP, None])

    def test_changing_pose_starts_a_new_hold(self):
        hold = PoseHold(hold_s=0.3)
        out = self._feed(hold, [G.LEFT_ARM_UP] * 2 + [G.ARMS_UP] * 6)
        self.assertEqual([o for o in out if o], [G.ARMS_UP])


class TestTypes(unittest.TestCase):
    def test_poses_can_be_mapped(self):
        for pose in POSE_GESTURES:
            self.assertIn(pose, MAPPABLE_GESTURES)

    def test_to_dict(self):
        data = DetectedPose(pose=G.T_POSE, landmarks=[[0.123456, 0.5, 0.987]]).to_dict()
        self.assertEqual(data, {"pose": "t_pose", "landmarks": [[0.1235, 0.5, 0.99]]})
        self.assertEqual(DetectedPose().to_dict(), {"pose": None})


class TestPosePipeline(unittest.TestCase):
    def _pipeline(self, frames):
        frames = iter(frames)
        p = PosePipeline.__new__(PosePipeline)
        p._metrics = __import__("cammy.common.metrics", fromlist=["SystemMetrics"]).SystemMetrics()
        p._detector = mock.Mock(detect=lambda frame: next(frames), problem=None)
        p._hold = PoseHold(hold_s=0.3)
        return p

    def test_reports_the_pose_once_it_is_held(self):
        up = body(l_wrist=(0.62, 0.10), r_wrist=(0.38, 0.10))
        p = self._pipeline([up] * 6)
        frame = np.zeros((4, 4, 3), np.uint8)
        out = [p.process(frame, now=i * 0.1) for i in range(6)]
        self.assertEqual([o.started for o in out if o.started], [G.ARMS_UP])
        self.assertEqual(out[-1].pose, G.ARMS_UP)
        self.assertEqual(len(out[0].landmarks), 33)

    def test_nobody_in_the_picture(self):
        p = self._pipeline([None, None])
        self.assertIsNone(p.process(np.zeros((4, 4, 3), np.uint8), now=0.0))

    def test_missing_model_is_explained(self):
        names = ("mediapipe", "mediapipe.tasks", "mediapipe.tasks.python", "mediapipe.tasks.python.vision")
        with mock.patch.dict("sys.modules", {name: mock.MagicMock() for name in names}), \
                mock.patch.object(pose_pipeline, "MEDIAPIPE_AVAILABLE", True), \
                mock.patch.object(pose_pipeline, "_POSE_MODEL_PATH", "/nonexistent/pose.task"):
            detector = pose_pipeline.PoseDetector()
        self.assertIn("/nonexistent/pose.task", detector.problem[0])
        self.assertIn("download-models", detector.problem[1])
        self.assertIsNone(detector.detect(np.zeros((4, 4, 3), np.uint8)))

    def test_missing_mediapipe_is_explained(self):
        with mock.patch.object(pose_pipeline, "MEDIAPIPE_AVAILABLE", False):
            self.assertIn("mediapipe", pose_pipeline.PoseDetector().problem[0])


class TestTrigger(unittest.TestCase):
    def _executor(self, gate=None):
        executor = create_action_executor(mapping={G.ARMS_UP: "volume_mute"}, engage_gate=gate)
        ran = []
        executor._execute_action = lambda config: ran.append(config.action_name) or ActionResult.SUCCESS
        return executor, ran

    def test_mapped_pose_runs_its_command(self):
        executor, ran = self._executor()
        actions = executor.trigger(G.ARMS_UP)
        self.assertEqual(ran, ["volume_mute"])
        self.assertEqual([a.action_name for a in actions], ["volume_mute"])

    def test_unmapped_pose_does_nothing(self):
        executor, ran = self._executor()
        self.assertEqual(executor.trigger(G.T_POSE), [])
        self.assertEqual(ran, [])

    def test_pose_does_not_need_pointer_control(self):
        executor, ran = self._executor(EngageGate())
        executor.trigger(G.ARMS_UP)
        self.assertEqual(ran, ["volume_mute"])

    def test_disabled_executor_ignores_poses(self):
        executor, ran = self._executor()
        executor.disable()
        self.assertEqual(executor.trigger(G.ARMS_UP), [])
        self.assertEqual(ran, [])

    def test_two_threads_at_once_run_the_command_once(self):
        import threading
        import time

        executor, ran = self._executor()

        def slow(config):
            time.sleep(0.05)
            ran.append(config.action_name)
            return ActionResult.SUCCESS

        executor._execute_action = slow
        threads = [threading.Thread(target=executor.trigger, args=(G.ARMS_UP,)) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(ran, ["volume_mute"])

    def test_cooldown_applies(self):
        executor, ran = self._executor()
        executor.trigger(G.ARMS_UP)
        executor.trigger(G.ARMS_UP)
        self.assertEqual(ran, ["volume_mute"])


class TestDiagnostics(unittest.TestCase):
    def test_pose_problem_is_a_warning(self):
        problems = find_problems(
            camera_index=0, frame_age_s=0.1, hand_problem=None, key_backend="ydotool",
            pointer_backend="hyprland", pointer_can_click=True, websocket_available=True,
            pose_problem=("the model file is missing.", "Run `task download-models`."),
        )
        self.assertEqual([(p.id, p.severity) for p in problems], [("pose_detection", "warning")])
