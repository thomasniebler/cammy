"""Tests for the status report: what does not work, and how to fix it."""

import time
import unittest
from types import SimpleNamespace
from unittest import mock

from cammy.server import RestAPI

try:
    from fastapi.testclient import TestClient

    HAVE_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_CLIENT = False


class TestDiagnostics(unittest.TestCase):
    """common/diagnostics.py: what the web UI reports as not working."""

    def _find(self, **overrides):
        from cammy.common.diagnostics import find_problems

        state = dict(
            camera_index=0,
            frame_age_s=0.05,
            hand_problem=None,
            key_backend="ydotool",
            pointer_backend="hyprland",
            pointer_can_click=True,
            websocket_available=True,
        )
        state.update(overrides)
        return find_problems(**state)

    def test_nothing_to_report_when_everything_works(self):
        self.assertEqual(self._find(), [])

    def test_camera_without_a_fresh_frame_is_an_error(self):
        for age in (None, 5.0):
            problems = self._find(frame_age_s=age)
            self.assertEqual([p.id for p in problems], ["camera"])
            self.assertEqual(problems[0].severity, "error")
            self.assertIn("Camera 0", problems[0].message)

    def test_missing_hand_detection_carries_its_reason_and_fix(self):
        problem = self._find(hand_problem=("the model file is missing.", "Run `task download-models`."))[0]
        self.assertEqual(problem.id, "hand_detection")
        self.assertIn("model file is missing", problem.message)
        self.assertIn("download-models", problem.fix)

    def test_action_backends_are_warnings_not_errors(self):
        from cammy.common.diagnostics import problems_to_dict

        problems = self._find(key_backend=None, pointer_backend=None)
        self.assertEqual({p.id for p in problems}, {"keys", "pointer"})
        self.assertTrue(problems_to_dict(problems)["ok"])

    def test_pointer_that_cannot_click_is_reported(self):
        self.assertEqual([p.id for p in self._find(pointer_can_click=False)], ["pointer_click"])

    def test_errors_make_the_status_not_ok(self):
        from cammy.common.diagnostics import problems_to_dict

        body = problems_to_dict(self._find(websocket_available=False))
        self.assertFalse(body["ok"])
        self.assertEqual(body["problems"][0]["id"], "live_updates")

    def test_hand_detector_explains_a_missing_model(self):
        from cammy import hand_pipeline

        # The check happens after the imports: stand in for mediapipe where it is not installed
        names = ("mediapipe", "mediapipe.tasks", "mediapipe.tasks.python", "mediapipe.tasks.python.vision")
        with mock.patch.dict("sys.modules", {name: mock.MagicMock() for name in names}), \
                mock.patch.object(hand_pipeline, "MEDIAPIPE_AVAILABLE", True), \
                mock.patch.object(hand_pipeline, "_HAND_MODEL_PATH", "/nonexistent/hand.task"):
            detector = hand_pipeline.HandDetector()
        self.assertIn("/nonexistent/hand.task", detector.problem[0])
        self.assertIn("download-models", detector.problem[1])

    def test_hand_detector_explains_missing_mediapipe(self):
        from cammy import hand_pipeline

        with mock.patch.object(hand_pipeline, "MEDIAPIPE_AVAILABLE", False):
            self.assertIn("mediapipe", hand_pipeline.HandDetector().problem[0])


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestStatusEndpoint(unittest.TestCase):
    def _client(self, frame, hand_problem=None):
        api = RestAPI()
        api.set_dependencies(
            camera=SimpleNamespace(device_index=2, get_latest_frame=lambda: frame),
            hand_pipeline=SimpleNamespace(problem=hand_problem),
            action_executor=SimpleNamespace(
                key_backend="ydotool", pointer_backend="hyprland", pointer_can_click=True
            ),
        )
        return TestClient(api.create_app())

    def test_reports_ok_with_a_fresh_frame(self):
        with mock.patch("cammy.server.WEBSOCKETS_AVAILABLE", True):
            body = self._client(SimpleNamespace(timestamp=time.time())).get("/api/status").json()
        self.assertEqual(body, {"ok": True, "problems": []})

    def test_reports_camera_and_hand_detection(self):
        with mock.patch("cammy.server.WEBSOCKETS_AVAILABLE", True):
            body = self._client(None, ("the model file is missing.", "Run it.")).get("/api/status").json()
        self.assertFalse(body["ok"])
        self.assertEqual([p["id"] for p in body["problems"]], ["camera", "hand_detection"])
        self.assertIn("Camera 2", body["problems"][0]["message"])
