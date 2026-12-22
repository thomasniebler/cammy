"""Tests for the virtual keyboard (common/virtual_keyboard.py) and its wiring."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cammy.common.config import CammyConfig
from cammy.common.stereo import StereoCalibration
from cammy.common.types import DetectedHand
from cammy.common.virtual_keyboard import (
    IDLE_CLOSE_S, MAX_MISSES, TapDetector, VirtualKeyboard, check_targets, fit_table, key_rows,
)

from tests.sim_typing import FLAT_HAND, Typist


class TestKeys(unittest.TestCase):
    def test_letters_are_where_the_layout_has_them(self):
        def at(layout, x, y):
            return next(k.id for k in key_rows(layout) if (k.x, k.y) == (x, y))
        self.assertEqual((at("de", 5, 1), at("de", 0, 3), at("de", 10, 2)), ("z", "y", "ä"))
        self.assertEqual((at("us", 5, 1), at("us", 0, 3)), ("y", "z"))
        self.assertEqual((at("fr", 0, 1), at("hu", 5, 1), at("xx", 5, 1)), ("a", "z", "y"))

    def test_keys_are_unique_and_do_not_overlap(self):
        for layout in ("de", "us", "fr", "ch"):
            keys = key_rows(layout)
            self.assertEqual(len({k.id for k in keys}), len(keys))
            cells = [(k.x + i, k.y) for k in keys for i in range(int(k.width))]
            self.assertEqual(len(set(cells)), len(cells))
            self.assertEqual(len(set(check_targets(keys))), 5)

    def test_every_key_can_be_pressed(self):
        from cammy.common.keys import parse_combo

        for key in key_rows("us"):
            self.assertTrue(parse_combo(key.combo))
            self.assertTrue(parse_combo(f"shift+{key.combo}"))


class TestTable(unittest.TestCase):
    def test_surface_under_a_flat_hand(self):
        a = np.radians(30)
        normal = np.array([0, np.sin(a), -np.cos(a)])
        axes = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], normal])
        points = np.array([0, 0, 60]) + FLAT_HAND @ axes
        centre, found, residual = fit_table(points)
        self.assertGreater(found @ normal, 0.999)
        self.assertLess(abs((centre - [0, 0, 60]) @ normal), 0.2)
        self.assertLess(residual, 0.1)


class TestTapDetector(unittest.TestCase):
    def _taps(self, heights, surface=0.5, tolerance=1.5, fps=30):
        detector = TapDetector(1.5)
        return [i for i, h in enumerate(heights)
                if detector.update(h, surface, tolerance, None, i / fps) is not None]

    def test_quick_way_down_is_one_tap(self):
        up = [3.5] * 8
        self.assertEqual(len(self._taps(up + [2.5, 1.0, 0.5, 0.5, 0.5, 0.5, 2.0] + up)), 1)

    def test_tap_is_known_as_soon_as_the_finger_stops(self):
        self.assertEqual(self._taps([3.5] * 8 + [2.5, 1.0, 0.5, 0.5, 0.5]), [11])

    def test_no_tap_in_the_air_or_from_a_jump_or_a_slow_descent(self):
        up = [3.5] * 8
        self.assertEqual(self._taps(up + [2.5, 2.2, 2.0, 2.2] + up), [])
        self.assertEqual(self._taps(up + [0.5] + up), [])
        self.assertEqual(self._taps([3.5 - 0.05 * i for i in range(60)] + [0.5] * 10), [])

    def test_finger_has_to_lift_before_the_next_tap(self):
        down = [2.5, 1.0, 0.5, 0.5]
        self.assertEqual(len(self._taps([3.5] * 8 + down + [0.9, 0.5, 0.8, 0.5, 0.5] * 3)), 1)
        self.assertEqual(len(self._taps(([3.5] * 8 + down) * 3)), 3)


class TestTyping(unittest.TestCase):
    """The whole way: landmarks in two pictures -> table -> check -> keys."""

    def test_types_what_is_tapped(self):
        typist = Typist()
        self.assertEqual(typist.lay_down(), [])
        self.assertEqual(typist.keyboard.state, "checking")
        self.assertEqual(len(typist.keyboard.layout()["keys"]), len(key_rows("de")))
        typist.raise_hand()
        for _ in range(5):  # nothing is typed during the check
            self.assertEqual(typist.tap(typist.keyboard.status()["target"]), [])
        self.assertEqual(typist.keyboard.state, "typing")

        text = "hallo jarvis, zeig mir öl"
        typed = []
        for char in text:
            typed += typist.tap("space" if char == " " else char)
        self.assertEqual(typed, ["space" if c == " " else c for c in text])
        # Shift counts for one key
        self.assertEqual(typist.tap("shift") + typist.tap("z") + typist.tap("z"), ["shift+z", "z"])
        self.assertEqual(typist.tap("enter"), ["enter"])

    def test_hovering_and_resting_type_nothing(self):
        typist = Typist(seed=2)
        self.assertEqual(typist.pass_check(), "typing")
        self.assertEqual(typist.show(lambda t: typist._typing_hand(0, 0, 3.0), 15), [])
        # Laying the finger down may count as one tap, resting there as none
        typist.show(lambda t: typist._typing_hand(0, 0, max(0.0, 3.0 - t)), 4)
        self.assertEqual(typist.show(lambda t: typist._typing_hand(0, 0, 0.0), 15), [])

    def test_most_taps_are_right_in_worse_conditions(self):
        for conditions in ({"fps": 20}, {"noise_px": 1.0}, {"tilt": 45.0}):
            with self.subTest(**conditions):
                typist = Typist(seed=4, **conditions)
                self.assertEqual(typist.pass_check(), "typing")
                keys = [k.id for k in key_rows("de") if k.id != "shift"]
                wanted = [typist.random.choice(keys) for _ in range(40)]
                right = sum(typist.tap(k) == [k] for k in wanted)
                self.assertGreaterEqual(right, 36)

    def test_wrong_measurement_never_gets_to_typing(self):
        typist = Typist(baseline_cm=40.0)
        self.assertEqual(typist.lay_down(6.0), [])
        self.assertEqual(typist.keyboard.state, "placing")
        self.assertTrue(typist.keyboard.status()["locked"])
        self.assertIn("palm measures", typist.keyboard.status()["hint"])

    def test_noisy_fingertips_are_refused(self):
        typist = Typist(noise_px=3.0)
        typist.lay_down(6.0)
        self.assertEqual(typist.keyboard.state, "placing")
        typist = Typist()
        with mock.patch("cammy.common.virtual_keyboard.MAX_TIP_NOISE_CM", 0.1):
            typist.lay_down()
        self.assertEqual(typist.keyboard.state, "placing")
        self.assertIn("jumps", typist.keyboard.status()["hint"])

    def test_taps_on_wrong_keys_start_over(self):
        typist = Typist()
        typist.lay_down()
        typist.raise_hand()
        for _ in range(MAX_MISSES):
            typist.tap("n")
            self.assertEqual(typist.keyboard.state, "checking")
        typist.tap("n")
        self.assertEqual(typist.keyboard.state, "placing")
        self.assertEqual(typist.keyboard.layout()["keys"], [])

    def test_starting_over_with_a_second_hand_in_view(self):
        typist = Typist()
        typist.lay_down()
        keyboard = typist.keyboard
        keyboard._misses = MAX_MISSES
        spot = keyboard.plane.polygons["n"].mean(axis=0)
        hands = [
            DetectedHand(id=i, landmarks=[[*spot, 0.0]] * 21, points_cm=np.zeros((21, 3))) for i in "ab"
        ]
        with mock.patch.object(TapDetector, "update", lambda self, height, s, t, place, now: (0.5, place)):
            self.assertEqual(keyboard.update(hands, typist.pipeline.calibration, None, typist.now), [])
        self.assertEqual(keyboard.state, "placing")

    def test_new_calibration_needs_a_new_placement(self):
        typist = Typist()
        self.assertEqual(typist.pass_check(), "typing")
        old = typist.pipeline.calibration
        new = StereoCalibration.from_dict(old.to_dict())
        self.assertEqual(typist.keyboard.update([], new, None, typist.now), [])
        self.assertEqual(typist.keyboard.state, "placing")

    def test_lock_pauses_typing(self):
        typist = Typist()
        self.assertEqual(typist.pass_check(), "typing")
        with mock.patch.object(type(typist.pipeline), "lock_reason", "Locked: test"):
            self.assertEqual(typist.tap("g"), [])
            self.assertEqual(typist.keyboard.status()["hint"], "Locked: test")
        self.assertEqual(typist.tap("g"), ["g"])

    def test_closes_when_nobody_is_there(self):
        typist = Typist()
        self.assertEqual(typist.pass_check(), "typing")
        calibration = typist.pipeline.calibration
        typist.keyboard.update([], calibration, None, typist.now + IDLE_CLOSE_S - 5)
        self.assertTrue(typist.keyboard.active)
        typist.keyboard.update([], calibration, None, typist.now + IDLE_CLOSE_S + 5)
        self.assertFalse(typist.keyboard.active)

    def test_hand_too_far_aside_is_told_so(self):
        typist = Typist()
        typist.origin = np.array([-14.0, 0.0, 60.0])
        typist.lay_down(5.0)
        self.assertEqual(typist.keyboard.state, "placing")
        self.assertIn("does not fit", typist.keyboard.status()["hint"])


class TestCalibrationHold(unittest.TestCase):
    def test_no_new_estimate_while_held(self):
        from cammy.common.stereo import StereoCalibrator
        from tests.test_stereo import ASPECT, Rig

        rig = Rig()
        calibrator = StereoCalibrator(aspect=ASPECT)
        frames = rig.frames(800)
        for _, a, b in frames[:300]:
            calibrator.add(a, b)
        held = calibrator.calibration
        self.assertIsNotNone(held)
        calibrator.hold = True
        for _, a, b in frames[300:]:
            calibrator.add(a, b)
        self.assertIs(calibrator.calibration, held)
        for _, a, b in Rig(angles=(-4.0, -6.0, 0.0), seed=2).frames(40):  # a camera was moved
            calibrator.add(a, b)
        self.assertIsNot(calibrator.calibration, held)


class TestMainLoop(unittest.TestCase):
    def _app(self, combos=()):
        from cammy.main import CammyApp

        app = CammyApp(CammyConfig())
        app._keyboard = VirtualKeyboard()
        app._keyboard.start("us")
        app._keyboard.update = lambda *a: list(combos)
        app._stereo_pipeline = SimpleNamespace(
            calibration=None, lock_reason=None, hold_calibration=mock.Mock()
        )
        app._hand_pipeline = SimpleNamespace(report_all=False)
        app._action_executor = mock.Mock(is_enabled=True)
        app._server = mock.Mock(is_running=True)
        return app

    def test_taps_are_pressed_and_the_hands_do_nothing_else(self):
        app = self._app(["a", "shift+b"])
        self.assertTrue(app._run_keyboard([DetectedHand()], 1.0))
        self.assertEqual([c.args[0] for c in app._action_executor.type_key.call_args_list], ["a", "shift+b"])
        self.assertTrue(app._hand_pipeline.report_all)
        self.assertEqual(app._server.broadcast.call_args.args[0]["type"], "keyboard")

    def test_kill_switch_closes_the_keyboard(self):
        app = self._app(["a"])
        app._action_executor.is_enabled = False
        self.assertFalse(app._run_keyboard([DetectedHand()], 1.0))
        app._action_executor.type_key.assert_not_called()
        self.assertFalse(app._keyboard.active)
        self.assertFalse(app._hand_pipeline.report_all)

    def test_closing_is_announced_once(self):
        app = self._app()
        app._run_keyboard([], 1.0)
        app._keyboard.stop()
        app._run_keyboard([], 1.1)
        app._run_keyboard([], 1.2)
        self.assertEqual([c.args[0]["state"] for c in app._server.broadcast.call_args_list], ["placing", "off"])

    def test_no_second_camera_no_keyboard(self):
        app = self._app()
        app._keyboard = None
        self.assertFalse(app._run_keyboard([], 1.0))


class TestTypeKey(unittest.TestCase):
    def test_nothing_is_sent_while_disabled(self):
        from cammy.action_executor import ActionExecutor, ActionResult

        executor = ActionExecutor()
        executor._key_press = mock.Mock()
        executor._key_press.execute.return_value = ActionResult.SUCCESS
        self.assertTrue(executor.type_key("a"))
        executor._key_press.execute.assert_called_once_with({"key": "a"})
        executor.disable()
        self.assertFalse(executor.type_key("a"))
        executor._key_press.execute.assert_called_once()


class TestApi(unittest.TestCase):
    def _client(self, keyboard, key_backend="ydotool"):
        from cammy.server import FASTAPI_AVAILABLE, RestAPI

        if not FASTAPI_AVAILABLE:
            self.skipTest("fastapi not installed")
        try:
            from fastapi.testclient import TestClient
        except Exception:
            self.skipTest("test client not installed")
        api = RestAPI()
        api.set_dependencies(
            keyboard=keyboard, action_executor=mock.Mock(is_enabled=True, key_backend=key_backend)
        )
        return TestClient(api.create_app())

    def test_needs_a_second_camera_and_a_way_to_press_keys(self):
        client = self._client(None)
        self.assertIn("second camera", client.get("/api/keyboard").json()["unavailable"])
        self.assertEqual(client.post("/api/keyboard/start").status_code, 409)
        client = self._client(VirtualKeyboard(), key_backend=None)
        self.assertEqual(client.post("/api/keyboard/start").status_code, 409)

    def test_open_and_close(self):
        keyboard = VirtualKeyboard()
        client = self._client(keyboard)
        self.assertEqual(client.get("/api/keyboard").json()["state"], "off")
        self.assertEqual(client.post("/api/keyboard/start").status_code, 200)
        self.assertEqual(client.get("/api/keyboard").json()["state"], "placing")
        client.post("/api/keyboard/stop")
        self.assertFalse(keyboard.active)


class TestCtl(unittest.TestCase):
    def _run(self, status):
        from cammy import ctl

        calls = []

        def request(port, path, method="GET", timeout=1.0):
            calls.append((method, path))
            return status if method == "GET" else {"status": "ok"}
        with mock.patch.object(ctl, "request", request), mock.patch("builtins.print"):
            return ctl.main(["keyboard"]), calls[1:]

    def test_opens_closes_and_says_why_not(self):
        self.assertEqual(self._run({"state": "off", "unavailable": None}), (0, [("POST", "/api/keyboard/start")]))
        self.assertEqual(self._run({"state": "typing", "unavailable": None}), (0, [("POST", "/api/keyboard/stop")]))
        self.assertEqual(self._run({"state": "off", "unavailable": "no"}), (3, []))
        self.assertEqual(self._run(None), (2, []))


if __name__ == "__main__":
    unittest.main()
