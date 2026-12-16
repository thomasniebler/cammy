"""Tests for pinch click/drag, lag-compensated press and the scroll gesture."""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy import action_executor as ae
from cammy.action_executor import ActionExecutor, ActionMapper, MouseControlAction
from cammy.common.pinch import PinchTracker, pinch_ratio
from cammy.common.hand_tracker import HandTracker
from cammy.common.learned_gestures import LearnedGestures
from cammy.action_executor import ActionResult
from cammy.common.types import ActionType, DetectedHand, GestureType, HandType

POINT, PINCH, PEACE = GestureType.POINTING, GestureType.OK_SIGN, GestureType.PEACE


def landmarks(tip=(0.5, 0.5), pinch_gap=None):
    """21 landmarks: wrist at the bottom, middle MCP above it (scale 0.2)."""
    lm = [[0.5, 0.9, 0.0] for _ in range(21)]
    lm[9] = [0.5, 0.7, 0.0]
    lm[8] = [tip[0], tip[1], 0.0]
    gap = 0.5 if pinch_gap is None else pinch_gap  # frame units
    lm[4] = [tip[0] + gap, tip[1], 0.0]
    lm[12] = [tip[0] + 0.03, tip[1], 0.0]
    return lm


def hand(gesture, tip=(0.5, 0.5), gap=None):
    return DetectedHand(
        gesture=gesture, gesture_confidence=0.9, hand_type=HandType.RIGHT,
        landmarks=landmarks(tip, gap),
    )


class TestPinchTracker(unittest.TestCase):
    def test_ratio_is_relative_to_hand_size(self):
        near = landmarks(pinch_gap=0.02)
        self.assertAlmostEqual(pinch_ratio(near), 0.02 / 0.2, places=4)

    def test_hysteresis(self):
        tr = PinchTracker(close_ratio=0.30, open_ratio=0.50)
        gaps = [0.2, 0.05, 0.08, 0.09, 0.11, 0.2]  # ratio 1.0, .25, .4, .45, .55, 1.0
        states = [tr.update("R", landmarks(pinch_gap=g)) for g in gaps]
        self.assertEqual(states, [False, True, True, True, False, False])

    def test_a_brief_loss_keeps_the_pinch_state(self):
        tr = PinchTracker(grace_s=0.3)
        self.assertTrue(tr.update("R", landmarks(pinch_gap=0.05), now=0.0))
        tr.forget([], now=0.1)  # the hand drops out for one frame
        # it comes back at ratio 0.4: between close (0.3) and open (0.5), still pinching
        self.assertTrue(tr.update("R", landmarks(pinch_gap=0.08), now=0.13))

    def test_a_long_loss_forgets_the_pinch_state(self):
        tr = PinchTracker(grace_s=0.3)
        tr.update("R", landmarks(pinch_gap=0.05), now=0.0)
        tr.forget([], now=0.5)
        self.assertFalse(tr.update("R", landmarks(pinch_gap=0.08), now=0.53))  # must close again

    def test_a_returning_hand_after_a_long_gap_without_cleanup_is_not_still_pinching(self):
        # no forget() ran in between (camera frames stopped): update() itself expires the state
        tr = PinchTracker(grace_s=0.3)
        self.assertTrue(tr.update("R", landmarks(pinch_gap=0.05), now=0.0))
        self.assertFalse(tr.update("R", landmarks(pinch_gap=0.08), now=2.0))  # ratio 0.4 after 2 s

    def test_missing_landmarks_is_not_a_pinch(self):
        self.assertFalse(PinchTracker().update("R", []))


class FakeMouse:
    def __init__(self):
        self.button_down = False
        self.calls = []

    def move(self, x, y, ts=None):
        self.calls.append(("move", round(x, 2), round(y, 2)))
        return ActionResult.SUCCESS

    def press(self, lag, ts=None):
        self.calls.append(("press", lag))
        self.button_down = True
        return ActionResult.SUCCESS

    def release(self, ts=None):
        if not self.button_down:
            return ActionResult.SKIP
        self.calls.append(("release",))
        self.button_down = False
        return ActionResult.SUCCESS

    def scroll(self, n):
        self.calls.append(("scroll", n))
        return ActionResult.SUCCESS

    def debug_state(self):
        return None

    def coast(self, ts=None):
        return ActionResult.SKIP

    def reset_smoothing(self):
        pass


class TestExecutorPinch(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        patcher = mock.patch.object(ae.time, "monotonic", side_effect=lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ex = ActionExecutor()
        self.mouse = FakeMouse()
        self.ex._mouse_control = self.mouse
        self.events = []
        self.ex.set_on_action_executed(self.events.append)

    def step(self, hands, dt=1 / 30):
        self.now += dt
        return self.ex.execute(hands)

    def kinds(self):
        return [c[0] for c in self.mouse.calls]

    def test_pinch_presses_once_and_pointing_releases(self):
        self.step([hand(POINT)])
        self.step([hand(PINCH)])
        self.step([hand(PINCH)])
        self.assertEqual(self.kinds().count("press"), 1)
        actions = self.step([hand(POINT)])
        self.assertEqual(self.kinds().count("release"), 1)
        self.assertEqual(actions[0].action_type, ActionType.MOUSE_CLICK)
        self.assertEqual(self.events[-1]["label"], "Mouse click")

    def test_long_pinch_is_reported_as_a_drag(self):
        self.step([hand(PINCH)])
        for _ in range(30):
            self.step([hand(PINCH)])
        self.step([hand(POINT)])
        self.assertEqual(self.events[-1]["label"], "Mouse drag")

    def test_press_uses_the_configured_lag(self):
        self.step([hand(PINCH)])
        self.assertIn(("press", 0.15), self.mouse.calls)

    def test_brief_hand_loss_keeps_the_button_down(self):
        self.step([hand(PINCH)])
        self.step([], dt=0.1)
        self.assertTrue(self.mouse.button_down)

    def _left_peace(self):
        return DetectedHand(
            gesture=PEACE, gesture_confidence=0.9, hand_type=HandType.LEFT, landmarks=landmarks((0.2, 0.5)),
        )

    def test_brief_loss_of_the_pinching_hand_holds_the_button_while_another_hand_is_visible(self):
        self.step([hand(PINCH), self._left_peace()])
        self.step([self._left_peace()], dt=0.05)  # only the right (pinching) hand vanished
        self.assertTrue(self.mouse.button_down)
        self.assertEqual(self.kinds().count("release"), 0)

    def test_the_pinching_hand_lost_for_good_releases_even_with_another_hand_visible(self):
        self.step([hand(PINCH), self._left_peace()])
        self.step([self._left_peace()], dt=0.5)
        self.assertFalse(self.mouse.button_down)

    def test_an_opened_pinching_hand_releases_at_once_even_with_another_hand_visible(self):
        self.step([hand(PINCH), self._left_peace()])
        self.step([hand(POINT), self._left_peace()], dt=0.03)  # right hand still there, fingers parted
        self.assertFalse(self.mouse.button_down)

    def test_lost_hand_releases_after_grace(self):
        self.step([hand(PINCH)])
        self.step([], dt=0.5)
        self.assertFalse(self.mouse.button_down)

    def test_disabling_the_pointer_releases(self):
        self.step([hand(PINCH)])
        self.ex.disable_mouse_control()
        self.assertFalse(self.mouse.button_down)

    def test_losing_engagement_releases(self):
        from cammy.common.engage import EngageGate
        gate = EngageGate()
        gate.engaged = True
        ex = ActionExecutor(engage_gate=gate)
        ex._mouse_control = self.mouse
        ex.execute([hand(PINCH)])
        self.assertTrue(self.mouse.button_down)
        gate.engaged = False
        ex.execute([hand(PINCH)])
        self.assertFalse(self.mouse.button_down)

    def test_pinch_follows_the_fingertip_while_held(self):
        self.step([hand(PINCH, tip=(0.4, 0.5))])
        self.step([hand(PINCH, tip=(0.6, 0.5))])
        moves = [c for c in self.mouse.calls if c[0] == "move"]
        self.assertEqual(moves[-1][1], 0.6)


class TestScroll(unittest.TestCase):
    def setUp(self):
        self.ex = ActionExecutor(scroll_gain=100.0)
        self.mouse = FakeMouse()
        self.ex._mouse_control = self.mouse

    def peace(self, y):
        return hand(PEACE, tip=(0.5, y))

    def test_moving_up_scrolls_up_and_down_scrolls_down(self):
        for y in (0.60, 0.55, 0.50):
            self.ex.execute([self.peace(y)])
        up = sum(c[1] for c in self.mouse.calls if c[0] == "scroll")
        self.assertGreater(up, 0)
        self.mouse.calls.clear()
        for y in (0.50, 0.55, 0.60):
            self.ex.execute([self.peace(y)])
        down = sum(c[1] for c in self.mouse.calls if c[0] == "scroll")
        self.assertLess(down, 0)

    def test_slow_steady_movement_still_scrolls(self):
        # 0.001 per frame is below the per-frame dead zone, but 300 frames are 30% of the frame
        for i in range(301):
            self.ex.execute([self.peace(0.8 - 0.001 * i)])
        up = sum(c[1] for c in self.mouse.calls if c[0] == "scroll")
        self.assertGreater(up, 0)

    def test_jitter_does_not_scroll(self):
        for y in (0.5, 0.5008, 0.4995, 0.5004):
            self.ex.execute([self.peace(y)])
        self.assertEqual([c for c in self.mouse.calls if c[0] == "scroll"], [])

    def test_reference_resets_when_the_gesture_ends(self):
        self.ex.execute([self.peace(0.9)])
        self.ex.execute([hand(POINT)])
        self.ex.execute([self.peace(0.1)])  # a fresh start, not a 0.8 jump
        self.assertEqual([c for c in self.mouse.calls if c[0] == "scroll"], [])

    def test_disabled_scroll_gesture_keeps_its_mapped_action(self):
        ex = ActionExecutor(mapper=ActionMapper(mapping={GestureType.PEACE: "media_next"}), scroll_gesture=None)
        ex._mouse_control = FakeMouse()
        with mock.patch.object(ex, "_execute_action") as run_action:
            ex.execute([self.peace(0.5)])
        run_action.assert_called_once()


class TestMouseControlPress(unittest.TestCase):
    def _action(self):
        action = MouseControlAction(margin=0.0, lookahead_ms=0.0)
        self.log = []

        class FakePyautogui:
            def moveTo(s, x, y, duration=0):
                self.log.append(("move", x, y))

            def mouseDown(s):
                self.log.append(("down",))

            def mouseUp(s):
                self.log.append(("up",))

            def scroll(s, n):
                self.log.append(("scroll", n))

        action._hypr = None
        action._pyautogui = FakePyautogui()
        action._screen_size = (1000, 1000)
        return action

    def test_press_goes_back_to_where_the_cursor_was(self):
        action = self._action()
        for i in range(10):  # finger glides right: mirrored x falls from 0.8
            action.move(0.2 + 0.02 * i, 0.5, timestamp=i / 30)
        now = 9 / 30
        action.press(lag_s=0.15, timestamp=now)
        press_moves = [e for e in self.log if e[0] in ("move", "down")]
        self.assertEqual(press_moves[-1], ("down",))
        x_before = press_moves[-2][1]
        x_now = [e for e in self.log if e[0] == "move"][-3][1]
        self.assertNotEqual(x_before, x_now)  # not at the latest position
        self.assertTrue(action.button_down)

    def test_cursor_holds_still_while_the_press_settles(self):
        action = self._action()
        for i in range(5):
            action.move(0.5, 0.5, timestamp=i / 30)
        action.press(lag_s=0.0, timestamp=4 / 30)
        start = action._press_pos
        for i in range(5, 9):  # fingertip drifts during the pinch closing
            action.move(0.5, 0.5 + 0.01 * (i - 4), timestamp=i / 30)
        self.assertEqual(action._cursor, (int(start[0]), int(start[1])))

    def test_a_late_first_frame_after_the_press_does_not_drag(self):
        # at 5 fps (or after a stall) the first frame comes later than the settle period: the
        # lag-compensated press rewound the cursor, and it must not jump back to the finger
        action = self._action()
        for i in range(12):  # the finger glides: the press rewinds to an earlier position
            action.move(0.2 + 0.01 * i, 0.5, timestamp=i / 30)
        action.press(lag_s=0.15, timestamp=11 / 30)
        pressed_at = action._cursor
        action.move(0.2 + 0.01 * 18, 0.5, timestamp=11 / 30 + 0.2)  # next frame, 200 ms later
        self.assertEqual(action._cursor, pressed_at)

    def test_drag_is_relative_and_does_not_jump_after_settling(self):
        action = self._action()
        for i in range(5):
            action.move(0.5, 0.5, timestamp=i / 30)
        action.press(lag_s=0.0, timestamp=4 / 30)
        t = 4 / 30 + 0.3  # settled
        action.move(0.5, 0.52, timestamp=t - 1 / 30)
        before = action._cursor
        action.move(0.5, 0.52, timestamp=t)
        self.assertLessEqual(abs(action._cursor[1] - before[1]), 3)  # no jump
        for k in range(1, 13):  # a steady sweep down at 30 fps
            action.move(0.5, 0.52 + 0.01 * k, timestamp=t + k / 30)
        self.assertGreater(action._cursor[1], before[1] + 50)  # moves with the finger

    def test_offset_fades_after_release(self):
        action = self._action()
        for i in range(5):
            action.move(0.5, 0.5, timestamp=i / 30)
        action.press(lag_s=0.0, timestamp=4 / 30)
        action.move(0.5, 0.5, timestamp=0.3)
        action.move(0.5, 0.6, timestamp=0.4)  # dragged down
        action.release(timestamp=0.4)
        t = 0.4
        for _ in range(60):
            t += 1 / 30
            action.move(0.5, 0.6, timestamp=t)
        self.assertEqual(action._offset, (0.0, 0.0))
        self.assertAlmostEqual(action._cursor[1], 600, delta=3)

    def test_release_without_press_is_a_noop(self):
        self.assertEqual(self._action().release(), ActionResult.SKIP)

    def test_scroll_zero_is_skipped(self):
        self.assertEqual(self._action().scroll(0), ActionResult.SKIP)


class TestPipelinePinch(unittest.TestCase):
    def test_pinch_overrides_unknown_and_pointing_but_not_fist(self):
        from cammy.common.metrics import SystemMetrics
        from cammy.hand_pipeline import HandPipeline, GestureStabilizer

        def pipeline(raw):
            class Det:
                def detect(self, frame):
                    return [{"landmarks": landmarks(pinch_gap=0.02), "hand_type": HandType.RIGHT, "confidence": 1.0}]

            class Cls:
                def classify(self, lm, ht):
                    return raw, 0.3 if raw == GestureType.UNKNOWN else 0.9

            p = HandPipeline.__new__(HandPipeline)
            p._detector, p._classifier = Det(), Cls()
            p._stabilizer, p._pinch = GestureStabilizer(), PinchTracker()
            p._tracker = HandTracker()
            p._held_conf = {}

            p.learned = LearnedGestures(Path('/nonexistent/samples.json'))
            p._max_hands, p._min_confidence = 2, 0.8
            p._metrics = SystemMetrics()
            return p

        for raw in (GestureType.UNKNOWN, GestureType.POINTING):
            hands = pipeline(raw).process(None)
            self.assertEqual([h.gesture for h in hands], [GestureType.OK_SIGN], raw)
        hands = pipeline(GestureType.FIST).process(None)
        self.assertEqual([h.gesture for h in hands], [GestureType.FIST])

    def test_a_taught_neutral_pose_is_not_turned_into_a_pinch(self):
        from cammy.common.metrics import SystemMetrics
        from cammy.hand_pipeline import HandPipeline, GestureStabilizer

        class Det:
            def detect(self, frame):  # fingers touching: the tracker says pinch
                return [{"landmarks": landmarks(pinch_gap=0.02), "hand_type": HandType.RIGHT, "confidence": 1.0}]

        class Cls:
            def classify(self, lm, ht):
                return GestureType.NONE, 0.95  # the user taught this relaxed pose as "no gesture"

        p = HandPipeline.__new__(HandPipeline)
        p._detector, p._classifier = Det(), Cls()
        p._stabilizer, p._pinch = GestureStabilizer(), PinchTracker()
        p._tracker = HandTracker()
        p._held_conf = {}
        p.learned = LearnedGestures(Path('/nonexistent/samples.json'))
        p._max_hands, p._min_confidence = 2, 0.8
        p._metrics = SystemMetrics()
        for _ in range(4):
            self.assertEqual(p.process(None), [])

    def test_raw_ok_sign_does_not_bypass_the_pinch_tracker(self):
        from cammy.common.metrics import SystemMetrics
        from cammy.hand_pipeline import HandPipeline, GestureStabilizer

        class Det:
            def detect(self, frame):  # fingers clearly apart: ratio far above the release threshold
                return [{"landmarks": landmarks(pinch_gap=0.3), "hand_type": HandType.RIGHT, "confidence": 1.0}]

        class Cls:
            def classify(self, lm, ht):
                return GestureType.OK_SIGN, 0.9  # the classifier's fixed distance says OK

        p = HandPipeline.__new__(HandPipeline)
        p._detector, p._classifier = Det(), Cls()
        p._stabilizer, p._pinch = GestureStabilizer(), PinchTracker()
        p._tracker = HandTracker()
        p._held_conf = {}

        p.learned = LearnedGestures(Path('/nonexistent/samples.json'))
        p._max_hands, p._min_confidence = 2, 0.8
        p._metrics = SystemMetrics()
        for _ in range(5):
            self.assertEqual(p.process(None), [])



class TestReviewFixes(unittest.TestCase):
    def test_release_failure_keeps_the_button_state_for_a_retry(self):
        action = MouseControlAction(margin=0.0)
        action._pyautogui = None
        calls = []

        class Hypr:
            size = (100, 100)
            outcomes = [False, True]

            def refresh(self, *a, **k):
                return False

            def button(self, down):
                calls.append(down)
                return True if down else Hypr.outcomes.pop(0)

            def move_to(self, x, y):
                return True

        action._hypr = Hypr()
        action.button_down = True
        self.assertEqual(action.release(), ActionResult.FAILURE)
        self.assertTrue(action.button_down)
        self.assertEqual(action.release(), ActionResult.SUCCESS)
        self.assertFalse(action.button_down)

    def test_disable_releases_a_held_button_and_blocks_the_pointer(self):
        ex = ActionExecutor()
        ex._mouse_control = mock.Mock()
        ex.disable()
        ex._mouse_control.release.assert_called()
        self.assertFalse(ex._pointer_active)

    def test_two_stationary_scroll_hands_do_not_scroll(self):
        ex = ActionExecutor(scroll_gesture=GestureType.PEACE)
        ex._mouse_control = mock.Mock(button_down=False)

        def peace(y, conf):
            lm = [[0.5, y, 0.0] for _ in range(21)]
            return DetectedHand(gesture=GestureType.PEACE, gesture_confidence=conf, hand_type=HandType.RIGHT, landmarks=lm)

        for _ in range(5):
            ex.execute([peace(0.3, 0.9), peace(0.7, 0.8)])
        ex._mouse_control.scroll.assert_not_called()  # each frame compared a hand with itself

    def test_scrolling_follows_the_same_hand_when_a_second_appears(self):
        ex = ActionExecutor(scroll_gesture=GestureType.PEACE, scroll_gain=30.0)
        ex._mouse_control = mock.Mock(button_down=False)

        def peace(y, conf):
            lm = [[0.5, y, 0.0] for _ in range(21)]
            return DetectedHand(gesture=GestureType.PEACE, gesture_confidence=conf, hand_type=HandType.RIGHT, landmarks=lm)

        ex.execute([peace(0.50, 0.9)])
        ex.execute([peace(0.45, 0.9), peace(0.90, 0.95)])  # a more confident second hand far away
        steps = [c.args[0] for c in ex._mouse_control.scroll.call_args_list]
        self.assertEqual(steps, [1])  # 0.05 up = 1.5 steps from the first hand only

    def test_press_is_aborted_when_the_cursor_cannot_be_moved(self):
        action = MouseControlAction(margin=0.0)
        action._pyautogui = None
        pressed = []

        class Hypr:
            size = (100, 100)
            region_generation = 0

            def refresh(self, *a, **k):
                return False

            def move_to(self, x, y):
                return False  # compositor IPC failed

            def button(self, down):
                pressed.append(down)
                return True

        action._hypr = Hypr()
        action._history.append((0.0, 40, 40))
        self.assertEqual(action.press(0.0, timestamp=0.1), ActionResult.FAILURE)
        self.assertEqual(pressed, [])  # no button event at the wrong place
        self.assertFalse(action.button_down)

    def test_no_frames_still_release_a_held_button(self):
        from types import SimpleNamespace
        from cammy.main import CammyApp

        ex = ActionExecutor()
        ex._mouse_control = mock.Mock(button_down=True)
        ex._last_pinch_time = 0.0  # the hand was last seen long ago
        app = CammyApp.__new__(CammyApp)
        app._action_executor = ex
        app._config = SimpleNamespace(action=SimpleNamespace(enabled=True))
        app._idle_tick()  # what the hand loop does when the camera delivers nothing
        ex._mouse_control.release.assert_called()

    def test_shutdown_releases_the_button(self):
        ex = ActionExecutor()
        ex._mouse_control = mock.Mock()
        ex.shutdown()
        ex._mouse_control.release.assert_called()

    def test_scroll_reference_is_reset_when_the_hand_disappears(self):
        ex = ActionExecutor(scroll_gesture=GestureType.PEACE)
        ex._scroll_last_y, ex._scroll_acc = 0.9, 0.4
        ex._mouse_control = mock.Mock(button_down=False)
        ex.execute([])
        self.assertIsNone(ex._scroll_last_y)
        self.assertEqual(ex._scroll_acc, 0.0)

if __name__ == "__main__":
    unittest.main()
