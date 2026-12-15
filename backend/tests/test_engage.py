"""Tests for the pointer engage gate and its use in ActionExecutor."""

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.common.engage import EngageGate
from cammy.common.types import DetectedHand, GestureType, HandType
from cammy.action_executor import ActionExecutor

P, F, O = GestureType.POINTING, GestureType.FIST, GestureType.OPEN_PALM


def run(gate, gesture, start, seconds, fps=30):
    """Feed one gesture for some seconds; returns the time after."""
    t = start
    for _ in range(int(seconds * fps)):
        gate.update([gesture] if gesture else [], t)
        t += 1 / fps
    return t


class TestEngageGate(unittest.TestCase):
    def test_a_late_return_of_the_gesture_starts_a_new_hold(self):
        g = EngageGate(engage_hold_s=0.5, gap_tolerance_s=0.2)
        P, F = GestureType.OPEN_PALM, GestureType.POINTING
        g.update([P], 0.0)
        g.update([P], 0.2)
        g.update([F], 0.4)  # palm gone for 0.2 s: still within tolerance
        self.assertFalse(g.update([P], 0.7))  # 0.5 s since the last palm: expired, a new hold begins
        self.assertEqual(g.progress, 0.0)
        for step in (0.8, 0.9, 1.0, 1.1):
            self.assertFalse(g.update([P], step))
        self.assertTrue(g.update([P], 1.25))

    def test_slow_processing_does_not_break_a_continuous_hold(self):
        g = EngageGate(engage_hold_s=0.5, gap_tolerance_s=0.2)
        t, engaged = 0.0, False
        for _ in range(8):  # an uninterrupted palm seen at 4 fps
            engaged = g.update([O], t) or engaged
            t += 0.25
        self.assertTrue(engaged)

    def test_slow_processing_still_releases_with_a_continuous_fist(self):
        g = EngageGate(engage_hold_s=0.0, disengage_hold_s=0.5, gap_tolerance_s=0.2, lost_timeout_s=3.0)
        g.update([O], 0.0)
        self.assertTrue(g.engaged)
        released = False
        for i in range(8):
            released = g.update([F], 1.0 + i * 0.25) or released
        self.assertTrue(released)

    def test_engages_after_hold(self):
        g = EngageGate(engage_hold_s=0.5)
        t = run(g, O, 0, 0.3)
        self.assertFalse(g.engaged)
        self.assertGreater(g.progress, 0.4)
        run(g, O, t, 0.4)
        self.assertTrue(g.engaged)

    def test_passing_palm_does_not_engage(self):
        g = EngageGate(engage_hold_s=0.5)
        t = run(g, O, 0, 0.3)
        t = run(g, P, t, 0.5)  # hand moved on
        run(g, O, t, 0.3)
        self.assertFalse(g.engaged)

    def test_flicker_during_hold_is_tolerated(self):
        g = EngageGate(engage_hold_s=0.5, gap_tolerance_s=0.2)
        t = run(g, O, 0, 0.2)
        t = run(g, P, t, 0.1)  # 3 frames of something else
        run(g, O, t, 0.4)
        self.assertTrue(g.engaged)

    def test_fist_releases(self):
        g = EngageGate(engage_hold_s=0.2, disengage_hold_s=0.3)
        t = run(g, O, 0, 0.4)
        self.assertTrue(g.engaged)
        t = run(g, P, t, 1.0)
        self.assertTrue(g.engaged)  # pointing does not release
        run(g, F, t, 0.4)
        self.assertFalse(g.engaged)

    def test_leaving_the_camera_releases_after_timeout(self):
        g = EngageGate(engage_hold_s=0.2, lost_timeout_s=3.0)
        t = run(g, O, 0, 0.4)
        t = run(g, None, t, 2.0)
        self.assertTrue(g.engaged)
        run(g, None, t, 1.5)
        self.assertFalse(g.engaged)

    def test_update_reports_state_change_once(self):
        g = EngageGate(engage_hold_s=0.1)
        changes = [g.update([O], i / 30) for i in range(10)]
        self.assertEqual(changes.count(True), 1)


def hand(gesture):
    return DetectedHand(
        gesture=gesture,
        gesture_confidence=0.9,
        hand_type=HandType.RIGHT,
        landmarks=[[0.5, 0.5, 0.0]] * 21,
    )


class TestExecutorWithGate(unittest.TestCase):
    def _executor(self, engaged):
        gate = EngageGate()
        gate.engaged = engaged
        ex = ActionExecutor(engage_gate=gate)
        ex._mouse_control = mock.Mock()
        return ex, gate

    def test_pointing_ignored_while_idle(self):
        ex, _ = self._executor(False)
        ex.execute([hand(P)])
        ex._mouse_control.move.assert_not_called()

    def test_pointing_moves_cursor_while_engaged(self):
        ex, _ = self._executor(True)
        ex.execute([hand(P)])
        ex._mouse_control.move.assert_called_once()

    def test_click_needs_engagement(self):
        ex, _ = self._executor(False)
        ex.execute([hand(GestureType.OK_SIGN)])
        ex._mouse_control.click.assert_not_called()

    def test_reserved_gestures_do_not_trigger_mapped_actions(self):
        ex, _ = self._executor(True)
        with mock.patch.object(ex, "_execute_action") as run_action:
            ex.execute([hand(O)])
            ex.execute([hand(F)])
        run_action.assert_not_called()

    def test_without_gate_behaviour_is_unchanged(self):
        ex = ActionExecutor()
        ex._mouse_control = mock.Mock()
        ex.execute([hand(P)])
        ex._mouse_control.move.assert_called_once()
        self.assertTrue(ex.engaged)

    def test_state_changes_are_broadcast(self):
        ex, gate = self._executor(False)
        gate._engage_hold_s = 0.0
        events = []
        ex.set_on_action_executed(events.append)
        ex.execute([hand(O)])
        self.assertIn({"type": "pointer_state", "engaged": True, "progress": 0.0}, events)

    def test_a_cancelled_hold_is_broadcast_as_zero_progress(self):
        ex, gate = self._executor(False)
        ex._mouse_control.debug_state.return_value = None
        events = []
        ex.set_on_action_executed(events.append)
        now = [100.0]
        with mock.patch("time.monotonic", lambda: now[0]):
            ex.execute([hand(O)])  # hold starts
            now[0] += 0.1
            ex.execute([hand(O)])  # progress > 0 is shown
            now[0] += 0.5
            ex.execute([hand(P)])  # hold abandoned: gap exceeded
        states = [e for e in events if e["type"] == "pointer_state"]
        self.assertEqual(states[-1], {"type": "pointer_state", "engaged": False, "progress": 0.0})

    def test_state_is_repeated_so_a_new_ui_catches_up(self):
        ex, gate = self._executor(True)
        ex._mouse_control.debug_state.return_value = None
        events = []
        ex.set_on_action_executed(events.append)
        now = [100.0]
        with mock.patch("time.monotonic", lambda: now[0]):
            ex.execute([hand(P)])
            n = len([e for e in events if e["type"] == "pointer_state"])
            now[0] += 0.3
            ex.execute([hand(P)])  # too soon: no repeat
            self.assertEqual(len([e for e in events if e["type"] == "pointer_state"]), n)
            now[0] += 1.0
            ex.execute([hand(P)])
        states = [e for e in events if e["type"] == "pointer_state"]
        self.assertEqual(len(states), n + 1)
        self.assertTrue(states[-1]["engaged"])

    def test_releasing_resets_the_tracker(self):
        ex, gate = self._executor(True)
        gate._disengage_hold_s = 0.0
        ex.execute([hand(F)])
        ex._mouse_control.reset_smoothing.assert_called()


if __name__ == "__main__":
    unittest.main()


class TestResetIsSynchronised(unittest.TestCase):
    def test_reset_cannot_interleave_with_an_update(self):
        import threading

        gate = EngageGate()
        gate.update([GestureType.OPEN_PALM], 0.0)  # a hold is running
        inside = threading.Event()
        proceed = threading.Event()
        errors = []

        class Slow(float):
            """A timestamp that pauses the update half way, like a preempted thread."""

            def __sub__(self, other):
                inside.set()
                proceed.wait(2.0)
                return float.__sub__(self, other)

            def __rsub__(self, other):
                inside.set()
                proceed.wait(2.0)
                return float.__rsub__(self, other)

        def run():
            try:
                gate.update([GestureType.OPEN_PALM], Slow(0.2))
            except Exception as e:  # TypeError when reset() cleared _hold_start in between
                errors.append(e)

        worker = threading.Thread(target=run)
        worker.start()
        inside.wait(2.0)
        resetter = threading.Thread(target=gate.reset)
        resetter.start()  # must wait for the update to finish
        time.sleep(0.1)
        proceed.set()
        worker.join(2.0)
        resetter.join(2.0)
        self.assertEqual(errors, [])
        self.assertFalse(gate.engaged)
        self.assertEqual(gate.progress, 0.0)
