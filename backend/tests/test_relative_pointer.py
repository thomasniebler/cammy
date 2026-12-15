"""Tests for the relative (touchpad-like) pointer mode."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.action_executor import MouseControlAction


def make(start=(500, 500), **kw):
    kw.setdefault("margin", 0.0)
    kw.setdefault("lookahead_ms", 0.0)
    action = MouseControlAction(mode="relative", **kw)
    log = []

    class Fake:
        def moveTo(s, x, y, duration=0):
            log.append((x, y))

        def position(s):
            return start

        def mouseDown(s):
            pass

        def mouseUp(s):
            pass

    action._hypr = None
    action._pyautogui = Fake()
    action._screen_size = (1000, 1000)
    return action, log


def sweep(action, x0, x1, frames, y=0.5, t0=0.0, fps=30):
    """Move the (camera) finger from x0 to x1 evenly; returns the end time."""
    t = t0
    for i in range(frames + 1):
        t = t0 + i / fps
        action.move(x0 + (x1 - x0) * i / frames, y, timestamp=t)
    return t


class TestRelativeMode(unittest.TestCase):
    def test_first_sample_does_not_move_the_cursor(self):
        action, log = make()
        action.move(0.5, 0.5, timestamp=0.0)
        self.assertEqual(log, [])

    def test_cursor_moves_by_the_finger_delta_from_where_it_was(self):
        action, log = make(start=(500, 500), gain_min=1.0, gain_max=1.0)
        # camera x falls 0.5 -> 0.4 (mirrored: finger goes right) = +0.1 of the frame
        sweep(action, 0.5, 0.4, 10)
        self.assertGreater(log[-1][0], 500)
        self.assertAlmostEqual(log[-1][0], 600, delta=12)  # about 0.1 * 1000 px
        self.assertAlmostEqual(log[-1][1], 500, delta=3)

    def test_fast_movement_is_amplified_slow_is_damped(self):
        slow, slow_log = make(gain_min=0.5, gain_max=3.0)
        sweep(slow, 0.5, 0.45, 30)  # 0.05 over 1 s: very slow
        fast, fast_log = make(gain_min=0.5, gain_max=3.0)
        sweep(fast, 0.5, 0.35, 5)  # 0.15 over 0.17 s: fast
        slow_px = slow_log[-1][0] - 500
        fast_px = fast_log[-1][0] - 500
        self.assertLess(slow_px, 0.05 * 1000)  # damped below 1:1
        self.assertGreater(fast_px, 0.15 * 1000)  # amplified above 1:1

    def test_lifting_the_hand_keeps_the_cursor(self):
        """After a pointer loss, re-acquiring does not jump to the finger's place."""
        action, log = make(start=(500, 500), gain_min=1.0, gain_max=1.0)
        end = sweep(action, 0.5, 0.4, 10)
        before = log[-1]
        action.reset_smoothing()  # the hand left (pointer lost past the grace time)
        action._pyautogui.position = lambda: before  # the real cursor is where we left it
        action.move(0.9, 0.1, timestamp=end + 2.0)  # hand comes back somewhere else
        self.assertEqual(log[-1], before)  # nothing moved
        action.move(0.89, 0.1, timestamp=end + 2.0 + 1 / 30)
        self.assertLess(abs(log[-1][0] - before[0]), 40)  # continues from there

    def test_a_long_gap_between_samples_is_a_reacquisition_not_motion(self):
        # frames stop for 0.6 s (the tracker starts a new track), the hand is repositioned
        action, log = make(start=(500, 500), gain_min=1.0, gain_max=1.0)
        action.move(0.5, 0.5, timestamp=0.0)
        action.move(0.5, 0.5, timestamp=1 / 30)
        action.coast(timestamp=0.1)
        n = len(log)
        action.move(0.2, 0.5, timestamp=0.7)  # 0.3 of the frame away: must not become cursor motion
        self.assertEqual(len(log), n)
        action.move(0.19, 0.5, timestamp=0.7 + 1 / 30)
        self.assertLess(abs(log[-1][0] - 500), 40)

    def test_reacquisition_rereads_the_real_cursor(self):
        action, log = make(start=(100, 100), gain_min=1.0, gain_max=1.0)
        action.move(0.5, 0.5, timestamp=0.0)
        action.reset_smoothing()
        action._pyautogui.position = lambda: (800, 700)  # the user moved the mouse
        action.move(0.5, 0.5, timestamp=1.0)
        action.move(0.49, 0.5, timestamp=1.0 + 1 / 30)
        self.assertGreater(log[-1][0], 800)
        self.assertAlmostEqual(log[-1][1], 700, delta=3)

    def test_a_press_in_the_acquiring_frame_lands_on_the_real_cursor(self):
        action, log = make(start=(321, 654))
        action.move(0.5, 0.5, timestamp=5.0)  # acquire
        action.press(0.15, timestamp=5.0)  # pinch in the same frame
        self.assertEqual(log, [(321, 654)])  # pressed (re-placed) where the physical cursor is

    def test_the_held_position_during_settle_is_in_the_history(self):
        action, log = make(start=(500, 500), gain_min=1.0, gain_max=1.0)
        end = sweep(action, 0.5, 0.4, 10)  # the finger travels while the pinch closes
        moved_to = action._cursor
        action.press(0.15, timestamp=end)  # rolled back to where the cursor was 150 ms ago
        held = tuple(int(v) for v in action._press_pos)
        self.assertNotEqual(held, moved_to)
        for i in range(1, 5):  # the finger keeps drifting while the press settles
            action.move(0.4 - 0.01 * i, 0.5, timestamp=end + i * 0.03)
        action.release(timestamp=end + 0.15)
        # a second pinch shortly after: 150 ms back falls in the held period, not before the rollback
        self.assertEqual(action._position_at(end + 0.2 - 0.15), held)

    def test_clamped_to_the_screen(self):
        action, log = make(start=(990, 500), gain_min=1.0, gain_max=1.0)
        sweep(action, 0.5, 0.0, 15)
        self.assertEqual(log[-1][0], 999)

    def test_margin_scales_the_range(self):
        wide, wide_log = make(margin=0.0, gain_min=1.0, gain_max=1.0)
        sweep(wide, 0.5, 0.4, 10)
        tight, tight_log = make(margin=0.25, gain_min=1.0, gain_max=1.0)  # span 0.5
        sweep(tight, 0.5, 0.4, 10)
        self.assertGreater(tight_log[-1][0] - 500, 1.6 * (wide_log[-1][0] - 500))

    def test_press_is_still_lag_compensated_and_drag_follows(self):
        action, log = make(start=(500, 500), gain_min=1.0, gain_max=1.0)
        end = sweep(action, 0.5, 0.45, 10)
        action.press(lag_s=0.15, timestamp=end)
        held = action._cursor
        action.move(0.45, 0.5, timestamp=end + 0.05)  # still settling: no movement
        self.assertEqual(action._cursor, held)
        t = end + 0.3
        action.move(0.45, 0.5, timestamp=t)
        for k in range(1, 11):
            action.move(0.45 - 0.01 * k, 0.5, timestamp=t + k / 30)
        self.assertGreater(action._cursor[0], held[0] + 60)

    def test_absolute_mode_is_unchanged(self):
        action = MouseControlAction(margin=0.0, lookahead_ms=0.0)  # default: absolute
        log = []

        class Fake:
            def moveTo(s, x, y, duration=0):
                log.append((x, y))

        action._hypr, action._pyautogui, action._screen_size = None, Fake(), (1000, 1000)
        action.move(0.25, 0.5, timestamp=0.0)
        self.assertEqual(log, [(750, 500)])


if __name__ == "__main__":
    unittest.main()
