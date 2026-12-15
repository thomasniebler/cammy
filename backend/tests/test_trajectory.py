"""Tests for the fingertip trajectory tracker."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.common.trajectory import FingerTracker


def moving(tr, frames, x0=0.2, vx=0.6, y=0.5, start=0):
    """Feed a finger moving right at vx frame units/s; returns last position."""
    pos = None
    for i in range(start, start + frames):
        t = i / 30
        pos = tr.update(x0 + vx * t, y, t)
    return pos


class TestFingerTracker(unittest.TestCase):
    def test_first_sample_passes_through(self):
        tr = FingerTracker()
        self.assertEqual(tr.update(0.4, 0.6, 0.0), (0.4, 0.6))
        self.assertTrue(tr.active)

    def test_a_fast_consistent_sweep_is_followed(self):
        tr = FingerTracker()
        for i in range(10):
            tr.update(0.1, 0.5, i / 30)  # resting
        t, xs = 10 / 30, []
        for i in range(1, 11):  # then 0.08 per frame: farther than the gate on every frame
            xs.append(tr.update(0.1 + 0.08 * i, 0.5, t + i / 30)[0])
        self.assertGreater(xs[-1], 0.7)  # it caught up (the old tracker stayed at 0.1)
        self.assertGreater(xs[3], 0.1)  # and did not wait for the end of the sweep

    def test_alternating_glitches_are_still_rejected(self):
        tr = FingerTracker()
        for i in range(10):
            tr.update(0.5, 0.5, i / 30)
        for i in range(10, 16):
            x = 0.9 if i % 2 == 0 else 0.1  # wild, different places each frame
            self.assertAlmostEqual(tr.update(x, 0.5, i / 30)[0], 0.5, delta=0.02)

    def test_single_glitch_is_ignored(self):
        tr = FingerTracker()
        moving(tr, 20, vx=0.0)
        x, y = tr.update(0.9, 0.1, 20 / 30)
        self.assertAlmostEqual(x, 0.2, delta=0.01)
        self.assertAlmostEqual(y, 0.5, delta=0.01)

    def test_persistent_jump_is_accepted_after_a_few_frames(self):
        tr = FingerTracker(gate_frames=3)
        moving(tr, 20, vx=0.0)
        pos = None
        for i in range(20, 24):
            pos = tr.update(0.8, 0.5, i / 30)
        self.assertAlmostEqual(pos[0], 0.8, delta=0.02)

    def test_constant_velocity_has_no_lag(self):
        tr = FingerTracker()
        pos = moving(tr, 40, vx=0.6)
        truth = 0.2 + 0.6 * 39 / 30
        self.assertAlmostEqual(pos[0], truth, delta=0.01)

    def test_coast_keeps_moving_then_fades(self):
        tr = FingerTracker()
        moving(tr, 40, vx=0.8)
        start = tr.position[0]
        positions = [tr.coast((40 + i) / 30)[0] for i in range(12)]
        self.assertGreater(positions[0], start)
        steps = [b - a for a, b in zip(positions, positions[1:])]
        self.assertTrue(all(s >= 0 for s in steps))
        self.assertLess(steps[-1], steps[0])  # velocity fades

    def test_long_loss_starts_a_new_track(self):
        tr = FingerTracker()
        moving(tr, 20)
        self.assertEqual(tr.update(0.9, 0.9, 5.0), (0.9, 0.9))

    def test_lookahead_is_off_at_rest_and_ahead_in_motion(self):
        rest = FingerTracker()
        moving(rest, 60, vx=0.0)
        self.assertEqual(rest.predicted(0.05), rest.position)
        fast = FingerTracker()
        moving(fast, 40, vx=1.5)
        self.assertGreater(fast.predicted(0.05)[0], fast.position[0])

    def test_reset(self):
        tr = FingerTracker()
        moving(tr, 5)
        tr.reset()
        self.assertFalse(tr.active)
        self.assertIsNone(tr.position)
        self.assertIsNone(tr.coast(1.0))


if __name__ == "__main__":
    unittest.main()


class TestSessionRecorder(unittest.TestCase):
    def test_only_records_near_hands_and_respects_cap(self):
        import tempfile
        import numpy as np
        from cammy.common.recorder import SessionRecorder

        with tempfile.TemporaryDirectory() as d:
            rec = SessionRecorder(f"{d}/run.csv", fps=10.0, max_seconds=2.0)  # cap: 20 frames
            img = np.zeros((48, 64, 3), np.uint8)
            for i in range(50):                       # 5 s without a hand: nothing written
                rec.write_frame(img, i / 10)
            self.assertEqual(rec._frame_no, 0)
            for i in range(50, 100):                  # hand present: capped at 20
                rec.write_frame(img, i / 10, "pointing", (0.5, 0.5))
            self.assertEqual(rec._frame_no, 20)
            rec.close()
            rows = Path(f"{d}/run.frames.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 21)           # header + 20
            self.assertTrue(Path(f"{d}/run.mp4").exists())




class TestRecorderReusedPath(unittest.TestCase):
    def test_restarting_on_the_same_path_replaces_the_csv_with_the_video(self):
        import tempfile
        import numpy as np
        from cammy.common.recorder import SessionRecorder

        with tempfile.TemporaryDirectory() as d:
            img = np.zeros((48, 64, 3), np.uint8)
            for _ in range(2):
                rec = SessionRecorder(f"{d}/run.csv", fps=10.0, max_seconds=2.0)
                for i in range(5):
                    rec.write_frame(img, i / 10, "pointing", (0.5, 0.5))
                rec.close()
            rows = Path(f"{d}/run.frames.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 6)  # one header, frames 0-4 of the last session only
            self.assertEqual([r.split(",")[0] for r in rows[1:]], ["0", "1", "2", "3", "4"])

class TestDebugState(unittest.TestCase):
    def test_tracker_reports_what_it_did(self):
        tr = FingerTracker()
        tr.update(0.5, 0.5, 0.0)
        self.assertEqual(tr.last_status, "start")
        for i in range(1, 15):
            tr.update(0.5, 0.5, i / 30)
        self.assertEqual(tr.last_status, "ok")
        tr.update(0.95, 0.05, 15 / 30)
        self.assertEqual(tr.last_status, "rejected")
        tr.coast(16 / 30)
        self.assertEqual(tr.last_status, "coast")

    def test_mouse_action_debug_state_uses_camera_coordinates(self):
        from cammy.action_executor import MouseControlAction

        action = MouseControlAction(margin=0.0, lookahead_ms=0.0)
        self.assertIsNone(action.debug_state())
        action._hypr, action._screen_size = None, (1000, 1000)

        class Fake:
            def moveTo(s, x, y, duration=0):
                pass

        action._pyautogui = Fake()
        for i in range(10):
            action.move(0.3, 0.6, timestamp=i / 30)
        state = action.debug_state()
        self.assertEqual(state["raw"], [0.3, 0.6])
        self.assertAlmostEqual(state["track"][0], 0.3, delta=0.01)  # unmirrored again
        self.assertEqual(state["status"], "ok")
        self.assertFalse(state["button"])
        action.coast(timestamp=10 / 30)
        self.assertIsNone(action.debug_state()["raw"])  # nothing was measured
