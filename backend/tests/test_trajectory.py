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


