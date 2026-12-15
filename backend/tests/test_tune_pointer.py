"""Tests for the pointer replay/tuning tool."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.tools import tune_pointer as tp

FIXTURE = str(Path(__file__).parent / "fixtures" / "pointer_sample.csv")


class TestLoading(unittest.TestCase):
    def test_load_skips_header_and_reads_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r.csv"
            f.write_text("t,x,y\n1.0,0.5,0.5\n1.1,,\n1.2,0.6,0.5\nbad line\n")
            self.assertEqual(
                tp.load_samples(str(f)), [(1.0, 0.5, 0.5), (1.1, None, None), (1.2, 0.6, 0.5)]
            )

    def test_runs_split_at_dropouts_and_long_gaps(self):
        s = [(i / 30, 0.5, 0.5) for i in range(20)]
        s += [(20 / 30, None, None)]
        s += [(2.0 + i / 30, 0.5, 0.5) for i in range(20)]  # after a 1.3 s silence
        runs = tp.clean_runs(s)
        self.assertEqual([len(r) for r in runs], [20, 20])

    def test_short_runs_are_dropped(self):
        s = [(i / 30, 0.5, 0.5) for i in range(3)]
        self.assertEqual(tp.clean_runs(s), [])

    def test_two_hands_in_one_frame_keep_the_one_near_the_previous_sample(self):
        s = []
        for i in range(20):
            t = i / 30
            s.append((t, 0.30 + 0.001 * i, 0.4))  # hand A
            s.append((t, 0.60, 0.4))              # hand B, same timestamp
        runs = tp.clean_runs(s)
        self.assertEqual(len(runs), 1)
        self.assertTrue(all(x < 0.4 for _, x, _ in runs[0][1:]))
        self.assertEqual(len(runs[0]), 20)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.runs = tp.clean_runs(tp.load_samples(FIXTURE))

    def test_fixture_is_a_real_run(self):
        self.assertEqual(len(self.runs), 1)
        self.assertGreater(len(self.runs[0]), 100)

    def test_reference_has_no_lag_or_jitter_on_a_clean_ramp(self):
        run = [(i / 30, 0.2 + 0.01 * i, 0.5) for i in range(40)]
        ref = tp.reference(run)
        for (t, x, y), (_, rx, ry) in zip(run[5:-5], ref[5:-5]):
            self.assertAlmostEqual(x, rx, delta=0.002)

    def test_evaluate_returns_finite_scores(self):
        score = tp.evaluate(self.runs, tp.defaults())
        self.assertTrue(math.isfinite(score.rest) and math.isfinite(score.motion))
        self.assertGreater(score.frames, 100)

    def test_heavier_smoothing_lowers_rest_error_on_noisy_data(self):
        import random

        rnd = random.Random(1)
        run = [(i / 30, 0.5 + rnd.gauss(0, 0.005), 0.5 + rnd.gauss(0, 0.005)) for i in range(200)]
        loose = tp.evaluate([run], {**tp.defaults(), "accel_rest": 20.0})
        tight = tp.evaluate([run], {**tp.defaults(), "accel_rest": 0.2})
        self.assertLess(tight.rest, loose.rest)

    def test_tune_never_returns_worse_than_the_defaults(self):
        base = tp.evaluate(self.runs, tp.defaults())
        params, best = tp.tune(self.runs, trials=25)
        self.assertLessEqual(best.cost(), base.cost() + 1e-9)
        self.assertEqual(set(params), set(tp.SEARCH_SPACE))


class TestRejectionCount(unittest.TestCase):
    def test_accepted_samples_are_not_counted_even_with_strong_smoothing(self):
        # 300 samples at 60 Hz stepping between x=0.50 and x=0.54: the gate accepts all of them,
        # but heavy smoothing leaves the filtered position far from each measurement
        run = [(i / 60, 0.50 if (i // 15) % 2 == 0 else 0.54, 0.5) for i in range(300)]
        params = dict(tp.defaults(), meas_noise=0.012, accel_rest=0.1)
        score = tp.evaluate([run], params)
        self.assertEqual(score.rejected, 0.0)

    def test_real_gate_rejections_are_counted(self):
        run = [(i / 60, 0.5, 0.5) for i in range(100)]
        run[50] = (50 / 60, 0.95, 0.5)  # a one-frame glitch the gate throws away
        score = tp.evaluate([run], tp.defaults())
        self.assertAlmostEqual(score.rejected, 1 / 100)


class TestCli(unittest.TestCase):
    def test_a_motionless_recording_has_zero_baseline_cost(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "still.csv"
            f.write_text("\n".join(f"{i / 30},0.5,0.5" for i in range(150)))
            with mock.patch("sys.stdout") as out:
                self.assertEqual(tp.main([str(f), "--trials", "0"]), 0)
            printed = "".join(c.args[0] for c in out.write.call_args_list)
        self.assertIn("already perfect", printed)


    def test_too_little_data_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r.csv"
            f.write_text("\n".join(f"{i / 30},0.5,0.5" for i in range(20)))
            with mock.patch("sys.stderr"):
                self.assertEqual(tp.main([str(f)]), 1)

    def test_write_config_stores_the_tracker_overrides(self):
        from cammy.common import config as cfg

        with tempfile.TemporaryDirectory() as d:
            manager = cfg.ConfigManager(Path(d))
            with mock.patch.object(cfg, "get_config_manager", return_value=manager), \
                 mock.patch("sys.stdout"):
                self.assertEqual(tp.main([FIXTURE, "--trials", "5", "--write-config"]), 0)
            saved = json.loads((Path(d) / "config.json").read_text())
            self.assertEqual(set(saved["action"]["tracker"]), set(tp.SEARCH_SPACE))
            # and the saved config loads back
            self.assertEqual(set(manager.load().action.tracker), set(tp.SEARCH_SPACE))


class TestTrackerOverrides(unittest.TestCase):
    def test_overrides_reach_the_tracker_and_unknown_keys_are_ignored(self):
        from cammy.action_executor import MouseControlAction

        action = MouseControlAction(tracker_params={"accel_rest": 0.123, "nonsense": 1})
        self.assertAlmostEqual(action._tracker._accel_rest, 0.123)


if __name__ == "__main__":
    unittest.main()
