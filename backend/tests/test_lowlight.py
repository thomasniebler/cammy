"""Tests for the low-light enhancer."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.common.lowlight import LowLightEnhancer


def scene(brightness, seed=0, size=(96, 128)):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, size=(*size, 3)).astype(np.float32)
    return np.clip(base * (brightness / base.mean()), 0, 255).astype(np.uint8)


class TestLowLight(unittest.TestCase):
    def test_bright_frames_pass_through_in_auto(self):
        e = LowLightEnhancer("auto")
        frame = scene(140)
        self.assertIs(e.process(frame), frame)

    def test_dark_frames_are_brightened_in_auto(self):
        e = LowLightEnhancer("auto")
        frame = scene(20)
        for _ in range(10):
            out = e.process(frame)
        self.assertGreater(out.mean(), frame.mean() * 2.5)
        self.assertLessEqual(out.mean(), 255)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_off_never_touches_the_frame(self):
        frame = scene(10)
        self.assertIs(LowLightEnhancer("off").process(frame), frame)

    def test_on_also_processes_bright_frames(self):
        out = LowLightEnhancer("on").process(scene(140))
        self.assertIsNot(out, None)
        self.assertEqual(out.shape, (96, 128, 3))

    def test_unknown_mode_means_auto(self):
        self.assertEqual(LowLightEnhancer("banana").mode, "auto")

    def test_input_frame_is_not_modified(self):
        frame = scene(20)
        before = frame.copy()
        LowLightEnhancer("on").process(frame)
        np.testing.assert_array_equal(frame, before)

    def test_gain_is_smooth_when_the_light_changes_suddenly(self):
        e = LowLightEnhancer("auto", smoothing=0.15)
        for _ in range(20):
            e.process(scene(20))
        # one bright frame must not switch the boost off at once
        e.process(scene(200))
        self.assertLess(e.smoothed_brightness, 80)

    def test_empty_frame_is_returned_as_is(self):
        empty = np.zeros((0, 0, 3), np.uint8)
        self.assertIs(LowLightEnhancer("on").process(empty), empty)


if __name__ == "__main__":
    unittest.main()
