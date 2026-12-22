"""A simulated person typing on a table in front of two simulated cameras (see sim_hands.py)."""

import math
import random

import numpy as np

from cammy.common.stereo import StereoCalibration
from cammy.common.types import DetectedHand, GestureType, HandType
from cammy.common.virtual_keyboard import LANDMARK_HEIGHTS, VirtualKeyboard
from cammy.stereo_pipeline import StereoPipeline

from tests.sim_hands import ASPECT, OPEN_HAND, HandDetectorStub, TwoCameras

# The open hand laid down: middle of the hand at 0, landmarks at their height above the table
FLAT_HAND = np.column_stack([OPEN_HAND[:, 0], OPEN_HAND[:, 1] + 9, LANDMARK_HEIGHTS])
TOUCH_CM = 0.6  # height of the fingertip landmark while the finger touches the table


class Typist:
    """Lays the hand down, taps keys where the picture shows them, and collects what is typed."""

    def __init__(self, noise_px=0.7, seed=1, fps=30, second_every=1, tilt=25.0, distance=60.0,
                 lift=3.0, tap_s=0.16, layout="de", baseline_cm=20.0):
        self.cameras = TwoCameras(noise_px=noise_px, seed=seed)
        self.random = random.Random(seed)
        self.fps, self.second_every = fps, second_every
        self.lift, self.tap_s = lift, tap_s
        a = math.radians(tilt)
        self.origin = np.array([10.0, 0.0, distance])  # in the middle between the cameras
        self.right = np.array([1.0, 0.0, 0.0])
        self.down = np.array([0.0, math.cos(a), math.sin(a)])
        self.normal = np.array([0.0, math.sin(a), -math.cos(a)])

        self.detector = HandDetectorStub()
        self.pipeline = StereoPipeline(self.detector, baseline_cm=baseline_cm, calibration_file=None)
        # Calibration as such is tested elsewhere: start from a slightly wrong one
        self.pipeline._calibrator.restore(StereoCalibration(
            self.cameras.rotation, self.cameras.translation * baseline_cm / 20.0, 66.0, ASPECT, noise_px
        ))
        self.pipeline._save_if_new()
        self.pipeline.hold_calibration(True)
        self.keyboard = VirtualKeyboard()
        self.keyboard.start(layout)
        self.now = 1000.0
        self.spot = (0.0, 0.0)

    def _in_space(self, points):
        return self.origin + points @ np.array([self.right, self.down, self.normal])

    def _typing_hand(self, x, y, lift):
        """Index fingertip at (x, y), ``lift`` above where it touches; the rest of the hand is raised."""
        shape = FLAT_HAND.copy()
        shape[:, 2] += 2.5
        shape[8, 2] = TOUCH_CM
        shape[:, :2] -= shape[8, :2]
        return self._in_space(shape + [x, y, lift])

    def show(self, path, seconds):
        """Film ``path(t)`` -> 21 points in space; returns the key combinations typed meanwhile."""
        typed, start = [], self.now
        for i in range(int(seconds * self.fps)):
            t = i / self.fps
            if i % self.second_every == 0:
                self.detector.hands = [{
                    "landmarks": self.cameras.second(path(t - 0.012)).tolist(), "hand_type": HandType.RIGHT,
                }]
                self.pipeline.process_second(None, start + t - 0.012)
            hand = DetectedHand(
                id="h", gesture=GestureType.UNKNOWN, hand_type=HandType.RIGHT,
                landmarks=[[x, y, 0.0] for x, y in self.cameras.first(path(t))],
            )
            self.pipeline.locate([hand], start + t, ASPECT)
            typed += self.keyboard.update(
                [hand], self.pipeline.calibration, self.pipeline.lock_reason, start + t
            )
        self.now = start + seconds
        return typed

    def lay_down(self, seconds=3.6):
        flat = self._in_space(FLAT_HAND)
        return self.show(lambda t: flat, seconds)

    def raise_hand(self):
        return self.show(lambda t: self._typing_hand(*self.spot, self.lift * min(1.0, 2 * t)), 0.8)

    def place_of(self, key_id):
        """Where on the real table the finger has to go to cover this key in the picture."""
        middle = self.keyboard.plane.polygons[key_id].mean(axis=0)
        ray = np.array([
            (middle[0] - 0.5) / self.cameras.focal, (middle[1] - 0.5) / ASPECT / self.cameras.focal, 1.0
        ])
        tip = self.origin + TOUCH_CM * self.normal
        point = ray * ((tip @ self.normal) / (ray @ self.normal)) - self.origin
        return float(point @ self.right), float(point @ self.down)

    def tap(self, key_id, error_cm=0.3):
        """Go to a key (as inexactly as people do), tap it, and lift the finger."""
        x, y = self.place_of(key_id)
        x, y = x + self.random.gauss(0, error_cm), y + self.random.gauss(0, error_cm)
        x0, y0 = self.spot

        def path(t):
            s = min(1.0, t / 0.3)
            s = s * s * (3 - 2 * s)
            phase = (t - 0.35) / self.tap_s
            down = math.sin(math.pi * phase) ** 0.8 if 0 < phase < 1 else 0.0
            return self._typing_hand(x0 + (x - x0) * s, y0 + (y - y0) * s, self.lift * (1 - down))

        typed = self.show(path, 0.5 + self.tap_s)
        self.spot = (x, y)
        return typed

    def pass_check(self):
        """Do what the hints ask for until typing starts (or it was given up)."""
        self.lay_down()
        self.raise_hand()
        for _ in range(12):
            if self.keyboard.state != "checking":
                break
            self.tap(self.keyboard.status()["target"])
        return self.keyboard.state
