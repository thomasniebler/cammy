"""A simulated hand of real proportions in front of two simulated cameras.

Used by the depth tests: the hand is a rigid set of 21 landmarks in
centimetres, the cameras take their pictures at different moments and rates,
and the landmarks carry noise. Everything between the pictures and the gestures
is the real code.
"""

import math

import cv2
import numpy as np

from cammy.common.types import DetectedHand, GestureType, HandType

ASPECT = 4.0 / 3.0

# An open hand held upright, palm to the camera: x right, y down, z away; cm, wrist at 0
OPEN_HAND = np.array([
    [0, 0, 0],
    [-3, -2, -0.5], [-5, -4.5, -1], [-6.5, -6.5, -1.2], [-7.8, -8.2, -1.4],
    [-3, -9, 0], [-3.4, -13, -0.3], [-3.6, -15.5, -0.5], [-3.7, -17.5, -0.6],
    [-0.7, -9.3, 0], [-0.7, -13.8, -0.3], [-0.7, -16.6, -0.5], [-0.7, -18.8, -0.6],
    [1.5, -8.8, 0], [1.8, -12.8, -0.3], [2.0, -15.5, -0.5], [2.1, -17.5, -0.6],
    [3.6, -8, 0], [4.3, -11, -0.2], [4.7, -13, -0.3], [5.0, -14.8, -0.4],
], dtype=np.float64)
PALM = [0, 5, 9, 13, 17]


class TwoCameras:
    """Two cameras, the second one 20 cm to the right and turned a little."""

    def __init__(self, fov=65.0, second_fov=None, baseline=20.0, angles=(2.0, 8.0, 1.0),
                 noise_px=1.5, seed=1):
        self.focal = 0.5 / math.tan(math.radians(fov) / 2)
        self.second_focal = 0.5 / math.tan(math.radians(second_fov or fov) / 2)
        self.rotation, _ = cv2.Rodrigues(np.radians(angles))
        self.translation = -self.rotation @ np.array([baseline, 0.0, 0.0])
        self.noise = noise_px / 640.0
        self.rng = np.random.default_rng(seed)

    def _project(self, points, focal):
        xy = points[:, :2] / points[:, 2:] * focal
        xy = xy + self.rng.normal(0, self.noise, xy.shape)
        return np.column_stack([xy[:, 0] + 0.5, xy[:, 1] * ASPECT + 0.5])

    def first(self, points):
        return self._project(points, self.focal)

    def second(self, points):
        return self._project((self.rotation @ points.T).T + self.translation, self.second_focal)


class HandDetectorStub:
    """The second camera's hand detector: gives what was put into ``hands``."""

    problem = None

    def __init__(self):
        self.hands = []

    def detect(self, frame):
        return self.hands


class Film:
    """Runs a stereo pipeline over a hand that moves along a path, in real frame rates."""

    FPS = 30
    SECOND_EVERY = 2  # the second camera's hands are detected at half the rate
    SECOND_OFFSET_S = 0.012  # ... and its pictures are taken a little earlier

    def __init__(self, pipeline, detector, cameras, shape=OPEN_HAND):
        self.pipeline, self.detector, self.cameras, self.shape = pipeline, detector, cameras, shape
        self.now = 1000.0

    def run(self, path, seconds, gesture=GestureType.OPEN_PALM, motion_at=None, hand_id="h"):
        """Move the wrist along ``path(t)`` for a while.

        Returns:
            [(time since start, DetectedHand)] of the first camera's frames
        """
        gesture_of = gesture if callable(gesture) else (lambda t: gesture)
        seen, start = [], self.now
        for i in range(int(seconds * self.FPS)):
            t = i / self.FPS
            if i % self.SECOND_EVERY == 0:
                points = self.shape + path(t - self.SECOND_OFFSET_S)
                self.detector.hands = [
                    {"landmarks": self.cameras.second(points).tolist(), "hand_type": HandType.RIGHT}
                ]
                self.pipeline.process_second(None, start + t - self.SECOND_OFFSET_S)
            landmarks = self.cameras.first(self.shape + path(t))
            hand = DetectedHand(
                id=hand_id, gesture=gesture_of(t), hand_type=HandType.RIGHT,
                landmarks=[[x, y, 0.0] for x, y in landmarks],
                motion=motion_at(t) if motion_at else None,
            )
            self.pipeline.locate([hand], start + t, ASPECT)
            seen.append((t, hand))
        self.now = start + seconds
        return seen

    def calibrate(self, seconds=90.0):
        """The slow tour of the picture the user is asked for."""
        def tour(t):
            z = 65 + 22 * math.sin(t / 4.3)
            return np.array([0.24 * z * math.sin(t / 3.1), 9 + 0.12 * z * math.sin(t / 2.3), z])
        self.run(tour, seconds)


def glide(start, end, begin, duration):
    """A path that rests at ``start``, moves to ``end`` smoothly and rests there."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)

    def path(t):
        s = min(1.0, max(0.0, (t - begin) / duration))
        return start + (end - start) * (s * s * (3 - 2 * s))
    return path


def motions(seen):
    return [hand.motion for _, hand in seen if hand.motion is not None]
