"""Depth from two cameras that calibrate themselves on the hand.

Two cameras see the same hand: 21 landmarks in each picture, the same 21
points in space. From enough of these pairs the position of the second camera
relative to the first follows (rotation, direction of the offset) and so does
the field of view; the distance between the cameras, which the user measures,
gives the scale. After that a pair of landmarks becomes a point in
centimetres.

Assumptions, all of them limits:

- Both cameras have the same field of view and aspect ratio, no strong lens
  distortion, and the optical centre in the middle of the picture.
- The two pictures of a pair were taken at (nearly) the same moment.

Coordinates: landmarks come in as 0-1 picture coordinates (x right, y down).
Points in space are in centimetres in the first camera's frame: x right,
y down, z away from the camera (all as that camera sees them).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Errors are given in pixels of a picture this wide, whatever the real size
REFERENCE_WIDTH = 640.0

MIN_FOV_DEGREES = 35.0
MAX_FOV_DEGREES = 120.0
MIN_POINTS = 200  # fewer point pairs than this are not worth an estimate
MIN_INLIER_SHARE = 0.6
MAX_ERROR_PX = 6.0  # a fit worse than this is no calibration
MIN_FRONT_SHARE = 0.95  # share of the points that must lie in front of both cameras

# Online calibration
GRID = (6, 4, 3)  # cells across, down, and in hand size (a stand-in for distance)
FRAMES_PER_CELL = 6
MIN_CELLS = 10  # the hand has to have been in this many cells
MIN_COLUMNS = 3  # ... spread over this many columns
MIN_ROWS = 2  # ... and rows
MIN_SIZES = 2  # ... and at this many distances
RETRY_AFTER_FRAMES = 20  # new frames before the next attempt
MAX_ROTATION_DIFFERENCE = 3.0  # degrees between the estimates of two halves of the data
MAX_DIRECTION_DIFFERENCE = 6.0  # degrees between the offset directions of the two halves
MAX_FOV_DIFFERENCE = 0.1  # relative difference of the field of view of the two halves
GROWTH_FOR_UPDATE = 1.25  # a calibration is redone when the data grew by this factor
DRIFT_WINDOW = 15  # frames looked at to notice that a camera was moved
DRIFT_MIN_PX = 8.0
DRIFT_FACTOR = 4.0  # ... or this many times the calibration's own error


def _to_rays_xy(points: np.ndarray, aspect: float) -> np.ndarray:
    """0-1 picture coordinates -> offsets from the picture centre in picture widths."""
    points = np.asarray(points, dtype=np.float64)[:, :2]
    return np.column_stack([points[:, 0] - 0.5, (points[:, 1] - 0.5) / aspect])


def _focal(fov_degrees: float) -> float:
    """Focal length in picture widths."""
    return 0.5 / math.tan(math.radians(fov_degrees) / 2.0)


def _fov(focal: float) -> float:
    return math.degrees(2.0 * math.atan(0.5 / focal))


def _direction(azimuth: float, elevation: float) -> np.ndarray:
    return np.array([
        math.cos(azimuth) * math.cos(elevation),
        math.sin(elevation),
        math.sin(azimuth) * math.cos(elevation),
    ])


def _skew(t: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def _sampson_px(
    rotation: np.ndarray, direction: np.ndarray, focal: float, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Signed distance of each pair from the epipolar geometry, in reference pixels."""
    ra = np.column_stack([a / focal, np.ones(len(a))])
    rb = np.column_stack([b / focal, np.ones(len(b))])
    essential = _skew(direction) @ rotation
    ea = ra @ essential.T
    eb = rb @ essential
    norm = np.sqrt(ea[:, 0] ** 2 + ea[:, 1] ** 2 + eb[:, 0] ** 2 + eb[:, 1] ** 2) + 1e-12
    return np.sum(rb * ea, axis=1) / norm * focal * REFERENCE_WIDTH


def _residuals(params: np.ndarray, focal0: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(params[:3])
    return _sampson_px(
        rotation, _direction(params[3], params[4]), focal0 * math.exp(params[5]), a, b
    )


def _refine(
    params: np.ndarray, focal0: float, a: np.ndarray, b: np.ndarray, free: int, iterations: int = 30
) -> np.ndarray:
    """Levenberg-Marquardt on the first ``free`` parameters."""
    residuals = _residuals(params, focal0, a, b)
    cost = float(residuals @ residuals)
    damping = 1e-3
    step_size = 1e-6
    for _ in range(iterations):
        jacobian = np.empty((len(residuals), free))
        for k in range(free):
            moved = params.copy()
            moved[k] += step_size
            jacobian[:, k] = (_residuals(moved, focal0, a, b) - residuals) / step_size
        hessian = jacobian.T @ jacobian
        gradient = jacobian.T @ residuals
        try:
            step = np.linalg.solve(
                hessian + damping * np.diag(np.diag(hessian) + 1e-9), -gradient
            )
        except np.linalg.LinAlgError:
            break
        candidate = params.copy()
        candidate[:free] += step
        new_residuals = _residuals(candidate, focal0, a, b)
        new_cost = float(new_residuals @ new_residuals)
        if new_cost < cost:
            improved = cost - new_cost
            params, residuals, cost = candidate, new_residuals, new_cost
            damping /= 3.0
            if improved < 1e-9 * max(cost, 1e-12):
                break
        else:
            damping *= 5.0
    return params


@dataclass
class StereoCalibration:
    """Where the second camera is, seen from the first."""

    rotation: np.ndarray  # 3x3: a point in the first camera's frame -> the second's
    translation_cm: np.ndarray  # (3,): ... and the offset that goes with it
    fov_degrees: float  # horizontal field of view of both cameras
    aspect: float  # picture width / height
    error_px: float  # how well the pairs fit, in pixels of a 640-wide picture

    @property
    def focal(self) -> float:
        return _focal(self.fov_degrees)

    def error_of(self, a: Sequence, b: Sequence) -> np.ndarray:
        """How far each landmark pair is from this calibration, in reference pixels."""
        direction = self.translation_cm / (np.linalg.norm(self.translation_cm) + 1e-12)
        return np.abs(_sampson_px(
            self.rotation, direction, self.focal,
            _to_rays_xy(np.asarray(a), self.aspect), _to_rays_xy(np.asarray(b), self.aspect),
        ))

    def triangulate(self, a: Sequence, b: Sequence) -> np.ndarray:
        """Landmark pairs -> points in space (N x 3, cm, first camera's frame)."""
        focal = self.focal
        pa = _to_rays_xy(np.asarray(a), self.aspect) / focal
        pb = _to_rays_xy(np.asarray(b), self.aspect) / focal
        first = np.hstack([np.eye(3), np.zeros((3, 1))])
        second = np.hstack([self.rotation, self.translation_cm.reshape(3, 1)])
        points = cv2.triangulatePoints(first, second, pa.T, pb.T)
        return (points[:3] / points[3]).T

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rotation": self.rotation.tolist(),
            "translation_cm": self.translation_cm.tolist(),
            "fov_degrees": self.fov_degrees,
            "aspect": self.aspect,
            "error_px": self.error_px,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StereoCalibration":
        return cls(
            rotation=np.array(data["rotation"], dtype=np.float64).reshape(3, 3),
            translation_cm=np.array(data["translation_cm"], dtype=np.float64).reshape(3),
            fov_degrees=float(data["fov_degrees"]),
            aspect=float(data["aspect"]),
            error_px=float(data["error_px"]),
        )


def rotation_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two rotations in degrees."""
    cosine = (np.trace(a.T @ b) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def direction_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two vectors in degrees."""
    cosine = float(a @ b) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def estimate_calibration(
    a: Sequence,
    b: Sequence,
    baseline_cm: float,
    aspect: float = 4.0 / 3.0,
    fov_guess: float = 65.0,
    fit_fov: bool = True,
) -> Optional[StereoCalibration]:
    """Find the second camera from landmark pairs.

    Args:
        a: The points as the first camera sees them (N x 2 or more, 0-1)
        b: The same points as the second camera sees them
        baseline_cm: Distance between the two cameras
        aspect: Picture width / height
        fov_guess: Horizontal field of view to start from, in degrees
        fit_fov: Estimate the field of view as well (else ``fov_guess`` is taken as given)

    Returns:
        The calibration, or None when the pairs do not determine one (too few,
        too noisy, or contradictory).
    """
    a = _to_rays_xy(np.asarray(a), aspect)
    b = _to_rays_xy(np.asarray(b), aspect)
    if len(a) < MIN_POINTS or len(a) != len(b):
        return None

    focal0 = _focal(fov_guess)
    try:
        essential, mask = cv2.findEssentialMat(
            a, b, focal=focal0, pp=(0.0, 0.0), method=cv2.RANSAC,
            prob=0.999, threshold=4.0 / REFERENCE_WIDTH,
        )
        if essential is None or essential.shape != (3, 3):
            return None
        _, rotation, direction, _ = cv2.recoverPose(
            essential, a, b, focal=focal0, pp=(0.0, 0.0), mask=mask
        )
    except cv2.error:
        return None

    direction = direction.ravel()
    params = np.array([
        *cv2.Rodrigues(rotation)[0].ravel(),
        math.atan2(direction[2], direction[0]),
        math.asin(max(-1.0, min(1.0, direction[1]))),
        0.0,
    ])
    free = 6 if fit_fov else 5
    inliers = np.ones(len(a), dtype=bool)
    for _ in range(3):
        errors = np.abs(_residuals(params, focal0, a, b))
        spread = 1.4826 * float(np.median(errors))
        inliers = errors < 3.0 * max(spread, 0.5)
        if inliers.sum() < MIN_POINTS * MIN_INLIER_SHARE:
            return None
        params = _refine(params, focal0, a[inliers], b[inliers], free)

    errors = np.abs(_residuals(params, focal0, a, b))
    spread = 1.4826 * float(np.median(errors))
    inliers = errors < 3.0 * max(spread, 0.5)
    if inliers.mean() < MIN_INLIER_SHARE:
        return None
    error_px = float(np.sqrt(np.mean(errors[inliers] ** 2)))
    fov = _fov(focal0 * math.exp(params[5]))
    if error_px > MAX_ERROR_PX or not MIN_FOV_DEGREES <= fov <= MAX_FOV_DEGREES:
        return None

    rotation, _ = cv2.Rodrigues(params[:3])
    calibration = StereoCalibration(
        rotation=rotation,
        translation_cm=_direction(params[3], params[4]) * baseline_cm,
        fov_degrees=fov,
        aspect=aspect,
        error_px=error_px,
    )
    # The offset is only known up to its sign: the right one puts the points in
    # front of both cameras
    for _ in range(2):
        focal = calibration.focal
        first = np.hstack([np.eye(3), np.zeros((3, 1))])
        second = np.hstack([calibration.rotation, calibration.translation_cm.reshape(3, 1)])
        points = cv2.triangulatePoints(
            first, second, (a[inliers] / focal).T, (b[inliers] / focal).T
        )
        points = (points[:3] / points[3]).T
        behind = (calibration.rotation @ points.T).T + calibration.translation_cm
        in_front = float(np.mean((points[:, 2] > 0) & (behind[:, 2] > 0)))
        if in_front >= MIN_FRONT_SHARE:
            return calibration
        calibration.translation_cm = -calibration.translation_cm
    return None


class StereoCalibrator:
    """Calibrates while the cameras run, and notices when one of them was moved.

    Feed it the hand as both cameras see it (``add``). It keeps a spread of
    frames from different places in the picture and at different distances;
    once the hand has been around enough, it estimates the calibration. An
    estimate only counts when two halves of the data agree on it. Later frames
    are checked against it: when they stop fitting, a camera was moved and the
    calibration starts over.
    """

    def __init__(self, baseline_cm: float = 20.0, fov_guess: float = 65.0, aspect: float = 4.0 / 3.0):
        self._baseline_cm = baseline_cm
        self._fov_guess = fov_guess
        self._aspect = aspect
        self._cells: Dict[Tuple[int, int, int], Deque[Tuple[np.ndarray, np.ndarray]]] = {}
        self._new_frames = 0
        self._frames_at_calibration = 0
        self._recent_errors: Deque[float] = deque(maxlen=DRIFT_WINDOW)
        self.calibration: Optional[StereoCalibration] = None
        self.hold = False  # keep a calibration instead of improving it with more data
        self.recalibrations = 0  # how often a calibration was thrown away

    @property
    def aspect(self) -> float:
        return self._aspect

    def set_aspect(self, aspect: float) -> None:
        """Tell the picture format; a change makes everything collected so far useless."""
        if abs(aspect - self._aspect) > 1e-3:
            self._aspect = aspect
            self.reset()

    def reset(self) -> None:
        self._cells.clear()
        self._new_frames = 0
        self._recent_errors.clear()
        self.calibration = None

    def restore(self, calibration: StereoCalibration) -> None:
        """Start from a calibration of an earlier run; it is dropped if it no longer fits."""
        if abs(calibration.aspect - self._aspect) < 1e-3:
            self.calibration = calibration
            self._frames_at_calibration = 0  # improve on it as soon as there is data

    # ── collecting ──────────────────────────────────────────────────────────

    def _cell(self, a: np.ndarray) -> Tuple[int, int, int]:
        centre = a[:, :2].mean(axis=0)
        size = float(np.linalg.norm(a[:, :2].max(axis=0) - a[:, :2].min(axis=0)))
        column = min(GRID[0] - 1, max(0, int(centre[0] * GRID[0])))
        row = min(GRID[1] - 1, max(0, int(centre[1] * GRID[1])))
        # Hand size on a log scale: 0.1 of the picture (far) ... 0.5 (near)
        depth = min(GRID[2] - 1, max(0, int(math.log(max(size, 1e-3) / 0.1) / math.log(5.0) * GRID[2])))
        return column, row, depth

    @property
    def progress(self) -> float:
        """How much of the data for a (new) estimate is there, 0-1."""
        if not self._cells:
            return 0.0
        columns = len({c[0] for c in self._cells})
        rows = len({c[1] for c in self._cells})
        sizes = len({c[2] for c in self._cells})
        return min(
            1.0,
            len(self._cells) / MIN_CELLS,
            columns / MIN_COLUMNS,
            rows / MIN_ROWS,
            sizes / MIN_SIZES,
        )

    def add(self, a: Sequence, b: Sequence) -> None:
        """One hand as both cameras see it at the same moment (21 x 2+ each, 0-1)."""
        a = np.asarray(a, dtype=np.float64)[:, :2]
        b = np.asarray(b, dtype=np.float64)[:, :2]
        if a.shape != b.shape or len(a) < 5:
            return

        if self.calibration is not None:
            self._recent_errors.append(float(np.median(self.calibration.error_of(a, b))))
            if self._moved():
                self.reset()
                self.recalibrations += 1

        cell = self._cells.setdefault(self._cell(a), deque(maxlen=FRAMES_PER_CELL))
        cell.append((a, b))
        self._new_frames += 1
        if self._new_frames < RETRY_AFTER_FRAMES or self.progress < 1.0:
            return
        if self.hold and self.calibration is not None:
            return
        self._new_frames = 0
        # More data makes a better calibration, up to the point where every
        # cell is full; after that it is left alone until a camera moves
        stored = sum(len(frames) for frames in self._cells.values())
        if self.calibration is None or stored >= GROWTH_FOR_UPDATE * self._frames_at_calibration:
            self._estimate(stored)

    def _moved(self) -> bool:
        if self.calibration is None or len(self._recent_errors) < DRIFT_WINDOW:
            return False
        limit = max(DRIFT_MIN_PX, DRIFT_FACTOR * self.calibration.error_px)
        return float(np.median(self._recent_errors)) > limit

    # ── estimating ──────────────────────────────────────────────────────────

    def _estimate(self, stored: int) -> None:
        halves: List[List[Tuple[np.ndarray, np.ndarray]]] = [[], []]
        for frames in self._cells.values():
            for i, frame in enumerate(frames):
                halves[i % 2].append(frame)

        def fit(frames: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[StereoCalibration]:
            if not frames:
                return None
            return estimate_calibration(
                np.vstack([f[0] for f in frames]), np.vstack([f[1] for f in frames]),
                self._baseline_cm, self._aspect,
                self.calibration.fov_degrees if self.calibration else self._fov_guess,
            )

        first, second = fit(halves[0]), fit(halves[1])
        if first is None or second is None:
            return
        if (
            rotation_difference(first.rotation, second.rotation) > MAX_ROTATION_DIFFERENCE
            or direction_difference(first.translation_cm, second.translation_cm) > MAX_DIRECTION_DIFFERENCE
            or abs(first.fov_degrees - second.fov_degrees) > MAX_FOV_DIFFERENCE * first.fov_degrees
        ):
            return  # the data does not pin the cameras down yet
        both = fit(halves[0] + halves[1])
        if both is not None:
            self.calibration = both
            self._frames_at_calibration = stored
