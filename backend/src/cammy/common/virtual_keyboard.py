"""A keyboard drawn on the table: where it lies, and which key a finger taps.

1. **placing**: the user lays a flat, open hand on the table. Its landmarks give
   the table surface, its direction says where "up" is; the keys are laid out
   around it and drawn into the first camera's picture.
2. **checking**: the user taps five highlighted keys. Nothing is typed. This
   proves that taps are recognised and hit the right key, and measures how high
   the fingertips are when they touch the table (it differs from place to place).
3. **typing**: a tap of an index finger presses the key under the fingertip.

Which key is hit is read off the first camera's picture, so it is the key the
user sees under the fingertip. Only the height above the table needs depth.

Whenever the ground for this is gone (the measured hand is implausible, a
camera was moved), nothing is typed, and the keyboard has to be placed again
where that is needed.

CODEMAP:
- key_rows(layout): the keys of a keyboard layout
- KeyboardPlane: the table with the keys on it; projection into both pictures
- fit_table(points): table surface from a flat hand
- TapDetector: height of one fingertip over time -> taps
- VirtualKeyboard: the three steps; update(...) -> key combinations to press
"""

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .keyboard_layout import QWERTZ_LAYOUTS
from .stereo import StereoCalibration
from .types import DetectedHand

INDEX_TIP = 8

# ── placing ──
PLACE_HOLD_S = 1.5  # the hand has to lie still for this long
PLACE_MAX_GAP_S = 0.3  # ... seen without a longer gap
PLACE_MAX_MOVE_CM = 1.5
PLACE_MIN_FRAMES = 12
MAX_FLATNESS_CM = 1.0  # a hand that lies flat is this close to one plane (after averaging)
MIN_REACH = 1.5  # wrist to index tip in palm lengths: the fingers are stretched
# How far above the table the landmarks of a hand lying flat are (joint centres), in cm
LANDMARK_HEIGHTS = np.array([
    2.0, 1.8, 1.4, 1.0, 0.8,
    1.6, 1.0, 0.8, 0.6,
    1.6, 1.0, 0.8, 0.6,
    1.6, 1.0, 0.8, 0.6,
    1.5, 0.9, 0.7, 0.6,
])
MIN_KEY_CM = 2.2  # keys are made smaller, down to this, to fit into both pictures
PICTURE_MARGIN = 0.02
MIN_KEY_EDGE = 0.018  # shortest side of a key in the picture, in picture widths
MAX_TIP_NOISE_CM = 0.8  # noisier fingertips cannot be told from taps

# ── taps ──
MIN_LIFT_CM = 1.5  # a finger comes down at least this far
LIFT_NOISE_FACTOR = 5.0
# A tap ends near the surface: at most this share of the way down may be missing
MAX_SHORTFALL = 0.4
# ... and in the picture before or after its lowest one, the finger is at least this much of the
# way down; a jump in a single picture is noise
MIN_NEIGHBOUR_DEPTH = 0.4
TAP_WINDOW_S = 0.45  # ... within this time: a hand that is laid down slowly does not type
STOP_CM = 0.25  # coming down less than this from picture to picture = it has touched
MIN_TAP_GAP_S = 0.12
FINGER_LOST_S = 0.25
TOLERANCE_CHECK_CM = 3.0  # how far from the table surface a tap may end while it is being checked
TOLERANCE_CM = 1.5  # ... and once the surface is known

# ── checking ──
MAX_MISSES = 3  # more wrong keys than this: place the keyboard again
# How far the surface may lean against the flat hand's, in cm per key: with only five taps a
# larger slope is more likely noise. Relative to a tap's own error of about half a centimetre.
SURFACE_SLOPE_CM = 0.08
TAP_ERROR_CM = 0.5
MAX_SURFACE_ERROR_CM = 1.0  # the check's taps have to lie this close to one surface
# ── typing ──
MAX_SURFACE_SHIFT_CM = 0.5  # how far the surface may follow the taps
SHOW_KEY_S = 0.4  # a tapped key stays highlighted for this long
IDLE_CLOSE_S = 60.0  # no hand for this long: the keyboard closes


@dataclass
class Key:
    """One key: place and size in key widths, x to the right, y away from "up"."""

    id: str
    label: str
    combo: str  # what to press, as keys.parse_combo reads it; "shift" is handled here
    x: float
    y: float
    width: float = 1.0
    height: float = 1.0


def key_rows(layout: str = "us") -> List[Key]:
    """The keys for a keyboard layout ("de", "us", "fr"...)."""
    if layout in ("de", "at"):
        rows = ["1234567890ß", "qwertzuiopü", "asdfghjklöä", "yxcvbnm,.-"]
    elif layout in QWERTZ_LAYOUTS:
        rows = ["1234567890", "qwertzuiop", "asdfghjkl", "yxcvbnm,.-"]
    elif layout in ("fr", "be"):
        rows = ["1234567890", "azertyuiop", "qsdfghjklm", "wxcvbn,;:!"]
    else:
        rows = ["1234567890-", "qwertyuiop", "asdfghjkl;'", "zxcvbnm,./"]
    keys = [
        Key(char, char, char, float(x), float(y))
        for y, row in enumerate(rows) for x, char in enumerate(row)
    ]
    keys += [
        Key("shift", "⇧", "shift", 0.0, 4.0, 2.0),
        Key("space", "␣", "space", 2.0, 4.0, 5.0),
        Key("backspace", "⌫", "backspace", 7.0, 4.0, 2.0),
        Key("enter", "⏎", "enter", 9.0, 4.0, 2.0),
    ]
    return keys


def check_targets(keys: List[Key]) -> List[str]:
    """The keys to tap for the check: the corners of the letters and the middle."""
    rows = [[k for k in keys if k.y == y] for y in (1.0, 2.0, 3.0)]
    top, middle, bottom = rows
    return [middle[4].id, top[0].id, top[9].id, bottom[6].id, bottom[0].id]


def fit_table(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Table surface under a hand that lies flat on it.

    Args:
        points: The hand's 21 landmarks in space, in cm (averaged over some pictures)

    Returns:
        (a point on the table, normal towards the cameras, how flat the hand is in cm)
    """
    heights = np.zeros(21)
    normal = np.zeros(3)
    centre = points.mean(axis=0)
    residual = 0.0
    for _ in range(4):
        lowered = points - heights[:, None] * normal
        centre = lowered.mean(axis=0)
        _, _, axes = np.linalg.svd(lowered - centre)
        normal = axes[2] if axes[2] @ centre < 0 else -axes[2]
        residual = float(np.sqrt(np.mean(((lowered - centre) @ normal) ** 2)))
        heights = LANDMARK_HEIGHTS
    return centre, normal, residual


class KeyboardPlane:
    """The table with the keys on it."""

    def __init__(
        self, origin: np.ndarray, right: np.ndarray, down: np.ndarray, normal: np.ndarray,
        key_cm: float, keys: List[Key], calibration: StereoCalibration,
    ):
        """
        Args:
            origin: Upper left corner of the keyboard in space (cm)
            right, down: Unit vectors along the rows and towards the user
            normal: Unit vector from the table towards the cameras
            key_cm: Size of a key
            keys: The keys
            calibration: The cameras this was measured with
        """
        self.origin, self.right, self.down, self.normal = origin, right, down, normal
        self.key_cm = key_cm
        self.keys = keys
        self.calibration = calibration
        self.polygons = {k.id: self._to_first(self._corners(k)) for k in keys}

    @classmethod
    def under_hand(
        cls, points: np.ndarray, keys: List[Key], key_cm: float, calibration: StereoCalibration
    ) -> Tuple[Optional["KeyboardPlane"], Optional[str]]:
        """Lay the keyboard out around a hand that lies flat; (None, why not) if that fails."""
        centre, normal, residual = fit_table(points)
        if residual > MAX_FLATNESS_CM:
            return None, "Lay the hand flat on the table, fingers stretched."
        up = points[9] - points[0]
        up = up - (up @ normal) * normal
        up /= np.linalg.norm(up)
        right = np.cross(up, normal)
        columns = max(k.x + k.width for k in keys)
        rows = max(k.y + k.height for k in keys)
        size = key_cm
        while True:
            origin = centre - right * columns * size / 2 + up * rows * size / 2
            plane = cls(origin, right, -up, normal, size, keys, calibration)
            if plane.in_both_pictures():
                break
            size -= 0.2
            if size < MIN_KEY_CM - 1e-9:
                return None, (
                    "The keyboard does not fit into both cameras' pictures here. Lay the hand "
                    "nearer to the middle of both, or put the cameras further away."
                )
        if plane.shortest_edge() < MIN_KEY_EDGE:
            return None, "The cameras see the table too flat or from too far away: look down on it more steeply."
        return plane, None

    def _corners(self, key: Key) -> np.ndarray:
        xs = (key.x, key.x + key.width, key.x + key.width, key.x)
        ys = (key.y, key.y, key.y + key.height, key.y + key.height)
        return np.array([
            self.origin + (x * self.right + y * self.down) * self.key_cm for x, y in zip(xs, ys)
        ])

    def _project(self, points: np.ndarray) -> np.ndarray:
        focal, aspect = self.calibration.focal, self.calibration.aspect
        z = np.where(points[:, 2] > 1.0, points[:, 2], np.nan)
        return np.column_stack([
            points[:, 0] / z * focal + 0.5, points[:, 1] / z * focal * aspect + 0.5
        ])

    def _to_first(self, points: np.ndarray) -> np.ndarray:
        return self._project(points)

    def _to_second(self, points: np.ndarray) -> np.ndarray:
        return self._project(
            (self.calibration.rotation @ points.T).T + self.calibration.translation_cm
        )

    def in_both_pictures(self) -> bool:
        corners = np.vstack([self._corners(k) for k in self.keys])
        for picture in (self._to_first(corners), self._to_second(corners)):
            if not np.all((picture >= PICTURE_MARGIN) & (picture <= 1 - PICTURE_MARGIN)):
                return False  # also for NaN: behind the camera
        return True

    def shortest_edge(self) -> float:
        aspect = self.calibration.aspect
        shortest = math.inf
        for polygon in self.polygons.values():
            flat = polygon / [1.0, aspect]
            shortest = min(shortest, *np.linalg.norm(flat - np.roll(flat, 1, axis=0), axis=1))
        return shortest

    def height_of(self, point: np.ndarray) -> float:
        """Distance of a point from the table, in cm (positive = above it)."""
        return float((np.asarray(point) - self.origin) @ self.normal)

    def key_at(self, picture_point: Sequence[float]) -> Optional[Key]:
        """The key at a place in the first camera's picture."""
        x, y = float(picture_point[0]), float(picture_point[1])
        for key in self.keys:
            corners = self.polygons[key.id]
            after = np.roll(corners, -1, axis=0)
            cross = (after[:, 0] - corners[:, 0]) * (y - corners[:, 1]) - \
                (after[:, 1] - corners[:, 1]) * (x - corners[:, 0])
            if np.all(cross >= 0) or np.all(cross <= 0):
                return key
        return None

    def place_of(self, key: Key) -> Tuple[float, float]:
        """Middle of a key in key widths (for the surface fit)."""
        return key.x + key.width / 2, key.y + key.height / 2


class TapDetector:
    """Finds the moment one fingertip has come down on the table.

    A tap is a quick way down that ends near the surface. The finger has to lift
    again before the next one.
    """

    def __init__(self, lift_cm: float = MIN_LIFT_CM):
        self._lift = lift_cm
        self._heights: Deque[Tuple[float, float, Any]] = deque(maxlen=32)
        self._down = False
        self._lowest = math.inf
        self._last_tap = -math.inf

    @property
    def is_down(self) -> bool:
        return self._down

    def update(self, height: float, surface: float, tolerance: float, place: Any, now: float) -> Optional[Tuple[float, Any]]:
        """Feed one picture.

        Args:
            height: Height of the fingertip
            surface: Height at which fingertips touch the table here
            tolerance: How far from that a tap may end
            place: Anything that says where the fingertip is; given back with the tap
            now: Time of the picture

        Returns:
            (height, place) of the lowest point when the finger just touched, else None
        """
        if self._heights and now - self._heights[-1][0] > FINGER_LOST_S:
            # Out of sight for a while: whatever it did there, it starts afresh, as "down"
            self._heights.clear()
            self._down, self._lowest = True, height
        previous = self._heights[-1][1] if self._heights else None
        self._heights.append((now, height, place))
        while now - self._heights[0][0] > TAP_WINDOW_S:
            self._heights.popleft()

        if self._down:
            self._lowest = min(self._lowest, height)
            if height - self._lowest >= 0.6 * self._lift:
                self._down = False
                self._heights.clear()
                self._heights.append((now, height, place))
            return None
        if previous is None or previous - height > STOP_CM:
            return None  # still coming down
        seen = list(self._heights)
        at = min(range(len(seen)), key=lambda i: seen[i][1])
        low = seen[at]
        # Where the finger came from: the mean of the two highest pictures, one may be a jump
        before = sorted((h[1] for h in seen[:at]), reverse=True)[:2]
        if not before:
            return None
        top = sum(before) / len(before)
        beside = min(h[1] for h in seen[max(0, at - 1):at] + seen[at + 1:at + 2])
        if top - beside < MIN_NEIGHBOUR_DEPTH * (top - low[1]):
            return None
        # From up in the air, not only down by enough: a finger that rests on the table jitters
        if min(top - low[1], top - surface) < self._lift or now - self._last_tap < MIN_TAP_GAP_S:
            return None
        if abs(low[1] - surface) > tolerance or low[1] - surface > MAX_SHORTFALL * (top - surface):
            return None
        self._down, self._lowest, self._last_tap = True, low[1], now
        return low[1], low[2]


class VirtualKeyboard:
    """Places the keyboard, checks it, and turns taps into keys."""

    def __init__(self, key_cm: float = 3.0):
        """
        Args:
            key_cm: Wanted size of a key; made smaller if the keyboard does not fit
        """
        self._key_cm = key_cm
        self._lock = threading.RLock()
        self._version = 0
        self._close("off")

    # ── state ───────────────────────────────────────────────────────────────

    def _close(self, state: str, hint: str = "") -> None:
        self.state = state  # off, placing, checking, typing
        self.hint = hint
        self.plane: Optional[KeyboardPlane] = None
        self._flat: Deque[Tuple[float, np.ndarray]] = deque(maxlen=120)
        self._progress = 0.0
        self._tip_noise = 0.0
        self._taps: Dict[str, TapDetector] = {}
        self._tap_seen: Dict[str, float] = {}
        self._targets: List[str] = []
        self._hits: List[Tuple[float, float, float]] = []
        self._misses = 0
        self._surface = np.zeros(3)  # height of a touching fingertip: a + b x + c y
        self._checked_height = 0.0
        self._shift = False
        self._locked = ""
        self._last_hand: Optional[float] = None
        self._last_key: Optional[Dict[str, Any]] = None
        self._now = 0.0
        self._version += 1

    @property
    def active(self) -> bool:
        return self.state != "off"

    def start(self, layout: str = "us") -> None:
        """Begin (again) with placing the keyboard."""
        with self._lock:
            self._keys = key_rows(layout)
            self._close("placing", "Lay one hand flat on the table, fingers stretched, and hold it still.")

    def stop(self) -> None:
        with self._lock:
            if self.active:
                self._close("off")

    def not_sent(self, combo: str) -> None:
        """Say in the UI that a tapped key could not be typed."""
        with self._lock:
            if self.state == "typing":
                self.hint = f"“{combo}” could not be sent. Is ydotoold running, and xkbcli installed for this character?"

    def status(self) -> Dict[str, Any]:
        """State for the UI, small enough for every picture."""
        with self._lock:
            status: Dict[str, Any] = {
                "state": self.state,
                "hint": self._locked or self.hint,
                "locked": bool(self._locked),
                "progress": round(self._progress, 2),
                "version": self._version,
            }
            if self.state == "checking" and self._targets:
                status["target"] = self._targets[0]
            if self._last_key is not None and self._now - self._last_key["at"] < SHOW_KEY_S:
                status["last_key"] = self._last_key["id"]
            if self._shift:
                status["shift"] = True
            return status

    def layout(self) -> Dict[str, Any]:
        """The keys as polygons in the first camera's picture; changes with ``version``."""
        with self._lock:
            keys = []
            if self.plane is not None:
                keys = [
                    {
                        "id": k.id, "label": k.label,
                        "polygon": [[round(float(x), 4), round(float(y), 4)] for x, y in self.plane.polygons[k.id]],
                    }
                    for k in self.plane.keys
                ]
            return {"version": self._version, "keys": keys}

    # ── every picture ───────────────────────────────────────────────────────

    def update(
        self,
        hands: List[DetectedHand],
        calibration: Optional[StereoCalibration],
        lock_reason: Optional[str],
        now: float,
    ) -> List[str]:
        """Feed the hands of one picture.

        Args:
            hands: Hands with ``points_cm`` where both cameras see them
            calibration: The calibration the points were measured with
            lock_reason: Why the measured positions must not be used (None = they may)
            now: Time of the picture in seconds

        Returns:
            Key combinations to press, in order ("a", "shift+a", "enter")
        """
        with self._lock:
            if not self.active:
                return []
            self._now = now
            if hands or self._last_hand is None:
                self._last_hand = now
            elif now - self._last_hand > IDLE_CLOSE_S:
                self._close("off", "Closed: no hand was seen for a while.")
                return []

            self._locked = ""
            if lock_reason is not None:
                self._locked = lock_reason
                self._flat.clear()
                self._progress = 0.0
                self._taps.clear()
                return []
            if self.plane is not None and self.plane.calibration is not calibration:
                self._close("placing", "The cameras were calibrated again: lay your hand flat on the table once more.")
            located = [h for h in hands if h.points_cm is not None and h.landmarks]
            if self.state == "placing":
                self._place(located, calibration, now)
                return []
            return self._type(located, now)

    # ── placing ─────────────────────────────────────────────────────────────

    def _place(self, hands: List[DetectedHand], calibration: Optional[StereoCalibration], now: float) -> None:
        if calibration is None:
            return
        if self._flat and now - self._flat[-1][0] > PLACE_MAX_GAP_S:
            self._flat.clear()
        if len(hands) != 1:
            if len(hands) > 1:
                self.hint = "Only one hand, please, until the keyboard is placed."
                self._flat.clear()
            self._progress = 0.0 if not self._flat else self._progress
            return
        points = np.asarray(hands[0].points_cm, dtype=np.float64)
        if points.shape != (21, 3) or not np.all(np.isfinite(points)):
            return
        palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
        reach = np.linalg.norm(points[INDEX_TIP] - points[0]) / max(1e-6, np.linalg.norm(points[9] - points[0]))
        if self._flat:
            moved = np.linalg.norm(palm - np.median(
                [p[[0, 5, 9, 13, 17]].mean(axis=0) for _, p in list(self._flat)[:15]], axis=0))
            if moved > PLACE_MAX_MOVE_CM:
                self._flat.clear()
        if reach < MIN_REACH:
            self._flat.clear()
            self._progress = 0.0
            return
        self._flat.append((now, points))
        held = now - self._flat[0][0]
        self._progress = min(1.0, held / PLACE_HOLD_S)
        if held < PLACE_HOLD_S or len(self._flat) < PLACE_MIN_FRAMES:
            return

        stack = np.array([p for _, p in self._flat])
        self._flat.clear()
        self._progress = 0.0
        plane, why_not = KeyboardPlane.under_hand(
            np.median(stack, axis=0), self._keys, self._key_cm, calibration
        )
        if plane is None:
            self.hint = why_not or ""
            return
        heights = (stack[:, INDEX_TIP] - plane.origin) @ plane.normal
        noise = 1.4826 * float(np.median(np.abs(heights - np.median(heights))))
        if noise > MAX_TIP_NOISE_CM:
            self.hint = (
                f"The height of your fingertip jumps by {noise:.1f} cm; tapping cannot be told from "
                "that. Give the table more light or bring the cameras closer."
            )
            return
        self.plane = plane
        self._tip_noise = noise
        self._begin_check()
        self._version += 1

    # ── checking and typing ─────────────────────────────────────────────────

    def _begin_check(self) -> None:
        self.state = "checking"
        self._targets = check_targets(self._keys)
        self._hits = []
        self._misses = 0
        self._surface = np.array([LANDMARK_HEIGHTS[INDEX_TIP], 0.0, 0.0])
        self.hint = "Check: tap the highlighted key with an index finger. Nothing is typed yet."

    def _surface_at(self, key: Key) -> float:
        x, y = self.plane.place_of(key)
        return float(self._surface @ [1.0, x, y])

    def _type(self, hands: List[DetectedHand], now: float) -> List[str]:
        lift = max(MIN_LIFT_CM, LIFT_NOISE_FACTOR * self._tip_noise)
        for hand_id in [k for k, t in self._tap_seen.items() if now - t > 1.0]:
            self._taps.pop(hand_id, None)
            del self._tap_seen[hand_id]

        pressed: List[str] = []
        for hand in hands:
            tip = np.asarray(hand.points_cm[INDEX_TIP], dtype=np.float64)
            if not np.all(np.isfinite(tip)):
                continue
            spot = tuple(hand.landmarks[INDEX_TIP][:2])
            key = self.plane.key_at(spot)
            detector = self._taps.setdefault(hand.id, TapDetector(lift))
            self._tap_seen[hand.id] = now
            surface = self._surface_at(key) if key else math.inf  # beside the keys: no tap
            tolerance = TOLERANCE_CHECK_CM if self.state == "checking" else TOLERANCE_CM
            tap = detector.update(self.plane.height_of(tip), surface, tolerance, spot, now)
            if tap is None:
                continue
            height, spot = tap
            key = self.plane.key_at(spot)
            if key is None:
                continue
            self._last_key = {"id": key.id, "at": now}
            if self.state == "checking":
                self._check(key, height)
                if self.plane is None:
                    return []  # to be placed again: nothing left to compare the other hand with
            else:
                # The surface follows slowly, e.g. when the fingers are held differently
                # (but not far, or wrong taps would make more wrong taps count)
                moved = self._surface[0] + 0.1 * (height - self._surface_at(key))
                self._surface[0] = min(max(moved, self._checked_height - MAX_SURFACE_SHIFT_CM),
                                       self._checked_height + MAX_SURFACE_SHIFT_CM)
                pressed += self._press(key)
        return pressed

    def _check(self, key: Key, height: float) -> None:
        if key.id != self._targets[0]:
            self._misses += 1
            if self._misses > MAX_MISSES:
                self._close("placing", "The taps did not land on the highlighted keys. "
                                       "Lay your hand flat on the table again.")
            else:
                self.hint = f"That was read as “{key.label}”. Tap the highlighted key."
            return
        self._hits.append((*self.plane.place_of(key), height))
        self._targets.pop(0)
        self.hint = "Check: tap the highlighted key with an index finger. Nothing is typed yet."
        if self._targets:
            return
        # The surface the taps ended on: the table as the fingertips meet it
        hits = np.array(self._hits)
        middle = hits[:, :2].mean(axis=0)
        design = np.column_stack([np.ones(len(hits)), hits[:, :2] - middle])
        # Least squares that prefers a level surface
        prior = np.diag([0.0, 1.0, 1.0]) * (TAP_ERROR_CM / SURFACE_SLOPE_CM) ** 2
        surface = np.linalg.solve(design.T @ design + prior, design.T @ hits[:, 2])
        error = float(np.sqrt(np.mean((design @ surface - hits[:, 2]) ** 2)))
        if error > MAX_SURFACE_ERROR_CM:
            self._close("placing", f"The taps ended at heights that differ by {error:.1f} cm. "
                                   "Lay your hand flat on the table again.")
            return
        surface[0] -= surface[1:] @ middle
        self._surface = surface
        self._checked_height = float(surface[0])
        self.state = "typing"
        self.hint = "Ready: tap with your index fingers."

    def _press(self, key: Key) -> List[str]:
        if key.id == "shift":
            self._shift = not self._shift
            return []
        combo = f"shift+{key.combo}" if self._shift else key.combo
        self._shift = False
        return [combo]
