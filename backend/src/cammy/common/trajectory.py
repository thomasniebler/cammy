"""Fingertip trajectory tracking for the pointer.

A constant-velocity Kalman filter per axis, used for what a plain low-pass
filter cannot do:

- **Gating:** a measurement far from where the track predicts the finger to be
  (a landmark glitch, a mis-tracked frame) is not followed. If the new place
  persists for a few frames it is accepted as a real jump.
- **Coasting:** when the hand is not seen, the track keeps moving along its
  velocity, which decays, so a short dropout does not freeze or jerk the cursor.
- **Lookahead:** the position a short time ahead, from the estimated velocity,
  cancels part of the camera-to-cursor delay.

CODEMAP:
- FingerTracker: 2D track with update() / coast() / predicted()
"""

import math
from typing import Optional, Tuple


class _Axis:
    """Position/velocity Kalman filter for one axis."""

    def __init__(self, pos: float, meas_var: float) -> None:
        self.pos = pos
        self.vel = 0.0
        self._meas_var = meas_var
        # Covariance [[p00, p01], [p01, p11]]; velocity is unknown at the start
        self.p00 = meas_var
        self.p01 = 0.0
        self.p11 = 0.25  # a finger starts about at rest: speed std ~0.5 frame/s

    def predict(self, dt: float, accel_var: float, vel_decay: float = 1.0) -> None:
        self.pos += self.vel * dt
        self.vel *= vel_decay
        # Process noise of a constant-velocity model driven by random acceleration
        q00, q01, q11 = accel_var * dt ** 3 / 3, accel_var * dt ** 2 / 2, accel_var * dt
        p00 = self.p00 + dt * (2 * self.p01 + dt * self.p11) + q00
        p01 = self.p01 + dt * self.p11 + q01
        self.p00, self.p01, self.p11 = p00, p01, self.p11 + q11

    def innovation_var(self) -> float:
        return self.p00 + self._meas_var

    def update(self, z: float) -> None:
        s = self.innovation_var()
        k0, k1 = self.p00 / s, self.p01 / s
        y = z - self.pos
        self.pos += k0 * y
        self.vel += k1 * y
        p00, p01, p11 = self.p00, self.p01, self.p11
        self.p00 = (1 - k0) * p00
        self.p01 = (1 - k0) * p01
        self.p11 = p11 - k1 * p01


class FingerTracker:
    """Track a 2D point (normalised camera coordinates) over time."""

    def __init__(
        self,
        meas_noise: float = 0.004,
        accel_rest: float = 1.0,
        accel_move: float = 40.0,
        move_speed: float = 1.2,
        still_speed: float = 0.45,
        gate_dist: float = 0.05,
        gate_frames: int = 3,
        coast_decay_s: float = 0.15,
    ) -> None:
        """
        Args:
            meas_noise: Standard deviation of the landmark jitter (frame units).
            accel_rest: Acceleration the track allows at rest (frame units/s^2).
                Low = steady cursor.
            accel_move: Acceleration it allows once the finger moves at
                ``move_speed`` or faster. High = follows turns and sprints.
            move_speed: Speed (frame units/s) at which ``accel_move`` is reached.
            still_speed: Speeds below this count as standing still. The speed
                estimate of a resting finger is noise (about 0.3-0.7); it must
                not switch the track into its loose, jittery mode.
            gate_dist: A measurement farther than this (frame units) from where
                the track predicts the finger is an outlier. Grows with speed.
            gate_frames: Outlier frames in a row (at about the same place)
                after which the track jumps there instead of ignoring them.
            coast_decay_s: Time constant of the velocity while coasting.
        """
        self._r = meas_noise ** 2
        self._accel_rest = accel_rest
        self._accel_move = accel_move
        self._move_speed = move_speed
        self._still_speed = still_speed
        self._gate_dist = gate_dist
        self._gate_frames = gate_frames
        self._max_step = 0.15  # largest believable move between two frames (frame widths)
        self._coast_decay_s = coast_decay_s
        self._axes: Optional[Tuple[_Axis, _Axis]] = None
        self._last_t: Optional[float] = None
        self._last_meas_t = 0.0
        self._outliers = 0
        self._last_outlier: Optional[Tuple[float, float, float]] = None  # x, y, t
        # What the last update()/coast() did: start, ok, rejected, coast (for debug views)
        self.last_status = ""

    @property
    def active(self) -> bool:
        return self._axes is not None

    def reset(self) -> None:
        self._axes = None
        self._last_t = None
        self._outliers = 0
        self._last_outlier = None

    @property
    def position(self) -> Optional[Tuple[float, float]]:
        if self._axes is None:
            return None
        return self._axes[0].pos, self._axes[1].pos

    @property
    def velocity(self) -> Tuple[float, float]:
        if self._axes is None:
            return (0.0, 0.0)
        return self._axes[0].vel, self._axes[1].vel

    @property
    def speed(self) -> float:
        vx, vy = self.velocity
        return math.hypot(vx, vy)

    def _motion_weight(self, speed: float) -> float:
        """0 while still, 1 at full speed, smooth in between (dead zone below ``still_speed``)."""
        span = max(self._move_speed - self._still_speed, 1e-6)
        return min(1.0, max(0.0, (speed - self._still_speed) / span)) ** 2

    def _start(self, x: float, y: float, t: float) -> None:
        self._axes = (_Axis(x, self._r), _Axis(y, self._r))
        self._last_t = t
        self._last_meas_t = t
        self._outliers = 0
        self._last_outlier = None

    def _advance(self, axes: Tuple[_Axis, _Axis], t: float, decay_s: Optional[float] = None) -> None:
        dt = max(t - (self._last_t if self._last_t is not None else t), 0.0)
        dt = min(dt, 0.25)  # a long pause is not a smooth motion
        self._last_t = t
        if dt <= 0:
            return
        decay = math.exp(-dt / decay_s) if decay_s else 1.0
        # Quiet while the finger rests, loose while it moves
        w = self._motion_weight(self.speed)
        accel = self._accel_rest + (self._accel_move - self._accel_rest) * w
        for axis in axes:
            axis.predict(dt, accel * accel, decay)

    def update(self, x: float, y: float, t: float) -> Tuple[float, float]:
        """Feed a measurement; returns the filtered position."""
        if self._axes is None or self._last_t is None or t <= self._last_t:
            self._start(x, y, t)
            self.last_status = "start"
            return x, y
        if t - self._last_t > 0.5:
            self._start(x, y, t)  # lost for too long: this is a new track
            self.last_status = "start"
            return x, y

        ax, ay = self._axes
        self._advance(self._axes, t)
        gap = t - self._last_meas_t  # longer since the last real measurement
        gate = self._gate_dist + 2.0 * self.speed * gap
        if math.hypot(x - ax.pos, y - ay.pos) > gate:
            # Does the outlier belong to the previous one? Then the finger really went
            # there: either it is still about at the same place, or it keeps moving the
            # same way (a fast sweep is farther than the gate from the frozen track on
            # every frame, but each step continues the last one).
            prev = self._last_outlier
            consistent = False
            if prev is not None:
                step = math.hypot(x - prev[0], y - prev[1])
                away = (prev[0] - ax.pos, prev[1] - ay.pos)
                forward = (x - prev[0]) * away[0] + (y - prev[1]) * away[1] > 0
                consistent = step < self._gate_dist or (forward and step < self._max_step)
            self._outliers = self._outliers + 1 if consistent else 1
            self._last_outlier = (x, y, t)
            if self._outliers >= self._gate_frames:
                self._start(x, y, t)
                if prev is not None and t > prev[2]:
                    # keep the speed the finger had, so the gate opens up for the next steps
                    dt = t - prev[2]
                    self._axes[0].vel = (x - prev[0]) / dt
                    self._axes[1].vel = (y - prev[1]) / dt
                self.last_status = "start"
                return x, y
            self.last_status = "rejected"
            return ax.pos, ay.pos  # ignore it: keep the prediction
        self._outliers = 0
        self._last_outlier = None
        self._last_meas_t = t
        ax.update(x)
        ay.update(y)
        self.last_status = "ok"
        return ax.pos, ay.pos

    def coast(self, t: float) -> Optional[Tuple[float, float]]:
        """No measurement this frame: advance along the track (velocity fades)."""
        if self._axes is None or self._last_t is None or t <= self._last_t:
            return self.position
        self._advance(self._axes, t, self._coast_decay_s)
        self.last_status = "coast"
        return self.position

    def predicted(self, lookahead_s: float) -> Optional[Tuple[float, float]]:
        """Position ``lookahead_s`` ahead of the track.

        The lookahead fades in with speed (not at all while still): the velocity
        estimate of a resting finger is noise and would only add jitter.
        """
        if self._axes is None:
            return None
        ax, ay = self._axes
        h = lookahead_s * self._motion_weight(self.speed)
        return ax.pos + ax.vel * h, ay.pos + ay.vel * h
