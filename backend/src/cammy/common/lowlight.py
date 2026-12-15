"""Brightness correction for dim light, applied before detection.

``camera.keep_framerate`` keeps 30 fps in the dark, at the price of a darker
image, and detectors lose hands in dark frames. This brightens the frame that
goes to the detectors (the preview stream and recordings stay untouched):
a gamma curve that lifts the average towards a target, and local contrast
(CLAHE) on the luminance. The gain follows the scene brightness smoothly, so
it does not flicker, and bright frames pass through untouched.

CODEMAP:
- LowLightEnhancer: process(frame) -> frame
"""

from typing import Optional

import cv2
import numpy as np


class LowLightEnhancer:
    def __init__(
        self,
        mode: str = "auto",
        threshold: float = 80.0,
        target: float = 100.0,
        smoothing: float = 0.15,
    ) -> None:
        """
        Args:
            mode: "auto" (only when dark), "on" (always) or "off".
            threshold: Frames with a mean brightness (0-255) above this are
                left alone in "auto" mode.
            target: Brightness the gamma curve aims for.
            smoothing: Weight of the newest frame in the brightness average.
        """
        self.mode = mode if mode in ("auto", "on", "off") else "auto"
        self._threshold = threshold
        self._target = target
        self._alpha = smoothing
        self._mean: Optional[float] = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._lut_cache: dict = {}

    @property
    def smoothed_brightness(self) -> Optional[float]:
        return self._mean

    def _gamma_lut(self, gamma: float) -> np.ndarray:
        key = round(gamma, 2)
        lut = self._lut_cache.get(key)
        if lut is None:
            lut = (np.power(np.arange(256) / 255.0, key) * 255.0).astype(np.uint8)
            if len(self._lut_cache) > 64:
                self._lut_cache.clear()
            self._lut_cache[key] = lut
        return lut

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Return the frame brightened for detection (the input if no boost is needed)."""
        if self.mode == "off" or frame is None or frame.size == 0:
            return frame
        # Brightness from a small version of the frame: cheap
        small = frame[::8, ::8]
        mean = float(small.mean())
        self._mean = mean if self._mean is None else (1 - self._alpha) * self._mean + self._alpha * mean
        if self.mode == "auto" and self._mean >= self._threshold:
            return frame

        avg = max(self._mean, 1.0)
        gamma = float(np.clip(np.log(self._target / 255.0) / np.log(avg / 255.0), 0.35, 1.0))
        out = cv2.LUT(frame, self._gamma_lut(gamma))
        # Local contrast on the luminance only (keeps colours)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
