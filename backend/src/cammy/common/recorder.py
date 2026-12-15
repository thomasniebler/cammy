"""Opt-in recording of camera frames next to the pointer samples.

Set ``CAMMY_POINTER_LOG=/path/run.csv`` (pointer samples, see
``MouseControlAction``) and ``CAMMY_RECORD_VIDEO=1`` to also get:

- ``/path/run.mp4``: the frames the hand tracker saw. To spare the disk, only
  frames within 1 s of a visible hand are written, and recording stops after
  ``CAMMY_RECORD_MAX_SECONDS`` of footage (default 120, about 20-40 MB)
- ``/path/run.frames.csv``: one row per video frame:
  ``frame,t_monotonic,gesture,fingertip_x,fingertip_y`` (the same clock as the
  pointer samples, so a path can be replayed against its video)

The video shows the user's face and room: it is only written when asked for,
and only to the path given.

CODEMAP:
- SessionRecorder: write_frame() / close()
"""

import os
import threading
from typing import Optional

import cv2
import numpy as np

from .logging import setup_logger

logger = setup_logger(__name__)


class SessionRecorder:
    """Write frames to an MP4 and a per-frame CSV."""

    HAND_PADDING_S = 1.0

    def __init__(
        self, pointer_log_path: str, fps: float = 30.0, max_seconds: Optional[float] = None
    ) -> None:
        base, _ = os.path.splitext(pointer_log_path)
        self._video_path = base + ".mp4"
        self._fps = fps
        if max_seconds is None:
            max_seconds = float(os.environ.get("CAMMY_RECORD_MAX_SECONDS", "120"))
        self._max_frames = int(max_seconds * fps)
        self._last_hand_t = float("-inf")
        self._full_logged = False
        self._writer: Optional[cv2.VideoWriter] = None
        self._lock = threading.Lock()
        self._frame_no = 0
        self._csv = open(base + ".frames.csv", "w", buffering=1)  # replaced together with the MP4
        self._csv.write("frame,t_monotonic,gesture,fingertip_x,fingertip_y\n")
        logger.info(f"Recording camera frames to {self._video_path}")

    def write_frame(
        self,
        frame: np.ndarray,
        t_monotonic: float,
        gesture: str = "",
        fingertip: Optional[tuple] = None,
    ) -> None:
        """Record a frame if a hand is (or just was) in view and there is room left."""
        if gesture or fingertip is not None:
            self._last_hand_t = t_monotonic
        if t_monotonic - self._last_hand_t > self.HAND_PADDING_S:
            return
        with self._lock:
            if self._frame_no >= self._max_frames:
                if not self._full_logged:
                    self._full_logged = True
                    logger.info(f"Recording limit reached ({self._frame_no} frames); not writing more")
                return
            if self._writer is None:
                h, w = frame.shape[:2]
                self._writer = cv2.VideoWriter(
                    self._video_path, cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h)
                )
            self._writer.write(frame)
            fx, fy = ("", "") if fingertip is None else (f"{fingertip[0]:.5f}", f"{fingertip[1]:.5f}")
            self._csv.write(f"{self._frame_no},{t_monotonic:.4f},{gesture},{fx},{fy}\n")
            self._frame_no += 1

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            self._csv.close()
