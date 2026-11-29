"""Camera capture module for reading video frames from camera.

This module handles:
- Camera device discovery and selection
- Video frame capture with threading
- Frame preprocessing (resize, histogram equalization)
- Graceful camera error handling

CODEMAP:
- CameraCapture: Main class for capturing from a camera device
- CameraReader: Thread-based camera reader
- get_available_cameras(): Discover available camera devices
"""

import threading
import time
from pathlib import Path
from typing import Optional, List, Callable, Any
from dataclasses import dataclass

import cv2
import numpy as np

from .common.logging import setup_logger
from .common.queue import ThreadSafeQueue
from .common.metrics import SystemMetrics, LatencyTracker
from .common.types import CameraFrame
from .common.config import CameraConfig


logger = setup_logger(__name__)


@dataclass
class CameraInfo:
    """Information about an available camera."""

    index: int
    name: str
    available: bool


def get_available_cameras() -> List[CameraInfo]:
    """Discover available camera devices.

    Returns:
        List of CameraInfo for each potential camera index
    """
    cameras = []
    for i in range(5):  # Check first 5 indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            cameras.append(CameraInfo(index=i, name=f"Camera {i}", available=ret))
            cap.release()
        else:
            cameras.append(CameraInfo(index=i, name=f"Camera {i}", available=False))
    return [c for c in cameras if c.available]


def list_camera_devices() -> List[CameraInfo]:
    """List capture-capable cameras without opening them.

    On Linux this reads /sys/class/video4linux (one capture node per physical
    camera; the odd-numbered nodes are metadata streams). Falls back to
    probing indices with OpenCV elsewhere.
    """
    sysfs = Path("/sys/class/video4linux")
    if sysfs.is_dir():
        cameras = []
        for node in sorted(sysfs.glob("video*"), key=lambda p: int(p.name[5:])):
            try:
                if (node / "index").read_text().strip() != "0":
                    continue
                name = (node / "name").read_text().strip()
                cameras.append(CameraInfo(index=int(node.name[5:]), name=f"{name} (/dev/{node.name})", available=True))
            except (OSError, ValueError):
                continue
        return cameras
    return get_available_cameras()


class CameraReader(threading.Thread):
    """Thread-based camera reader for continuous frame capture.

    This runs in a separate thread to ensure frames are captured
    at the target FPS without blocking the main pipeline.
    """

    def __init__(
        self,
        device_index: int = 0,
        target_fps: int = 30,
        frame_queue: Optional[ThreadSafeQueue] = None,
        metrics: Optional[SystemMetrics] = None,
    ):
        """Initialize the camera reader.

        Args:
            device_index: Camera device index
            target_fps: Target frames per second
            frame_queue: Queue to put frames into
            metrics: System metrics for tracking
        """
        super().__init__(daemon=True, name="CameraReader")
        self._device_index = device_index
        self._target_fps = target_fps
        self._frame_queue = frame_queue or ThreadSafeQueue(maxsize=2, name="frames")
        self._metrics = metrics
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        # Persistent cancel signal: survives a slow VideoCapture() open, unlike _running
        self._stop_event = threading.Event()
        self._frame_time = 1.0 / target_fps
        self._latest_frame: Optional[CameraFrame] = None
        self._latest_frame_lock = threading.Condition()

    def run(self) -> None:
        """Main capture loop running in thread."""
        self._cap = cv2.VideoCapture(self._device_index)

        if self._stop_event.is_set():
            # Cancelled while the (possibly slow) open was in progress
            self._cap.release()
            logger.info(f"Camera {self._device_index} open cancelled")
            return

        if not self._cap.isOpened():
            logger.error(f"Cannot open camera {self._device_index}")
            self._cap.release()
            return

        # Configure camera
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, self._target_fps)

        self._running = True
        logger.info(f"Camera reader started for device {self._device_index}")

        while self._running and not self._stop_event.is_set():
            with LatencyTracker(self._metrics or SystemMetrics(), "capture"):
                ret, frame = self._cap.read()

                if not ret:
                    logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue

                # Wrap in CameraFrame and put on queue
                camera_frame = CameraFrame(
                    frame=frame,
                    timestamp=time.time(),
                    width=frame.shape[1],
                    height=frame.shape[0],
                )

                # Always update the latest-frame cache (non-destructive, used by MJPEG stream)
                with self._latest_frame_lock:
                    self._latest_frame = camera_frame
                    self._latest_frame_lock.notify_all()

                # Non-blocking put - drop frame if queue is full
                if not self._frame_queue.put_nowait(camera_frame):
                    logger.debug("Frame queue full, dropping frame")

                if self._metrics:
                    self._metrics.record_fps()

                # Sleep to maintain target FPS
                time.sleep(self._frame_time)

        self._cap.release()
        logger.info("Camera reader stopped")

    def stop(self) -> None:
        """Stop the camera reader (also cancels a pending open)."""
        self._stop_event.set()
        self._running = False

    def is_running(self) -> bool:
        """Check if reader is running."""
        return self._running and not self._stop_event.is_set()

    def peek_latest_frame(self) -> Optional[CameraFrame]:
        """Return the most recent frame without consuming it from the queue."""
        with self._latest_frame_lock:
            return self._latest_frame

    def wait_for_new_frame(
        self, previous: Optional[CameraFrame], timeout: float
    ) -> Optional[CameraFrame]:
        """Block until a frame newer than ``previous`` arrives; None on timeout."""
        with self._latest_frame_lock:
            self._latest_frame_lock.wait_for(
                lambda: self._latest_frame is not previous, timeout=timeout
            )
            frame = self._latest_frame
        return None if frame is previous else frame

    @property
    def frame_queue(self) -> ThreadSafeQueue:
        """Get the frame queue."""
        return self._frame_queue


class CameraCapture:
    """High-level camera capture interface.

    Manages camera reader thread and provides frame access.
    """

    def __init__(self, config: Optional[CameraConfig] = None):
        """Initialize camera capture.

        Args:
            config: Camera configuration
        """
        self._config = config or CameraConfig()
        self._reader: Optional[CameraReader] = None
        self._metrics = SystemMetrics()
        self._frame_queue: Optional[ThreadSafeQueue] = None
        self._error: Optional[str] = None
        # Serializes start/stop/set_device so only one reader owns capture
        self._lock = threading.RLock()

    def start(self) -> bool:
        """Start camera capture.

        Returns:
            True if successful, False otherwise
        """
        with self._lock:
            return self._start_locked()

    def _start_locked(self) -> bool:
        try:
            self._frame_queue = ThreadSafeQueue(maxsize=2, name="camera_frames")
            self._reader = CameraReader(
                device_index=self._config.device_index,
                target_fps=self._config.fps,
                frame_queue=self._frame_queue,
                metrics=self._metrics,
            )
            self._reader.start()
            self._error = None
            logger.info("Camera capture started")
            return True
        except Exception as e:
            self._error = str(e)
            logger.error(f"Failed to start camera: {e}")
            return False

    def stop(self) -> None:
        """Stop camera capture."""
        with self._lock:
            if self._reader:
                self._reader.stop()
                self._reader.join(timeout=2.0)
                self._reader = None
            logger.info("Camera capture stopped")

    def get_frame(
        self, block: bool = True, timeout: float = 1.0
    ) -> Optional[CameraFrame]:
        """Get a frame from the capture.

        Args:
            block: Whether to block if no frame available
            timeout: Timeout in seconds

        Returns:
            CameraFrame if available, None otherwise
        """
        # Snapshot: a concurrent camera switch may replace the queue
        queue = self._frame_queue
        if queue is None:
            return None

        try:
            return queue.get(block=block, timeout=timeout)
        except:
            return None

    def get_latest_frame(self) -> Optional[CameraFrame]:
        """Get the most recent frame without consuming it from the processing queue.

        Safe to call from the MJPEG stream — does not starve face/hand pipelines.
        """
        reader = self._reader  # snapshot: a concurrent switch may clear it
        if reader is None:
            return None
        return reader.peek_latest_frame()

    def wait_for_new_frame(
        self, previous: Optional[CameraFrame], timeout: float = 0.1
    ) -> Optional[CameraFrame]:
        """Block until a frame newer than ``previous`` is available (None on timeout)."""
        reader = self._reader
        if reader is None:
            time.sleep(timeout)
            return None
        return reader.wait_for_new_frame(previous, timeout)

    def get_available_cameras(self) -> List[CameraInfo]:
        """Get list of available cameras."""
        return list_camera_devices()

    @property
    def device_index(self) -> int:
        """Index of the camera currently selected."""
        return self._config.device_index

    def set_device(self, device_index: int) -> bool:
        """Switch to another camera, restarting capture.

        Falls back to the previous camera if the new one cannot be opened.
        """
        with self._lock:  # serialize the whole switch, including rollback
            previous = self._config.device_index
            self.stop()
            self._config.device_index = device_index
            self.start()
            # The reader opens the device in its thread; give it a moment.
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if self.is_running():
                    return True
                time.sleep(0.05)
            logger.error(f"Camera {device_index} failed to open, reverting to {previous}")
            self.stop()
            self._config.device_index = previous
            self.start()
            return False

    def get_error(self) -> Optional[str]:
        """Get last error message."""
        return self._error

    def is_running(self) -> bool:
        """Check if capture is running."""
        reader = self._reader  # snapshot: a concurrent switch may clear it
        return reader is not None and reader.is_running()

    @property
    def metrics(self) -> SystemMetrics:
        """Get metrics."""
        return self._metrics


def create_camera_capture(
    device_index: int = 0,
    target_fps: int = 30,
) -> CameraCapture:
    """Factory function to create camera capture.

    Args:
        device_index: Camera device index
        target_fps: Target FPS

    Returns:
        Configured CameraCapture instance
    """
    config = CameraConfig(device_index=device_index, fps=target_fps)
    return CameraCapture(config)
