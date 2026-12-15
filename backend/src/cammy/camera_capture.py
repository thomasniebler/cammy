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

import os
import struct
import threading
import time
from pathlib import Path
from typing import Optional, List, Callable, Any
from dataclasses import dataclass

try:  # POSIX only: the V4L2 frame-rate policy is an optimisation, never a requirement
    import fcntl
except ImportError:  # Windows
    fcntl = None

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


# V4L2 control ids / ioctls (linux/videodev2.h, linux/v4l2-controls.h)
_VIDIOC_S_CTRL = 0xC008561C
_V4L2_CID_EXPOSURE_AUTO = 0x009A0901
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903  # "exposure_dynamic_framerate"
_V4L2_EXPOSURE_APERTURE_PRIORITY = 3  # automatic exposure


def _set_v4l2_control(fd: int, control_id: int, value: int) -> bool:
    if fcntl is None:
        return False
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, struct.pack("Ii", control_id, value))
        return True
    except OSError:
        return False


def apply_framerate_policy(device_index: int, keep_framerate: bool) -> bool:
    """Stop (or allow) the camera trading frame rate for brightness.

    With auto exposure, most UVC webcams lower their frame rate in dim light
    (``exposure_dynamic_framerate``): a 30 fps laptop camera then delivers
    10 fps. ``keep_framerate=True`` turns that off: the frame rate stays put
    and the image is darker instead. OpenCV cannot reach this control, so it
    is set with a V4L2 ioctl. Cameras remember controls between opens, so the
    value is always written, not only when it is on.

    Returns:
        True if the control was written (False: not Linux/V4L2, or the camera
        does not have it - the camera is then left as it is).
    """
    if fcntl is None:
        return False  # not Linux: nothing to set
    try:
        fd = os.open(f"/dev/video{device_index}", os.O_RDWR)
    except OSError:
        return False
    try:
        # A previous run (or app) may have left the camera in manual exposure
        _set_v4l2_control(fd, _V4L2_CID_EXPOSURE_AUTO, _V4L2_EXPOSURE_APERTURE_PRIORITY)
        return _set_v4l2_control(
            fd, _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0 if keep_framerate else 1
        )
    finally:
        os.close(fd)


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
        width: int = 640,
        height: int = 480,
        keep_framerate: bool = True,
    ):
        """Initialize the camera reader.

        Args:
            device_index: Camera device index
            target_fps: Target frames per second
            frame_queue: Queue to put frames into
            metrics: System metrics for tracking
            width: Requested frame width
            height: Requested frame height
            keep_framerate: Do not let auto exposure lower the frame rate
        """
        super().__init__(daemon=True, name="CameraReader")
        self._device_index = device_index
        self._target_fps = target_fps
        self._width = width
        self._height = height
        self._keep_framerate = keep_framerate
        self._frame_queue = frame_queue or ThreadSafeQueue(maxsize=2, name="frames")
        self._metrics = metrics
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        # Persistent cancel signal: survives a slow VideoCapture() open, unlike _running
        self._stop_event = threading.Event()
        self._frame_time = 1.0 / target_fps
        self._latest_frame: Optional[CameraFrame] = None
        self._latest_frame_lock = threading.Lock()
        # Wakes consumers blocked in wait_for_frame() as soon as a frame lands
        self._frame_ready = threading.Condition(self._latest_frame_lock)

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

        # Configure camera. MJPG first: raw YUYV is limited by USB bandwidth
        # (and often to a lower frame rate) on many webcams.
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if apply_framerate_policy(self._device_index, self._keep_framerate):
            logger.info(
                "Camera frame rate %s under auto exposure"
                % ("kept constant" if self._keep_framerate else "may drop in dim light")
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._target_fps)
        # Two buffers: the driver can fill one while we read the other. A single
        # buffer halves the frame rate (30 -> 15 fps measured on a laptop webcam).
        # Staleness is not a concern: this loop always reads, and consumers take
        # only the newest frame.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        self._running = True
        logger.info(f"Camera reader started for device {self._device_index}")

        while self._running and not self._stop_event.is_set():
            loop_start = time.perf_counter()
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

                # Publish as the latest frame and wake every waiting consumer
                with self._frame_ready:
                    self._latest_frame = camera_frame
                    self._frame_ready.notify_all()

                # Legacy queue: keep only the newest frames (drop the oldest)
                if not self._frame_queue.put_nowait(camera_frame):
                    try:
                        self._frame_queue.get_nowait()
                    except Exception:
                        pass
                    self._frame_queue.put_nowait(camera_frame)

                if self._metrics:
                    self._metrics.record_fps()

            # cap.read() already blocks until the camera delivers a frame, so
            # only sleep off whatever is left of the frame interval (if any).
            remaining = self._frame_time - (time.perf_counter() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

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

    def wait_for_frame(
        self, after_timestamp: float = 0.0, timeout: float = 1.0
    ) -> Optional[CameraFrame]:
        """Block until a frame newer than ``after_timestamp`` is available.

        Non-destructive: every caller gets the newest frame, so several
        consumers (face, hand) never take frames away from each other and never
        work on a backlog of old ones.

        Returns:
            The newest frame, or None on timeout.
        """
        with self._frame_ready:
            self._frame_ready.wait_for(
                lambda: self._latest_frame is not None
                and self._latest_frame.timestamp > after_timestamp,
                timeout=timeout,
            )
            frame = self._latest_frame
        if frame is None or frame.timestamp <= after_timestamp:
            return None
        return frame

    @property
    def frame_queue(self) -> ThreadSafeQueue:
        """Get the frame queue."""
        return self._frame_queue


class CameraCapture:
    """High-level camera capture interface.

    Manages camera reader thread and provides frame access.
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        metrics: Optional[SystemMetrics] = None,
    ):
        """Initialize camera capture.

        Args:
            config: Camera configuration
            metrics: Shared system metrics (own instance if omitted)
        """
        self._config = config or CameraConfig()
        self._reader: Optional[CameraReader] = None
        self._metrics = metrics or SystemMetrics()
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
                width=self._config.width,
                height=self._config.height,
                keep_framerate=self._config.keep_framerate,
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

    def get_fresh_frame(
        self, after_timestamp: float = 0.0, timeout: float = 1.0
    ) -> Optional[CameraFrame]:
        """Wait for a frame newer than ``after_timestamp`` (None on timeout).

        Each consumer passes the timestamp of the frame it processed last and
        always gets the newest one; frames are shared, not consumed.
        """
        reader = self._reader  # snapshot: a concurrent switch may clear it
        if reader is None:
            time.sleep(min(timeout, 0.05))
            return None
        return reader.wait_for_frame(after_timestamp, timeout)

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
    width: int = 640,
    height: int = 480,
    metrics: Optional[SystemMetrics] = None,
    keep_framerate: bool = True,
) -> CameraCapture:
    """Factory function to create camera capture.

    Args:
        device_index: Camera device index
        target_fps: Target FPS
        width: Requested frame width
        height: Requested frame height
        metrics: Shared system metrics
        keep_framerate: Do not let auto exposure lower the frame rate in dim light

    Returns:
        Configured CameraCapture instance
    """
    config = CameraConfig(
        device_index=device_index, fps=target_fps, width=width, height=height,
        keep_framerate=keep_framerate,
    )
    return CameraCapture(config, metrics=metrics)
