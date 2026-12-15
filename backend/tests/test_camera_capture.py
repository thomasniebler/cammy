"""Unit tests for camera_capture module."""

import unittest
import tempfile
import threading
import time
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from cammy.camera_capture import (
    get_available_cameras,
    CameraCapture,
    CameraReader,
    CameraInfo,
    CameraFrame,
    create_camera_capture,
)
from tests.common import (
    create_test_frame,
    MockCamera,
    assert_frame_valid,
)


class TestGetAvailableCameras(unittest.TestCase):
    """Tests for get_available_cameras."""

    def test_get_available_cameras(self):
        """Test camera discovery."""
        # This will return available cameras on the system
        cameras = get_available_cameras()

        # Should return a list
        self.assertIsInstance(cameras, list)

        # Each should be CameraInfo
        for camera in cameras:
            self.assertIsInstance(camera, CameraInfo)
            self.assertIsInstance(camera.index, int)


class TestCameraInfo(unittest.TestCase):
    """Tests for CameraInfo."""

    def test_create(self):
        """Test CameraInfo creation."""
        info = CameraInfo(index=0, name="Test Camera", available=True)

        self.assertEqual(info.index, 0)
        self.assertEqual(info.name, "Test Camera")
        self.assertTrue(info.available)


class TestCameraFrame(unittest.TestCase):
    """Tests for CameraFrame."""

    def test_create(self):
        """Test CameraFrame creation."""
        frame_data = create_test_frame()
        cam_frame = CameraFrame(
            frame=frame_data,
            timestamp=time.time(),
            width=640,
            height=480,
        )

        assert_frame_valid(cam_frame.frame)
        self.assertEqual(cam_frame.width, 640)
        self.assertEqual(cam_frame.height, 480)


class TestCreateCameraCapture(unittest.TestCase):
    """Tests for create_camera_capture factory."""

    def test_create_default(self):
        """Test default creation."""
        capture = create_camera_capture()
        self.assertIsInstance(capture, CameraCapture)

    def test_create_with_params(self):
        """Test creation with parameters."""
        capture = create_camera_capture(device_index=1, target_fps=15)

        self.assertIsInstance(capture, CameraCapture)


class TestCameraCapture(unittest.TestCase):
    """Tests for CameraCapture."""

    def test_create(self):
        """Test CameraCapture creation."""
        capture = CameraCapture()
        self.assertIsNone(capture.get_error())
        self.assertFalse(capture.is_running())

    def test_start_stop(self):
        """Test start and stop."""
        capture = create_camera_capture()

        # Try to start (may fail if no camera)
        # Just verify methods work without error
        result = capture.start()

        # Cleanup
        capture.stop()

        # Result depends on camera availability
        # Just verify stop doesn't error
        self.assertFalse(capture.is_running())


class TestCameraReader(unittest.TestCase):
    """Tests for CameraReader."""

    def test_create(self):
        """Test CameraReader creation."""
        reader = CameraReader(device_index=0, target_fps=10)

        self.assertEqual(reader._device_index, 0)
        self.assertEqual(reader._target_fps, 10)
        self.assertFalse(reader.is_running())

    def test_frame_queue(self):
        """Test frame queue."""
        reader = CameraReader(device_index=0, target_fps=10)

        self.assertIsNotNone(reader.frame_queue)
        self.assertEqual(reader.frame_queue.name, "frames")


if __name__ == "__main__":
    unittest.main()


class TestListCameraDevices(unittest.TestCase):
    """Tests for list_camera_devices (sysfs-based, non-intrusive)."""

    def test_returns_capture_nodes_with_names(self):
        from cammy.camera_capture import list_camera_devices

        cams = list_camera_devices()
        for c in cams:
            self.assertIsInstance(c.index, int)
            self.assertTrue(c.name)


class TestDetectedHandFingertip(unittest.TestCase):
    def test_fingertip_present_for_all_gestures(self):
        from cammy.common.types import DetectedHand, GestureType

        lm = [[0.1 * i, 0.05 * i, 0.0] for i in range(21)]
        for g in (GestureType.POINTING, GestureType.FIST):
            d = DetectedHand(gesture=g, landmarks=lm).to_dict()
            self.assertIn("fingertip", d)


class TestFrameratePolicy(unittest.TestCase):
    """apply_framerate_policy writes V4L2 controls and never raises."""

    def _run(self, keep, ioctl_side_effect=None):
        from unittest import mock
        from cammy import camera_capture as cc

        with mock.patch.object(cc.os, "open", return_value=99) as op, \
             mock.patch.object(cc.os, "close") as cl, \
             mock.patch.object(cc.fcntl, "ioctl", side_effect=ioctl_side_effect) as io:
            result = cc.apply_framerate_policy(0, keep)
        return result, op, cl, io

    def test_keep_framerate_disables_dynamic_framerate(self):
        import struct
        result, op, cl, io = self._run(True)
        self.assertTrue(result)
        op.assert_called_once()
        cl.assert_called_once_with(99)
        calls = {struct.unpack("Ii", c.args[2]) for c in io.call_args_list}
        self.assertIn((0x009A0903, 0), calls)  # exposure_dynamic_framerate off
        self.assertIn((0x009A0901, 3), calls)  # back to automatic exposure

    def test_allow_drop_writes_one(self):
        import struct
        _, _, _, io = self._run(False)
        calls = {struct.unpack("Ii", c.args[2]) for c in io.call_args_list}
        self.assertIn((0x009A0903, 1), calls)

    def test_unsupported_camera_returns_false(self):
        result, _, cl, _ = self._run(True, ioctl_side_effect=OSError(22, "invalid"))
        self.assertFalse(result)
        cl.assert_called_once()

    def test_factory_passes_the_configured_policy_on(self):
        from cammy import camera_capture as cc

        self.assertFalse(cc.create_camera_capture(keep_framerate=False)._config.keep_framerate)
        self.assertTrue(cc.create_camera_capture()._config.keep_framerate)

    def test_app_passes_the_configured_policy_to_the_factory(self):
        from types import SimpleNamespace
        from unittest import mock
        import inspect
        from cammy import main

        src = inspect.getsource(main.CammyApp)
        self.assertIn("keep_framerate=self._config.camera.keep_framerate", src)

    def test_without_fcntl_the_policy_is_skipped(self):
        from unittest import mock
        from cammy import camera_capture as cc

        with mock.patch.object(cc, "fcntl", None), mock.patch.object(cc.os, "open") as op:
            self.assertFalse(cc.apply_framerate_policy(0, True))
        op.assert_not_called()  # Windows: the module imports, the policy just does nothing

    def test_missing_device_returns_false(self):
        from unittest import mock
        from cammy import camera_capture as cc

        with mock.patch.object(cc.os, "open", side_effect=FileNotFoundError):
            self.assertFalse(cc.apply_framerate_policy(7, True))
