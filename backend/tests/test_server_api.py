"""Tests for camera/identity REST endpoints and related hardening."""

import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.camera_capture import CameraCapture, CameraFrame, CameraInfo
from cammy.common.hand_tracker import HandTracker
from cammy.common.types import (
    DetectedHand,
    GestureType,
    HandType,
    is_valid_identity_name,
)
from cammy.face_pipeline import IdentityStore
from cammy.hand_pipeline import HandPipeline, GestureStabilizer
from cammy.common.pinch import PinchTracker
from cammy.common.learned_gestures import LearnedGestures

try:
    from fastapi.testclient import TestClient

    from cammy.server import RestAPI

    HAVE_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_CLIENT = False


class FakeCamera:
    def __init__(self, ok=True):
        self.device_index = 0
        self.ok = ok

    def get_available_cameras(self):
        return [CameraInfo(0, "Cam A", True), CameraInfo(2, "Cam B", True)]

    def set_device(self, index):
        if self.ok:
            self.device_index = index
        return self.ok

    def get_latest_frame(self):
        import numpy as np

        return CameraFrame(frame=np.zeros((4, 4, 3), dtype="uint8"), timestamp=1.0, width=4, height=4)


class FakeFacePipeline:
    def __init__(self, ok=True):
        self.ok = ok
        self.enrolled = []

    def enroll_identity(self, name, frame, bbox=None, metadata=None):
        if self.ok:
            self.enrolled.append(name)
        return self.ok

    def remove_identity(self, name):
        return True


class TestIdentityNames(unittest.TestCase):
    def test_valid_and_invalid(self):
        for ok in ["Alice", "bob smith", "a.b-c_1"]:
            self.assertTrue(is_valid_identity_name(ok), ok)
        for bad in ["", "../config", "/etc/x", "a/b", ".hidden", "a..b", "x" * 65]:
            self.assertFalse(is_valid_identity_name(bad), bad)

    def test_store_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            store = IdentityStore(Path(d) / "ids")
            self.assertFalse(store.save_identity("../evil", {"x": 1}))
            self.assertFalse((Path(d) / "evil.json").exists())
            self.assertTrue(store.save_identity("ok", {"x": 1}))


class TestSetDevice(unittest.TestCase):
    def _capture(self, opens):
        cap = CameraCapture()
        state = {"idx": None}

        class Reader:
            def __init__(self, device_index, **kw):
                state["idx"] = device_index
                self.i = device_index

            def start(self):
                pass

            def stop(self):
                pass

            def join(self, timeout=None):
                pass

            def is_running(self):
                return self.i in opens

        import cammy.camera_capture as cc

        self._orig = cc.CameraReader
        cc.CameraReader = Reader
        self.addCleanup(setattr, cc, "CameraReader", self._orig)
        return cap, state

    def test_switch_success(self):
        cap, state = self._capture(opens={0, 2})
        self.assertTrue(cap.set_device(2))
        self.assertEqual(cap.device_index, 2)

    def test_switch_failure_reverts(self):
        cap, state = self._capture(opens={0})
        import cammy.camera_capture as cc

        orig_time = cc.time.time
        t = [0.0]
        cc.time.time = lambda: (t.__setitem__(0, t[0] + 1.5) or t[0])
        self.addCleanup(setattr, cc.time, "time", orig_time)
        self.assertFalse(cap.set_device(3))
        self.assertEqual(cap.device_index, 0)
        self.assertEqual(state["idx"], 0)


class TestReaderCancelDuringOpen(unittest.TestCase):
    def test_stop_during_slow_open_prevents_capture(self):
        import threading

        import cammy.camera_capture as cc

        open_started = threading.Event()
        allow_open = threading.Event()
        reads = []
        released = []

        class SlowCap:
            def __init__(self, idx):
                open_started.set()
                allow_open.wait(5)  # simulate a camera that takes long to open

            def isOpened(self):
                return True

            def set(self, *a):
                pass

            def read(self):
                reads.append(1)
                return False, None

            def release(self):
                released.append(1)

        orig = cc.cv2.VideoCapture
        cc.cv2.VideoCapture = SlowCap
        self.addCleanup(setattr, cc.cv2, "VideoCapture", orig)

        reader = cc.CameraReader(device_index=7, target_fps=30)
        reader.start()
        self.assertTrue(open_started.wait(2))
        reader.stop()          # rollback gives up while the open is still pending
        allow_open.set()       # ...then the open finally completes
        reader.join(timeout=3)

        self.assertFalse(reader.is_alive(), "reader thread must exit")
        self.assertFalse(reader.is_running())
        self.assertEqual(reads, [], "cancelled reader must not capture")
        self.assertEqual(released, [1], "device must be released")


class TestReaderAccessDuringSwitch(unittest.TestCase):
    """Accessors must read self._reader once: a switch can clear it between reads."""

    def _capture(self):
        class Reader:
            def peek_latest_frame(self):
                return "frame"

            def is_running(self):
                return True

        class Flaky(CameraCapture):
            """_reader yields the reader on first access, then None (as stop() would)."""

            def __init__(self):
                super().__init__()
                self._accesses = 0

            @property
            def _reader(self):
                self._accesses += 1
                return Reader() if self._accesses == 1 else None

            @_reader.setter
            def _reader(self, value):
                pass

        return Flaky()

    def test_get_latest_frame_survives_concurrent_clear(self):
        self.assertEqual(self._capture().get_latest_frame(), "frame")

    def test_is_running_survives_concurrent_clear(self):
        self.assertTrue(self._capture().is_running())

    def test_get_frame_survives_queue_cleared(self):
        cap = CameraCapture()

        class Q:
            def get(self, block=True, timeout=1.0):
                cap._frame_queue = None  # switch replaces the queue mid-call
                return "f"

        cap._frame_queue = Q()
        self.assertEqual(cap.get_frame(), "f")


class TestSetDeviceConcurrency(unittest.TestCase):
    def test_overlapping_switches_leave_exactly_one_reader(self):
        import threading
        import time as _time

        import cammy.camera_capture as cc

        live = set()
        created = []

        class Reader:
            def __init__(self, device_index, **kw):
                self.i = device_index
                created.append(self)

            def start(self):
                live.add(self)

            def stop(self):
                live.discard(self)

            def join(self, timeout=None):
                _time.sleep(0.05)  # widen the race window

            def is_running(self):
                return self in live

        orig = cc.CameraReader
        cc.CameraReader = Reader
        self.addCleanup(setattr, cc, "CameraReader", orig)

        cap = CameraCapture()
        cap.start()
        results = []
        threads = [
            threading.Thread(target=lambda i=i: results.append(cap.set_device(i))) for i in (1, 2, 3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results, [True, True, True])
        self.assertEqual(len(live), 1, "orphaned reader left running")
        self.assertEqual(next(iter(live)).i, cap.device_index)


class TestMouseGestureThreshold(unittest.TestCase):
    @staticmethod
    def _pinching_landmarks():
        """A hand whose thumb and index tips touch (what the pinch tracker needs for OK_SIGN)."""
        lm = [[0.5, 0.5, 0.0]] * 21
        lm[0] = [0.5, 0.8, 0.0]  # wrist; middle MCP (9) is 0.3 away
        lm[4] = [0.5, 0.4, 0.0]
        lm[8] = [0.5, 0.4, 0.0]
        return lm

    def _pipeline(self, gesture, conf):
        from cammy.common.metrics import SystemMetrics

        landmarks = self._pinching_landmarks()

        class Det:
            def detect(self, frame):
                return [{"landmarks": landmarks, "hand_type": HandType.RIGHT, "confidence": 1.0}]

        class Cls:
            def classify(self, lm, ht):
                return gesture, conf

        p = HandPipeline.__new__(HandPipeline)
        p._detector, p._classifier = Det(), Cls()
        p._stabilizer = GestureStabilizer()
        p._tracker = HandTracker()
        p._held_conf = {}

        p._pinch = PinchTracker()
        p.learned = LearnedGestures(Path('/nonexistent/samples.json'))
        p._max_hands, p._min_confidence = 2, 0.80  # the default config value
        p._metrics = SystemMetrics()
        return p

    def test_mouse_gestures_pass_default_threshold(self):
        self.assertEqual(len(self._pipeline(GestureType.POINTING, 0.75).process(None)), 1)
        self.assertEqual(len(self._pipeline(GestureType.OK_SIGN, 0.70).process(None)), 1)

    def test_a_held_gesture_keeps_its_own_confidence(self):
        # FIST scored 0.85 never passes a 0.90 threshold; a noisy frame afterwards must not lift it
        seq = iter([(GestureType.FIST, 0.85)] * 4 + [(GestureType.UNKNOWN, 0.30)] * 2)
        p = self._pipeline(GestureType.FIST, 0.85)
        p._min_confidence = 0.90
        p._pinch = SimpleNamespace(update=lambda key, lm: False, forget=lambda keep: None)  # no pinch here
        p._classifier.classify = lambda lm, ht: next(seq)
        results = [len(p.process(None)) for _ in range(6)]
        self.assertEqual(results, [0] * 6)

    def test_a_held_gesture_survives_a_noisy_frame_at_its_own_confidence(self):
        seq = iter([(GestureType.FIST, 0.95)] * 4 + [(GestureType.UNKNOWN, 0.30)])
        p = self._pipeline(GestureType.FIST, 0.95)
        p._min_confidence = 0.90
        p._pinch = SimpleNamespace(update=lambda key, lm: False, forget=lambda keep: None)  # no pinch here
        p._classifier.classify = lambda lm, ht: next(seq)
        results = [p.process(None) for _ in range(5)]
        self.assertEqual(len(results[3]), 1)
        self.assertEqual(len(results[4]), 1)  # the noisy frame keeps the stable FIST (0.95)

    def test_other_gestures_still_filtered(self):
        self.assertEqual(len(self._pipeline(GestureType.PEACE, 0.75).process(None)), 0)


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestRestEndpoints(unittest.TestCase):
    def _client(self, camera=None, face=None):
        api = RestAPI()
        api.set_dependencies(camera=camera or FakeCamera(), face_pipeline=face or FakeFacePipeline())
        return TestClient(api.create_app())

    def test_list_cameras(self):
        r = self._client().get("/api/cameras")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["current"], 0)
        self.assertEqual([c["index"] for c in r.json()["cameras"]], [0, 2])

    def test_select_camera_ok_and_fail(self):
        self.assertEqual(self._client().post("/api/camera", json={"device_index": 2}).status_code, 200)
        r = self._client(camera=FakeCamera(ok=False)).post("/api/camera", json={"device_index": 9})
        self.assertEqual(r.status_code, 422)

    def test_enroll(self):
        face = FakeFacePipeline()
        c = self._client(face=face)
        self.assertEqual(c.post("/api/identities", json={"name": "Alice"}).status_code, 200)
        self.assertEqual(face.enrolled, ["Alice"])
        self.assertEqual(c.post("/api/identities", json={"name": "../config"}).status_code, 400)
        c2 = self._client(face=FakeFacePipeline(ok=False))
        self.assertEqual(c2.post("/api/identities", json={"name": "Bob"}).status_code, 422)

    def _face_with_identities(self, names, remove_ok):
        class Face:
            def __init__(self):
                self.names = list(names)

            def remove_identity(self, name):
                if remove_ok and name in self.names:
                    self.names.remove(name)
                    return True
                return False

            def get_identities(self):
                return list(self.names)

        return Face()

    def test_delete_identity_succeeds(self):
        face = self._face_with_identities(["Alice"], remove_ok=True)
        self.assertEqual(self._client(face=face).delete("/api/identities/Alice").status_code, 200)
        self.assertEqual(face.names, [])

    def test_delete_of_an_unknown_identity_stays_idempotent(self):
        face = self._face_with_identities([], remove_ok=True)
        self.assertEqual(self._client(face=face).delete("/api/identities/Ghost").status_code, 200)

    def test_failed_delete_is_reported_not_swallowed(self):
        # the face process is restarting: nothing was removed and the identity is still enrolled
        face = self._face_with_identities(["Alice"], remove_ok=False)
        r = self._client(face=face).delete("/api/identities/Alice")
        self.assertEqual(r.status_code, 503)
        self.assertEqual(face.names, ["Alice"])


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestActionSwitchReconciliation(unittest.TestCase):
    """The hand loop also checks action.enabled from the config: status/enable must agree with it."""

    def _client(self, config_enabled):
        from cammy.common.config import CammyConfig

        cfg = CammyConfig()
        cfg.action.enabled = config_enabled

        class Cm:
            def __init__(s):
                s.cfg = cfg

            def get(s):
                return s.cfg

            def update(s, updates):
                for k, v in updates.get("action", {}).items():
                    setattr(s.cfg.action, k, v)

        class Ex:
            def __init__(s):
                s.on = True

            def status(s):
                return {"enabled": s.on, "mouse_control": True, "engaged": s.on, "button_down": False}

            def enable(s):
                s.on = True

            def disable(s):
                s.on = False

        api = RestAPI()
        cm, ex = Cm(), Ex()
        api.set_dependencies(config_manager=cm, action_executor=ex)
        return TestClient(api.create_app()), cm, ex

    def test_status_reports_disabled_when_the_configured_switch_is_off(self):
        c, _, _ = self._client(config_enabled=False)
        st = c.get("/api/action/status").json()
        self.assertFalse(st["enabled"])
        self.assertFalse(st["engaged"])

    def test_enable_also_lifts_the_configured_switch(self):
        c, cm, ex = self._client(config_enabled=False)
        self.assertEqual(c.post("/api/action/enable").status_code, 200)
        self.assertTrue(cm.cfg.action.enabled)
        self.assertTrue(c.get("/api/action/status").json()["enabled"])

    def test_status_is_unchanged_when_both_switches_are_on(self):
        c, _, _ = self._client(config_enabled=True)
        self.assertTrue(c.get("/api/action/status").json()["enabled"])


class _FakeCap:
    """Camera that delivers a frame every `interval` seconds, like a real driver."""

    def __init__(self, interval=0.01):
        self.interval = interval
        self.props = {}

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value

    def read(self):
        import time as _t

        import numpy as np

        _t.sleep(self.interval)
        return True, np.zeros((4, 4, 3), dtype="uint8")

    def release(self):
        pass


class TestFreshFrames(unittest.TestCase):
    def _reader(self, **kw):
        import cammy.camera_capture as cc

        cap = _FakeCap()
        orig = cc.cv2.VideoCapture
        cc.cv2.VideoCapture = lambda idx: cap
        self.addCleanup(setattr, cc.cv2, "VideoCapture", orig)
        reader = cc.CameraReader(device_index=0, **kw)
        reader.start()
        self.addCleanup(reader.join, 2)
        self.addCleanup(reader.stop)
        return reader, cap

    def test_two_consumers_both_see_every_new_frame(self):
        """Face and hand loops share frames instead of taking them from each other."""
        reader, _ = self._reader(target_fps=100)
        a = reader.wait_for_frame(0.0, timeout=2)
        b = reader.wait_for_frame(0.0, timeout=2)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        nxt = reader.wait_for_frame(a.timestamp, timeout=2)
        self.assertGreater(nxt.timestamp, a.timestamp)

    def test_wait_times_out_without_new_frame(self):
        import time as _t

        reader, _ = self._reader(target_fps=100)
        self.assertIsNotNone(reader.wait_for_frame(0.0, timeout=2))
        self.assertIsNone(reader.wait_for_frame(_t.time() + 60, timeout=0.05))

    def test_no_extra_sleep_on_top_of_blocking_read(self):
        """The camera sets the pace (10 ms here); the loop must not add 1/fps on top."""
        import time as _t

        reader, _ = self._reader(target_fps=100)
        first = reader.wait_for_frame(0.0, timeout=2)
        last = first
        for _ in range(20):
            last = reader.wait_for_frame(last.timestamp, timeout=2)
        per_frame = (last.timestamp - first.timestamp) / 20
        self.assertLess(per_frame, 0.018)  # old loop: 10 ms read + 10 ms sleep = 20 ms

    def test_requested_resolution_is_applied(self):
        import cammy.camera_capture as cc

        reader, cap = self._reader(target_fps=100, width=1280, height=720)
        reader.wait_for_frame(0.0, timeout=2)
        self.assertEqual(cap.props[cc.cv2.CAP_PROP_FRAME_WIDTH], 1280)
        self.assertEqual(cap.props[cc.cv2.CAP_PROP_FRAME_HEIGHT], 720)

    def test_capture_get_fresh_frame_without_reader(self):
        self.assertIsNone(CameraCapture().get_fresh_frame(0.0, timeout=0.01))


class TestHandDetectorVideoMode(unittest.TestCase):
    def test_timestamps_strictly_increase(self):
        import numpy as np

        from cammy.hand_pipeline import HandDetector

        seen = []

        class Result:
            hand_landmarks = []
            handedness = []

        class FakeDetector:
            def detect_for_video(self, image, timestamp_ms):
                seen.append(timestamp_ms)
                return Result()

        class FakeMp:
            class ImageFormat:
                SRGB = 1

            @staticmethod
            def Image(image_format, data):
                return data

        det = HandDetector.__new__(HandDetector)
        det._detector, det._mp, det._last_timestamp_ms = FakeDetector(), FakeMp(), 0
        frame = np.zeros((4, 4, 3), dtype="uint8")
        for _ in range(50):  # far faster than 1 ms apart
            det.detect(frame)
        self.assertEqual(len(seen), 50)
        self.assertTrue(all(b > a for a, b in zip(seen, seen[1:])))


class TestMetrics(unittest.TestCase):
    def test_to_dict_does_not_deadlock_and_reports_rates(self):
        import threading

        from cammy.common.metrics import SystemMetrics

        m = SystemMetrics()
        m.record_fps()
        m.record_rate("hand")
        m.record_rate("hand")
        m.record_pipeline_latency("hand_detection", 12.0)
        out = {}
        t = threading.Thread(target=lambda: out.update(m.to_dict()), daemon=True)
        t.start()
        t.join(2)
        self.assertFalse(t.is_alive(), "to_dict deadlocked")
        self.assertIn("hand", out["rates"])
        self.assertEqual(out["pipelines"]["hand_detection"]["recent_latency_ms"], 12.0)

    @unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
    def test_metrics_endpoint_returns_real_numbers(self):
        from cammy.common.metrics import SystemMetrics

        m = SystemMetrics()
        m.record_pipeline_latency("hand_end_to_end", 40.0)
        api = RestAPI()
        api.set_dependencies(metrics=m)
        r = TestClient(api.create_app()).get("/api/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["pipelines"]["hand_end_to_end"]["count"], 1)
