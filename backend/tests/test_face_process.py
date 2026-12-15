"""Tests for FaceProcess (face recognition in a child process), with a stub pipeline."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))  # so the child can import tests.face_stub

from cammy.face_process import FaceProcess

STUB = "tests.face_stub:make"


def make(tmp, **kw):
    kw.setdefault("factory", STUB)
    kw.setdefault("factory_kwargs", {})
    kw.setdefault("nice", 0)
    kw.setdefault("threads", 0)
    kw.setdefault("startup_timeout_s", 60.0)
    return FaceProcess(storage_dir=Path(tmp) / "ids", **kw)


class TestFaceProcess(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def spawn(self, **kw):
        fp = make(self.dir.name, **kw)
        self.addCleanup(fp.close)
        return fp

    def test_process_runs_in_another_process(self):
        fp = self.spawn()
        faces = fp.process(np.full((8, 8, 3), 51, np.uint8))
        self.assertEqual(len(faces), 1)
        self.assertNotEqual(faces[0].identity, f"pid{os.getpid()}")
        self.assertAlmostEqual(faces[0].confidence, 0.2, places=2)
        self.assertGreaterEqual(fp.last_latency_ms, 0.0)
        self.assertTrue(fp.is_running)

    def test_a_stopped_child_cannot_block_the_sender_forever(self):
        import signal

        fp = self.spawn(request_timeout_s=1.0)
        self.assertEqual(len(fp.process(np.zeros((8, 8, 3), np.uint8))), 1)  # it is up and answering
        pid = fp._proc.pid
        os.kill(pid, signal.SIGSTOP)  # alive, but it no longer reads its pipe
        self.addCleanup(lambda: os.path.exists(f"/proc/{pid}") and os.kill(pid, signal.SIGKILL))
        started = time.monotonic()
        faces = fp.process(np.zeros((480, 640, 3), np.uint8))  # 900 KB: far more than a pipe holds
        self.assertEqual(faces, [])
        self.assertLess(time.monotonic() - started, 5.0)  # bounded by the request timeout
        self.assertFalse(fp.is_running)  # and the stuck child was replaced, not left behind

    def test_enroll_and_remove_are_forwarded(self):
        fp = self.spawn()
        frame = np.zeros((8, 8, 3), np.uint8)
        self.assertTrue(fp.enroll_identity("alice", frame, metadata={"a": 1}))
        self.assertFalse(fp.enroll_identity("nobody", frame))
        self.assertTrue(fp.remove_identity("alice"))
        self.assertFalse(fp.remove_identity("alice"))

    def test_identity_store_reflects_files_written_by_the_child(self):
        fp = self.spawn()
        self.assertEqual(fp.identity_store.list_identities(), [])
        store_dir = fp.identity_store.storage_dir
        (store_dir / "bob.json").write_text('{"name": "bob", "embedding": [0.1, 0.2]}')
        self.assertIn("bob", fp.identity_store.list_identities())
        self.assertIn("bob", fp.get_identities())

    def test_a_crashed_child_is_restarted(self):
        fp = self.spawn(factory_kwargs={"crash_after": 1})
        frame = np.zeros((8, 8, 3), np.uint8)
        self.assertEqual(len(fp.process(frame)), 1)
        self.assertEqual(fp.process(frame), [])  # the child dies on this one
        fp._last_start -= 10  # allow the restart now
        self.assertEqual(len(fp.process(frame)), 1)  # a fresh child answers

    def test_a_hung_child_times_out_and_is_replaced(self):
        fp = self.spawn(factory_kwargs={"delay": 30.0}, request_timeout_s=0.5)
        started = time.monotonic()
        self.assertEqual(fp.process(np.zeros((8, 8, 3), np.uint8)), [])
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertFalse(fp.is_running)

    def test_a_pipeline_that_fails_to_start_returns_nothing(self):
        fp = self.spawn(factory="tests.face_stub:make_broken")
        self.assertEqual(fp.process(np.zeros((8, 8, 3), np.uint8)), [])
        self.assertFalse(fp.enroll_identity("x", np.zeros((8, 8, 3), np.uint8)))

    def test_a_child_that_never_finishes_starting_is_replaced(self):
        fp = self.spawn(factory="tests.face_stub:make_hanging_start", startup_timeout_s=0.5)
        frame = np.zeros((8, 8, 3), np.uint8)
        first = fp._proc
        self.assertEqual(fp.process(frame), [])  # startup timed out
        time.sleep(0.2)
        self.assertFalse(first.is_alive())  # the stuck child was killed, not left waiting
        self.assertIsNone(fp._proc)

    def test_deleted_identities_disappear_from_the_parent_store(self):
        fp = self.spawn()
        store_dir = fp.identity_store.storage_dir
        (store_dir / "bob.json").write_text('{"name": "bob"}')
        self.assertIn("bob", fp.identity_store.list_identities())
        (store_dir / "bob.json").unlink()  # deleted by the child
        self.assertNotIn("bob", fp.identity_store.list_identities())

    def test_child_uses_the_directory_the_proxy_lists(self):
        fp = self.spawn(factory="tests.face_stub:make_echo")
        directory, _ = fp.process(np.zeros((8, 8, 3), np.uint8))[0].identity.split("|")
        self.assertEqual(directory, str(fp.identity_store.storage_dir))

    def test_thread_limits_reach_the_child_before_it_imports_numpy(self):
        fp = self.spawn(factory="tests.face_stub:make_echo", threads=2)
        _, limits = fp.process(np.zeros((8, 8, 3), np.uint8))[0].identity.split("|")
        self.assertEqual(limits, "2/2")
        self.assertNotEqual(os.environ.get("OPENBLAS_NUM_THREADS"), "2")  # the parent is untouched

    def test_the_models_are_loaded_before_ready_not_by_the_first_request(self):
        # loading takes 1.5 s: longer than the request timeout, shorter than the startup allowance
        fp = self.spawn(
            factory="tests.face_stub:make_warmup",
            factory_kwargs={"load_s": 1.5},
            request_timeout_s=0.8,
            startup_timeout_s=30.0,
        )
        faces = fp.process(np.zeros((8, 8, 3), np.uint8))
        self.assertEqual([f.identity for f in faces], ["warm"])  # the child was not killed mid-load

    def test_close_is_not_held_up_by_a_request_in_flight(self):
        import threading

        fp = make(self.dir.name, factory_kwargs={"delay": 30.0}, request_timeout_s=60.0)
        fp.process  # noqa: B018  (spawn happens in the constructor)
        results = []
        worker = threading.Thread(target=lambda: results.append(fp.process(np.zeros((8, 8, 3), np.uint8))))
        worker.start()
        time.sleep(1.0)  # the request is now blocked inside the child
        started = time.monotonic()
        fp.close()
        self.assertLess(time.monotonic() - started, 6.0)
        worker.join(timeout=10.0)
        self.assertFalse(worker.is_alive())  # the blocked request was released by the kill
        self.assertEqual(results, [[]])

    def test_close_stops_the_child_and_later_calls_are_harmless(self):
        fp = make(self.dir.name)
        fp.process(np.zeros((8, 8, 3), np.uint8))
        proc = fp._proc
        fp.close()
        self.assertFalse(proc.is_alive())
        self.assertEqual(fp.process(np.zeros((8, 8, 3), np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
