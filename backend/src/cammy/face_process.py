"""Face recognition in its own process.

Face embedding takes 200-300 ms and competes with hand tracking for CPU: with
recognition in a thread, hand-tracking latency went from 30 to 52 ms median
(58 -> 93 ms at the 95th percentile). In a child process that runs at a low
priority with few threads, the cost drops to about +5 ms median (+10 ms p95).

``FaceProcess`` is a drop-in for ``FacePipeline`` where the app uses it:
``process()``, ``enroll_identity()``, ``remove_identity()``, ``identity_store``
and ``close()``. Calls are blocking requests to the child; they are meant to
run on their own thread (the face loop, the REST handlers), where waiting does
not hold the GIL. A child that dies or hangs is restarted.

CODEMAP:
- FaceProcess: proxy with process / enroll_identity / remove_identity / close
- _child_main(): the child's request loop
"""

import contextlib
import importlib
import multiprocessing as mp
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .common.logging import setup_logger
from .common.types import DetectedFace
from .common.identity_store import IdentityStore

logger = setup_logger(__name__)

DEFAULT_FACTORY = "cammy.face_pipeline:create_face_pipeline"


THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
)
_env_lock = threading.Lock()


@contextlib.contextmanager
def _thread_limits_in_environment(threads: int):
    """Put the BLAS/OpenMP/TensorFlow thread limits into the environment the child is spawned with.

    The spawned interpreter imports NumPy (and so initialises OpenBLAS) while unpickling the
    target, before ``_child_main`` runs, so limits set inside the child would be too late.
    The parent's own environment is restored right after the spawn.
    """
    if threads <= 0:
        yield
        return
    with _env_lock:
        saved = {var: os.environ.get(var) for var in THREAD_LIMIT_VARS + ("TF_NUM_INTEROP_THREADS",)}
        for var in THREAD_LIMIT_VARS:
            os.environ[var] = str(threads)
        os.environ["TF_NUM_INTEROP_THREADS"] = "1"
        try:
            yield
        finally:
            for var, value in saved.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value


def _child_main(conn, factory: str, kwargs: Dict[str, Any], nice: int, threads: int, sys_path: List[str]) -> None:
    """Child process: own the face pipeline and answer requests until closed."""
    for entry in sys_path:
        if entry not in sys.path:
            sys.path.append(entry)
    if nice:
        try:
            os.nice(nice)
        except (OSError, AttributeError):
            pass
    try:
        kwargs = dict(kwargs)
        identity_dir = kwargs.pop("identity_dir", None)
        if identity_dir is not None:
            kwargs["identity_store"] = IdentityStore(Path(identity_dir))
        module_name, _, attr = factory.partition(":")
        pipeline = getattr(importlib.import_module(module_name), attr)(**kwargs)
        if threads > 0:
            try:
                import tensorflow as tf

                tf.config.threading.set_intra_op_parallelism_threads(threads)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except Exception:
                pass
        # Load the models now, under the (long) startup allowance, so the first real request is
        # not the one that pays for it with the short request timeout
        warm_up = getattr(pipeline, "warm_up", None)
        if callable(warm_up):
            warm_up()
        conn.send(("ready", None))
    except Exception as e:  # report instead of dying silently
        conn.send(("error", f"face pipeline failed to start: {e}"))
        return

    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            break
        op = request[0]
        if op == "close":
            break
        try:
            if op == "process":
                started = time.perf_counter()
                faces = pipeline.process(request[1])
                conn.send(("ok", (faces, (time.perf_counter() - started) * 1000)))
            elif op == "enroll":
                _, name, frame, metadata = request
                conn.send(("ok", pipeline.enroll_identity(name, frame, metadata=metadata)))
            elif op == "remove":
                conn.send(("ok", pipeline.remove_identity(request[1])))
            else:
                conn.send(("error", f"unknown request {op!r}"))
        except Exception as e:
            conn.send(("error", str(e)))
    try:
        pipeline.close()
    except Exception:
        pass


class _ReloadingIdentityStore(IdentityStore):
    """Read side of the identity store: the child writes, so re-read the files."""

    def list_identities(self) -> List[str]:
        self.reload()
        return super().list_identities()


class FaceProcess:
    """FacePipeline running in a child process (see module docstring)."""

    def __init__(
        self,
        threshold: float = 0.65,
        max_faces: int = 5,
        storage_dir: Optional[Path] = None,
        nice: int = 15,
        threads: int = 2,
        factory: str = DEFAULT_FACTORY,
        factory_kwargs: Optional[Dict[str, Any]] = None,
        request_timeout_s: float = 20.0,
        startup_timeout_s: float = 120.0,
    ) -> None:
        self._factory = factory
        self._kwargs = dict(factory_kwargs) if factory_kwargs is not None else {
            "threshold": threshold,
            "max_faces": max_faces,
        }
        self._nice = nice
        self._threads = threads
        self._timeout = request_timeout_s
        self._startup_timeout = startup_timeout_s
        self._lock = threading.Lock()  # one request at a time on the pipe
        self._proc: Optional[mp.Process] = None
        self._conn = None
        self._last_start = 0.0
        self._closed = False
        self.last_latency_ms = 0.0
        self._store = _ReloadingIdentityStore(storage_dir)
        # The child must read and write the very directory this proxy lists
        self._kwargs["identity_dir"] = str(self._store.storage_dir)
        self._start()

    # ── Child management ───────────────────────────────────────────────────
    def _start(self) -> bool:
        ctx = mp.get_context("spawn")  # a fresh interpreter: no TF/GIL state shared
        parent, child = ctx.Pipe()
        proc = ctx.Process(
            target=_child_main,
            args=(child, self._factory, self._kwargs, self._nice, self._threads, list(sys.path)),
            daemon=True,
            name="CammyFaces",
        )
        self._last_start = time.monotonic()
        with _thread_limits_in_environment(self._threads):
            proc.start()
        child.close()
        self._proc, self._conn = proc, parent
        logger.info(f"Face process started (pid {proc.pid}, nice {self._nice}, {self._threads} threads)")
        return True

    def _ensure_ready(self) -> bool:
        """The child is up and has loaded its models (restarts a dead one, rate limited)."""
        if self._closed:
            return False
        if self._proc is None or not self._proc.is_alive():
            if time.monotonic() - self._last_start < 5.0:
                return False
            logger.warning("Face process is not running: restarting")
            self._start()
        if getattr(self, "_ready", None) is not self._conn:
            if not self._conn.poll(self._startup_timeout):
                logger.error("Face process did not become ready in time: replacing it")
                self._kill()  # so the (rate limited) restart logic can start a fresh one
                return False
            try:
                kind, value = self._conn.recv()
            except (EOFError, OSError):
                return False
            if kind != "ready":
                logger.error(value)
                return False
            self._ready = self._conn
        return True

    def _request(self, *request) -> Optional[Any]:
        """Send a request and wait for its answer (None on any failure)."""
        with self._lock:
            if not self._ensure_ready():
                return None
            try:
                if not self._send_bounded(request):
                    logger.error(f"Face process did not take {request[0]!r} in time: restarting")
                    self._kill()
                    return None
                if not self._conn.poll(self._timeout):
                    logger.error(f"Face process did not answer {request[0]!r} in time: restarting")
                    self._kill()
                    return None
                kind, value = self._conn.recv()
            except (EOFError, OSError, BrokenPipeError) as e:
                logger.error(f"Face process connection lost: {e}")
                self._kill()
                return None
        if kind != "ok":
            logger.error(f"Face process error: {value}")
            return None
        return value

    def _send_bounded(self, request) -> bool:
        """send() blocks once the pipe is full (a stopped child no longer reads): bound it too."""
        conn = self._conn
        errors: List[BaseException] = []

        def send() -> None:
            try:
                conn.send(request)
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller
                errors.append(e)

        sender = threading.Thread(target=send, name="FaceProcessSend", daemon=True)
        sender.start()
        sender.join(self._timeout)
        if sender.is_alive():
            return False  # the caller kills the child, which breaks the pipe and ends this thread
        if errors:
            raise errors[0]
        return True

    def _kill(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._proc.kill()
        self._proc = None
        self._ready = None

    # ── FacePipeline API ───────────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> List[DetectedFace]:
        result = self._request("process", frame)
        if result is None:
            return []
        faces, self.last_latency_ms = result
        return faces

    def enroll_identity(self, name: str, frame: np.ndarray, bbox=None, metadata: Optional[Dict] = None) -> bool:
        return bool(self._request("enroll", name, frame, metadata))

    def remove_identity(self, name: str) -> bool:
        return bool(self._request("remove", name))

    def get_identities(self) -> List[str]:
        return self._store.list_identities()

    @property
    def identity_store(self) -> IdentityStore:
        return self._store

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def close(self) -> None:
        """Stop the child; never waits for a request in flight (those are bounded by kill)."""
        self._closed = True
        idle = self._lock.acquire(timeout=0.5)  # a pending request holds it for up to its timeout
        try:
            if idle and self._conn is not None:
                try:
                    self._conn.send(("close",))
                except (OSError, BrokenPipeError):
                    pass
            proc = self._proc
            if proc is not None:
                if idle:
                    proc.join(timeout=3.0)
                if proc.is_alive():
                    # Busy or hung child: killing it also wakes the blocked request (EOF on the pipe)
                    proc.kill()
                    proc.join(timeout=1.0)
        finally:
            if idle:
                self._lock.release()
        logger.info("Face process closed")
