"""A fast stand-in for the face pipeline, used by the FaceProcess tests (the real
one needs TensorFlow models). Runs in the child process."""

import os
import time

from cammy.common.types import DetectedFace


class StubFacePipeline:
    def __init__(self, delay=0.0, crash_after=None, identities=None, identity_store=None):
        self._delay = delay
        self._calls = 0
        self._crash_after = crash_after
        self._names = list(identities or [])

    def process(self, frame):
        self._calls += 1
        if self._crash_after is not None and self._calls > self._crash_after:
            os._exit(1)
        time.sleep(self._delay)
        return [DetectedFace(identity=f"pid{os.getpid()}", confidence=float(frame.mean()) / 255.0)]

    def enroll_identity(self, name, frame, metadata=None):
        if name == "nobody":
            return False
        self._names.append(name)
        return True

    def remove_identity(self, name):
        if name in self._names:
            self._names.remove(name)
            return True
        return False

    def close(self):
        pass


def make(**kwargs):
    return StubFacePipeline(**kwargs)


def make_broken(**kwargs):
    raise RuntimeError("models missing")


def make_hanging_start(**kwargs):
    """A pipeline whose models never finish loading."""
    time.sleep(3600)


class EchoPipeline(StubFacePipeline):
    """Reports where it keeps identities and which thread limits its process started with."""

    def process(self, frame):
        directory = str(self._store.storage_dir) if getattr(self, "_store", None) else "none"
        limits = "/".join(os.environ.get(v, "-") for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"))
        return [DetectedFace(identity=f"{directory}|{limits}", confidence=1.0)]


def make_echo(identity_store=None, **kwargs):
    p = EchoPipeline(**kwargs)
    p._store = identity_store
    return p


class WarmupPipeline(StubFacePipeline):
    """Loads its 'models' lazily like DeepFace: the first process() is slow unless warm_up() ran."""

    def __init__(self, load_s=0.0, **kw):
        super().__init__(**kw)
        self._load_s = load_s
        self._loaded = False

    def warm_up(self):
        time.sleep(self._load_s)
        self._loaded = True

    def process(self, frame):
        if not self._loaded:
            time.sleep(self._load_s)
            self._loaded = True
        return [DetectedFace(identity="warm", confidence=1.0)]


def make_warmup(**kwargs):
    return WarmupPipeline(**kwargs)
