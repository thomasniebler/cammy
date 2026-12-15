"""A fast stand-in for the face pipeline, used by the FaceProcess tests (the real
one needs TensorFlow models). Runs in the child process."""

import os
import time

from cammy.common.types import DetectedFace


class StubFacePipeline:
    def __init__(self, delay=0.0, crash_after=None, identities=None):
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
