"""Line framing for a non-blocking pipe (no cammy imports: the HUD runs as a plain script).

``readline()`` on a buffered text stream can swallow several lines into Python's
buffer while returning one, and a GLib fd watch then sees an empty OS pipe and
does not fire again. Reading the raw fd until it would block and splitting the
lines ourselves has no such blind spot.
"""

import os
from typing import List, Optional


class LineBuffer:
    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._pending = b""
        self.eof = False
        os.set_blocking(fd, False)

    def read_lines(self) -> List[str]:
        """Every complete line that is available now (sets ``eof`` when the writer is gone)."""
        while True:
            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                self.eof = True
                break
            if not chunk:
                self.eof = True
                break
            self._pending += chunk
        *lines, self._pending = self._pending.split(b"\n")
        return [line.decode("utf-8", "replace") for line in lines if line.strip()]
