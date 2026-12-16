"""Shared test setup."""

import os

# Tests must never press keys or click on the developer's machine: point
# ydotool at a socket that does not exist, so its backends report unavailable.
# (Tests of the ydotool code itself mock the environment and subprocess.)
os.environ["YDOTOOL_SOCKET"] = "/nonexistent/cammy-tests/.ydotool_socket"
