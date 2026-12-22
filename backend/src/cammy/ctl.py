"""cammy-ctl: control a running Cammy from the shell, a hotkey or a status bar.

    cammy-ctl status          print the state (exit 0 if enabled, 1 if disabled, 2 if offline)
    cammy-ctl enable|disable  turn gesture/pointer control on or off (disable also releases
                              a held button and the engaged pointer: the kill switch)
    cammy-ctl toggle          flip it
    cammy-ctl keyboard        open the virtual keyboard, or close it when it is open
    cammy-ctl stop            panic: disable, then stop the whole backend (systemd unit,
                              or the process if it was started by hand)
    cammy-ctl waybar          one JSON line for a waybar custom module

Only the standard library is used, so it starts fast and works without the
backend's virtualenv. The API port is ``--port``, ``$CAMMY_API_PORT`` or 50800.

CODEMAP:
- request(): small HTTP helper (never raises)
- state(): dict or None when the backend is not reachable
- waybar_json(): what the status bar shows
- main(argv): the CLI
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_PORT = 50800
TIMEOUT_S = 1.0
UNIT = "cammy.service"
# How the backend can be started: `python -m cammy.main` (also via uv run / systemd) or the
# installed `cammy` console script (a path ending in /cammy; the [.] keeps pgrep from matching itself)
BACKEND_PATTERN = r"(python[0-9.]* .*-m cammy[.]main|/bin/cammy( |$))"


def request(port: int, path: str, method: str = "GET", timeout: float = TIMEOUT_S) -> Optional[Dict[str, Any]]:
    """One API call; the parsed JSON body, or None on any failure."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode() or "{}"
            return json.loads(body)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def state(port: int) -> Optional[Dict[str, Any]]:
    return request(port, "/api/action/status")


def describe(st: Optional[Dict[str, Any]]) -> str:
    if st is None:
        return "offline"
    if not st.get("enabled"):
        return "disabled"
    if not st.get("mouse_control"):
        return "enabled (pointer off)"
    return "engaged" if st.get("engaged") else "enabled (waiting for engage gesture)"


def waybar_json(st: Optional[Dict[str, Any]]) -> str:
    """The JSON line a waybar custom module (return-type json) expects."""
    if st is None:
        out = {"text": "cammy off", "class": "offline", "tooltip": "Cammy is not running"}
    elif not st.get("enabled"):
        out = {"text": "cammy paused", "class": "disabled", "tooltip": "Gesture control is disabled (click to enable)"}
    elif st.get("engaged"):
        out = {"text": "cammy ●", "class": "engaged", "tooltip": "Pointer control engaged (click to disable)"}
    else:
        out = {"text": "cammy ○", "class": "enabled", "tooltip": "Waiting for the engage gesture (click to disable)"}
    return json.dumps(out)


def stop_backend() -> str:
    """Stop the backend however it was started; returns what was done."""
    if shutil.which("systemctl"):
        # "activating" covers the 5 s between a crash and the automatic restart: is-active would call
        # that inactive, and systemd would start the backend again right after our fallback
        state = subprocess.run(
            ["systemctl", "--user", "show", "-p", "ActiveState", "--value", UNIT],
            capture_output=True, text=True,
        ).stdout.strip()
        if state in ("active", "activating", "reloading", "deactivating"):
            subprocess.run(["systemctl", "--user", "stop", UNIT], timeout=15)
            return f"stopped {UNIT}"
    pids: List[int] = []
    if shutil.which("pgrep"):
        out = subprocess.run(["pgrep", "-f", BACKEND_PATTERN], capture_output=True, text=True).stdout
        pids = [int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid()]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    return f"sent SIGTERM to {pids}" if pids else "no running backend found"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="cammy-ctl", description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["status", "enable", "disable", "toggle", "keyboard", "stop", "waybar"])
    parser.add_argument("--port", type=int, default=int(os.environ.get("CAMMY_API_PORT", DEFAULT_PORT)))
    args = parser.parse_args(argv)
    port = args.port

    if args.command == "waybar":
        print(waybar_json(state(port)))
        return 0
    if args.command == "stop":
        request(port, "/api/action/disable", "POST")  # let go of the pointer first, if we can
        print(stop_backend())
        return 0
    if args.command == "keyboard":
        keyboard = request(port, "/api/keyboard")
        if keyboard is None:
            print("offline", file=sys.stderr)
            return 2
        action = "start" if keyboard.get("state") == "off" else "stop"
        if action == "start" and keyboard.get("unavailable"):
            print(keyboard["unavailable"], file=sys.stderr)
            return 3
        if request(port, f"/api/keyboard/{action}", "POST") is None:
            print(f"keyboard {action} failed", file=sys.stderr)
            return 3
        print("keyboard opened: lay one hand flat on the table" if action == "start" else "keyboard closed")
        return 0
    if args.command == "status":
        st = state(port)
        print(describe(st))
        return 2 if st is None else (0 if st.get("enabled") else 1)

    st = state(port)
    if st is None:
        print("offline", file=sys.stderr)
        return 2
    action = args.command
    if action == "toggle":
        action = "disable" if st.get("enabled") else "enable"
    if request(port, f"/api/action/{action}", "POST") is None:
        print(f"{action} failed", file=sys.stderr)
        return 3
    print(describe(state(port)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
