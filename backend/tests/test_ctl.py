"""Tests for cammy-ctl and for disable() working as a kill switch."""

import io
import json
import sys
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy import ctl
from cammy.action_executor import ActionExecutor
from cammy.common import DetectedHand, GestureType
from cammy.common.engage import EngageGate


class FakeApi(BaseHTTPRequestHandler):
    state = {"enabled": True, "mouse_control": True, "engaged": False, "button_down": False}
    posts = []

    def log_message(self, *a):
        pass

    def _send(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/action/status":
            self._send(FakeApi.state)
        else:
            self._send({}, 404)

    def do_POST(self):
        FakeApi.posts.append(self.path)
        if self.path == "/api/action/enable":
            FakeApi.state = dict(FakeApi.state, enabled=True)
        elif self.path == "/api/action/disable":
            FakeApi.state = dict(FakeApi.state, enabled=False, engaged=False)
        self._send({"status": "ok"})


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = ctl.main(list(argv))
    return code, out.getvalue().strip(), err.getvalue().strip()


class TestCtl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeApi)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        FakeApi.state = {"enabled": True, "mouse_control": True, "engaged": False, "button_down": False}
        FakeApi.posts = []

    def ctl(self, *argv):
        return run(*argv, "--port", str(self.port))

    def test_status_exit_codes(self):
        self.assertEqual(self.ctl("status"), (0, "enabled (waiting for engage gesture)", ""))
        FakeApi.state["engaged"] = True
        self.assertEqual(self.ctl("status")[:2], (0, "engaged"))
        FakeApi.state["enabled"] = False
        self.assertEqual(self.ctl("status")[:2], (1, "disabled"))

    def test_toggle_flips_and_reports(self):
        self.assertEqual(self.ctl("toggle")[:2], (0, "disabled"))
        self.assertEqual(self.ctl("toggle")[:2], (0, "enabled (waiting for engage gesture)"))
        self.assertEqual(FakeApi.posts, ["/api/action/disable", "/api/action/enable"])

    def test_disable_and_enable(self):
        self.ctl("disable")
        self.assertFalse(FakeApi.state["enabled"])
        self.ctl("enable")
        self.assertTrue(FakeApi.state["enabled"])

    def test_waybar_output_per_state(self):
        classes = []
        for state in (
            {"enabled": True, "mouse_control": True, "engaged": True},
            {"enabled": True, "mouse_control": True, "engaged": False},
            {"enabled": False, "mouse_control": True, "engaged": False},
        ):
            FakeApi.state = state
            code, out, _ = self.ctl("waybar")
            self.assertEqual(code, 0)
            classes.append(json.loads(out)["class"])
        self.assertEqual(classes, ["engaged", "enabled", "disabled"])

    def test_stop_disables_first_then_stops_the_backend(self):
        with mock.patch.object(ctl, "stop_backend", return_value="stopped cammy.service") as stop:
            code, out, _ = self.ctl("stop")
        self.assertEqual((code, out), (0, "stopped cammy.service"))
        self.assertIn("/api/action/disable", FakeApi.posts)
        stop.assert_called_once()


class TestOffline(unittest.TestCase):
    PORT = "1"  # nothing listens there

    def test_offline_status_and_toggle(self):
        self.assertEqual(run("status", "--port", self.PORT)[:2], (2, "offline"))
        code, _, err = run("toggle", "--port", self.PORT)
        self.assertEqual((code, err), (2, "offline"))

    def test_offline_waybar_shows_offline_and_exits_zero(self):
        code, out, _ = run("waybar", "--port", self.PORT)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["class"], "offline")


class TestStopBackend(unittest.TestCase):
    def test_uses_systemctl_when_the_unit_is_active(self):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0, stdout="active\n")

        with mock.patch("shutil.which", return_value="/usr/bin/x"), mock.patch("subprocess.run", fake_run):
            self.assertEqual(ctl.stop_backend(), "stopped cammy.service")
        self.assertIn(["systemctl", "--user", "stop", "cammy.service"], calls)

    def test_stops_the_unit_while_a_restart_is_pending(self):
        # crashed, waiting through RestartSec: ActiveState is "activating", not "active"
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0, stdout="activating\n")

        with mock.patch("shutil.which", return_value="/usr/bin/x"), mock.patch("subprocess.run", fake_run):
            self.assertEqual(ctl.stop_backend(), "stopped cammy.service")
        self.assertIn(["systemctl", "--user", "stop", "cammy.service"], calls)

    def test_falls_back_to_sigterm_for_a_hand_started_backend(self):
        def fake_run(cmd, **kw):
            if cmd[0] == "systemctl":
                return mock.Mock(returncode=3, stdout="inactive\n")  # unit not active
            return mock.Mock(returncode=0, stdout="4242\n4243\n")

        with mock.patch("shutil.which", return_value="/usr/bin/x"), \
             mock.patch("subprocess.run", fake_run), mock.patch("os.kill") as kill:
            msg = ctl.stop_backend()
        self.assertEqual(kill.call_count, 2)
        self.assertIn("4242", msg)

    def test_nothing_running(self):
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(ctl.stop_backend(), "no running backend found")


class TestLightweightImport(unittest.TestCase):
    def run_py(self, code):
        import subprocess

        src = str(Path(__file__).parent.parent / "src")
        return subprocess.run(
            [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {src!r}); {code}"],
            capture_output=True, text=True, timeout=60,
        )

    def test_importing_ctl_does_not_load_the_backend(self):
        r = self.run_py(
            "import cammy.ctl; heavy = [m for m in ('cv2', 'mediapipe', 'tensorflow', 'cammy.hand_pipeline', "
            "'cammy.server', 'cammy.face_pipeline') if m in sys.modules]; print(heavy)"
        )
        self.assertEqual(r.stdout.strip(), "[]", r.stderr)

    def test_public_names_still_resolve_lazily(self):
        r = self.run_py("import cammy; print(cammy.GestureType.FIST.value, cammy.ActionExecutor.__name__)")
        self.assertEqual(r.stdout.split(), ["fist", "ActionExecutor"], r.stderr)

    def test_unknown_attribute_raises(self):
        r = self.run_py("import cammy; getattr(cammy, 'nope')")
        self.assertIn("AttributeError", r.stderr)


class TestBackendPattern(unittest.TestCase):
    """The pattern pgrep -f gets must find every way of starting the backend."""

    def matches(self, cmdline):
        import re

        return re.search(ctl.BACKEND_PATTERN, cmdline) is not None

    def test_module_launches(self):
        self.assertTrue(self.matches("/x/.venv/bin/python -m cammy.main"))
        self.assertTrue(self.matches("/x/.venv/bin/python3.12 -m cammy.main"))
        self.assertTrue(self.matches("/usr/bin/python3 -u -m cammy.main"))

    def test_console_script_launches(self):
        self.assertTrue(self.matches("/x/.venv/bin/python3 /x/.venv/bin/cammy"))
        self.assertTrue(self.matches("/home/u/.local/bin/cammy"))
        self.assertTrue(self.matches("/x/.venv/bin/cammy --verbose"))

    def test_unrelated_commands_do_not_match(self):
        self.assertFalse(self.matches("python3 /x/backend/src/cammy/ctl.py stop"))
        self.assertFalse(self.matches("/usr/bin/cammy-ctl toggle"))
        self.assertFalse(self.matches("vim cammy.main.py"))


class FakeMouse:
    def __init__(self):
        self.button_down = True
        self.released = False
        self.reset = False

    def release(self, *a):
        self.released = True
        self.button_down = False

    def reset_smoothing(self):
        self.reset = True


class TestKillSwitch(unittest.TestCase):
    def executor(self):
        gate = EngageGate()
        ex = ActionExecutor(mouse_control_enabled=True, engage_gate=gate)
        ex._mouse_control = FakeMouse()
        self.messages = []
        ex.set_on_action_executed(self.messages.append)
        return ex, gate

    def test_disable_releases_button_and_the_engaged_pointer(self):
        ex, gate = self.executor()
        gate.engaged = True
        ex.disable()
        self.assertTrue(ex._mouse_control.released)
        self.assertTrue(ex._mouse_control.reset)
        self.assertFalse(gate.engaged)
        self.assertEqual(self.messages[-1], {"type": "pointer_state", "engaged": False, "progress": 0.0})

    def test_status_reflects_the_switches(self):
        ex, gate = self.executor()
        gate.engaged = True
        self.assertEqual(ex.status(), {"enabled": True, "mouse_control": True, "engaged": True, "button_down": True})
        ex.disable()
        self.assertEqual(ex.status()["engaged"], False)
        self.assertEqual(ex.status()["enabled"], False)

    def test_disabled_executor_ignores_the_engage_gesture(self):
        ex, gate = self.executor()
        ex.disable()
        now = [0.0]
        with mock.patch("time.monotonic", lambda: now[0]):
            for step in range(40):  # 4 s of open palm, far beyond the hold time
                now[0] = step * 0.1
                ex.execute([DetectedHand(gesture=GestureType.OPEN_PALM, gesture_confidence=1.0, hand_type="Right")])
        self.assertFalse(gate.engaged)

    def test_enable_after_disable_needs_a_fresh_engage(self):
        ex, gate = self.executor()
        gate.engaged = True
        ex.disable()
        ex.enable()
        self.assertFalse(ex.status()["engaged"])


if __name__ == "__main__":
    unittest.main()
