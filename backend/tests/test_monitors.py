"""Tests for mapping the camera onto monitors (Hyprland): region choice, runtime refresh, API."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.action_executor import HyprlandPointer, MouseControlAction

try:
    from fastapi.testclient import TestClient
    from cammy.server import RestAPI

    HAVE_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_CLIENT = False

LAPTOP = {"name": "eDP-1", "x": 0, "y": 0, "width": 1920, "height": 1200, "scale": 1.0, "transform": 0, "focused": True}
EXTERNAL = {"name": "DP-1", "x": 1920, "y": -240, "width": 3840, "height": 2160, "scale": 2.0, "transform": 0, "focused": False}
PORTRAIT = {"name": "HDMI-1", "x": 3000, "y": 0, "width": 1080, "height": 1920, "scale": 1.0, "transform": 1, "focused": False}


class TestChooseRegion(unittest.TestCase):
    def test_named_monitor(self):
        self.assertEqual(
            HyprlandPointer.choose_region([LAPTOP, EXTERNAL], "DP-1"),
            ("DP-1", (1920, -240), (1920, 1080)),  # scale 2 halves the logical size
        )

    def test_focused_follows_the_focus_flag(self):
        self.assertEqual(HyprlandPointer.choose_region([LAPTOP, EXTERNAL], "focused")[0], "eDP-1")
        moved = [dict(LAPTOP, focused=False), dict(EXTERNAL, focused=True)]
        self.assertEqual(HyprlandPointer.choose_region(moved, "focused")[0], "DP-1")

    def test_unknown_name_falls_back_to_focused(self):
        self.assertEqual(HyprlandPointer.choose_region([LAPTOP, EXTERNAL], "GONE-9")[0], "eDP-1")

    def test_all_is_the_bounding_box(self):
        label, origin, size = HyprlandPointer.choose_region([LAPTOP, EXTERNAL], "all")
        self.assertEqual((label, origin), ("all", (0, -240)))
        self.assertEqual(size, (3840, 1440))  # x: 0..3840, y: -240..1200

    def test_rotated_monitor_swaps_width_and_height(self):
        self.assertEqual(HyprlandPointer.choose_region([PORTRAIT], "HDMI-1")[2], (1920, 1080))

    def test_no_monitors_is_an_error(self):
        with self.assertRaises(ValueError):
            HyprlandPointer.choose_region([], "all")


def pointer(monitors, target="focused"):
    """A HyprlandPointer without a compositor: monitors come from a list we change."""
    p = HyprlandPointer.__new__(HyprlandPointer)
    p.target = target
    p.monitors = []
    p.region_generation = 0
    p.region_lock = __import__("threading").RLock()
    p.origin, p.size, p.monitor = (0, 0), (0, 0), None
    p._last_refresh = 0.0
    p._current = monitors
    p._request = lambda command: __import__("json").dumps(p._current)
    p._load_monitor(target)
    return p


class TestRuntimeRefresh(unittest.TestCase):
    def test_initial_region(self):
        p = pointer([LAPTOP, EXTERNAL], "DP-1")
        self.assertEqual((p.monitor, p.origin, p.size), ("DP-1", (1920, -240), (1920, 1080)))
        self.assertEqual([m["name"] for m in p.monitors], ["eDP-1", "DP-1"])

    def test_refresh_is_throttled(self):
        p = pointer([LAPTOP, EXTERNAL], "DP-1")
        p._current = [LAPTOP]
        self.assertFalse(p.refresh(1.0))  # too soon after the last read
        self.assertEqual(p.monitor, "DP-1")

    def test_unplugged_monitor_falls_back_then_returns(self):
        p = pointer([LAPTOP, EXTERNAL], "DP-1")
        p._current = [LAPTOP]
        self.assertTrue(p.refresh(100.0))
        self.assertEqual((p.monitor, p.size), ("eDP-1", (1920, 1200)))
        p._current = [LAPTOP, EXTERNAL]  # plugged in again
        self.assertTrue(p.refresh(200.0))
        self.assertEqual(p.monitor, "DP-1")

    def test_refresh_without_change_reports_false(self):
        p = pointer([LAPTOP, EXTERNAL], "all")
        self.assertFalse(p.refresh(100.0))

    def test_resolution_change_is_picked_up(self):
        p = pointer([LAPTOP], "focused")
        p._current = [dict(LAPTOP, width=1280, height=800)]
        self.assertTrue(p.refresh(100.0))
        self.assertEqual(p.size, (1280, 800))

    def test_set_target_applies_immediately(self):
        p = pointer([LAPTOP, EXTERNAL], "focused")
        p.set_target("all")
        self.assertEqual(p.monitor, "all")

    def test_failed_read_keeps_the_last_region(self):
        p = pointer([LAPTOP, EXTERNAL], "DP-1")

        def boom(command):
            raise OSError("socket gone")

        p._request = boom
        self.assertFalse(p.refresh(100.0))
        self.assertEqual(p.monitor, "DP-1")


class FakeHypr:
    def __init__(self, p):
        self._p = p
        self.target = p.target
        self.monitors = p.monitors
        self.monitor, self.origin, self.size = p.monitor, p.origin, p.size
        self.moves = []
        self.refreshes = []

    @property
    def region_generation(self):
        return self._p.region_generation

    @property
    def region_lock(self):
        return self._p.region_lock

    def refresh(self, now, force=False):
        self.refreshes.append(force)
        return self._p.refresh(now, force)

    def set_target(self, target):
        self._p.set_target(target)
        self.target = target
        self.monitor, self.origin, self.size = self._p.monitor, self._p.origin, self._p.size

    def move_to(self, x, y):
        self.moves.append((x, y))
        return True


def mouse_with(monitors, target="focused"):
    mc = MouseControlAction.__new__(MouseControlAction)
    mc._hypr = FakeHypr(pointer(monitors, target))
    mc._pyautogui = None
    mc._rel_pos = (5.0, 5.0)
    mc._rel_prev = (0, 0, 0)
    mc._last_pixel = (10, 10)
    mc._history = __import__("collections").deque([(0.5, 7, 7)], maxlen=64)
    mc._region_gen = mc._hypr.region_generation
    return mc


class TestMouseControlMonitors(unittest.TestCase):
    def test_info_lists_monitors_and_active_area(self):
        info = mouse_with([LAPTOP, EXTERNAL], "DP-1").monitor_info()
        self.assertTrue(info["supported"])
        self.assertEqual(info["target"], "DP-1")
        self.assertEqual(info["active"], {"name": "DP-1", "x": 1920, "y": -240, "width": 1920, "height": 1080})
        self.assertEqual([m["name"] for m in info["monitors"]], ["eDP-1", "DP-1"])

    def test_set_monitor_validates_the_target(self):
        mc = mouse_with([LAPTOP, EXTERNAL])
        self.assertFalse(mc.set_monitor("nonsense"))
        self.assertTrue(mc.set_monitor("DP-1"))
        self.assertTrue(mc.set_monitor("all"))
        self.assertTrue(mc.set_monitor("focused"))

    def test_changing_monitor_resets_cursor_state_on_the_next_move(self):
        mc = mouse_with([LAPTOP, EXTERNAL])
        mc.set_monitor("DP-1")
        mc._sync_region()  # what the hand thread does at the start of every move
        self.assertIsNone(mc._rel_pos)
        self.assertIsNone(mc._rel_prev)
        self.assertIsNone(mc._last_pixel)  # an unchanged pixel must still be sent to the new screen

    def test_a_change_seen_by_api_polling_is_not_lost(self):
        # the UI's GET /api/monitors refreshes (and absorbs the change) before the move loop does
        mc = mouse_with([LAPTOP, EXTERNAL], "DP-1")
        mc._hypr._p._current = [LAPTOP]  # DP-1 unplugged
        mc.monitor_info()  # force-refresh from the REST thread
        mc._sync_region()
        self.assertIsNone(mc._rel_pos)
        self.assertIsNone(mc._last_pixel)

    def test_position_history_of_the_old_area_is_dropped(self):
        mc = mouse_with([LAPTOP, EXTERNAL])
        mc._history.append((1.0, 3456, 900))
        mc.set_monitor("DP-1")
        mc._sync_region()
        self.assertEqual(len(mc._history), 0)  # a pinch now cannot press at x=3456 of a 1920-wide screen

    def test_a_press_made_in_the_old_area_is_rebased_when_the_area_changes(self):
        mc = mouse_with([LAPTOP, EXTERNAL])
        mc._press_time, mc._press_pos, mc._offset = 100.0, (2880.0, 1080.0), (12.0, -7.0)
        mc._offset_pending = True
        mc.set_monitor("DP-1")
        mc._sync_region()
        # no settle period against a pixel of the old area, no offset that keeps the cursor clamped
        self.assertEqual(mc._offset, (0.0, 0.0))
        self.assertEqual(mc._press_pos, (0.0, 0.0))
        self.assertEqual(mc._press_time, 0.0)
        self.assertFalse(mc._offset_pending)  # the next move must not rebuild it from the old press

    def test_a_monitor_change_waits_for_the_move_in_flight(self):
        import threading

        mc = mouse_with([LAPTOP, EXTERNAL], "all")  # 3840 x 1440 area
        mc._pyautogui = None
        mc._relative = False
        mc._tracker = type("T", (), {"predicted": lambda s, la: (0.0, 0.5)})()  # x = left edge of 'all'
        mc._lookahead_s = 0.0
        mc._margin = 0.0
        mc._offset, mc._offset_time, mc.button_down, mc._press_time = (0.0, 0.0), 0.0, False, 0.0
        mc._cursor = None
        mc._get_screen_size = lambda: mc._hypr.size
        mc._to_active = lambda v: v
        inside, release = threading.Event(), threading.Event()
        sent = []
        original = mc._hypr.move_to

        def slow_move_to(x, y):
            sent.append((x + mc._hypr.origin[0], y))  # the origin as dispatch reads it
            inside.set()
            release.wait(2.0)
            return original(x, y)

        mc._hypr.move_to = slow_move_to
        mover = threading.Thread(target=mc._move_to_track, args=(1.0,))
        mover.start()
        inside.wait(2.0)
        switcher = threading.Thread(target=mc.set_monitor, args=("DP-1",))
        switcher.start()  # the API thread switching to the single 1920-wide monitor
        switcher.join(0.3)
        self.assertTrue(switcher.is_alive(), "the region changed in the middle of a move")
        release.set()
        mover.join(2.0)
        switcher.join(2.0)
        self.assertEqual(mc._hypr.monitor, "DP-1")  # the switch happens right after the move

    def test_no_change_keeps_the_cursor_state(self):
        mc = mouse_with([LAPTOP, EXTERNAL])
        mc._sync_region()
        self.assertEqual(mc._rel_pos, (5.0, 5.0))
        self.assertEqual(mc._last_pixel, (10, 10))

    def test_without_hyprland_nothing_is_supported(self):
        mc = MouseControlAction.__new__(MouseControlAction)
        mc._hypr = None
        self.assertEqual(mc.monitor_info()["monitors"], [])
        self.assertFalse(mc.monitor_info()["supported"])
        self.assertFalse(mc.set_monitor("all"))


class FakeExecutor:
    def __init__(self):
        self.target = "focused"

    def monitor_info(self):
        return {"supported": True, "target": self.target, "active": None, "monitors": [{"name": "eDP-1"}]}

    def set_monitor(self, target):
        if target in ("focused", "all", "eDP-1"):
            self.target = target
            return True
        return False


class FakeConfigManager:
    def __init__(self):
        self.updates = []

    def update(self, u):
        self.updates.append(u)


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestMonitorEndpoints(unittest.TestCase):
    def client(self):
        api = RestAPI()
        self.cfg = FakeConfigManager()
        api.set_dependencies(action_executor=FakeExecutor(), config_manager=self.cfg)
        return TestClient(api.create_app())

    def test_get_monitors(self):
        r = self.client().get("/api/monitors")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["monitors"], [{"name": "eDP-1"}])

    def test_select_monitor_applies_and_persists(self):
        c = self.client()
        r = c.post("/api/monitor", json={"target": "all"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(c.get("/api/monitors").json()["target"], "all")
        self.assertEqual(self.cfg.updates, [{"action": {"pointer_monitor": "all"}}])

    def test_unknown_monitor_is_rejected_and_not_persisted(self):
        c = self.client()
        r = c.post("/api/monitor", json={"target": "nope"})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.cfg.updates, [])

class TestRealIpcRequest(unittest.TestCase):
    """_request() / _dispatch() against a real unix socket (no mocked transport)."""

    def _serve(self, replies, delay=0.0, close_early=False):
        import os, socket, tempfile, threading, time as _t

        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, ".socket.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(1)
        self.addCleanup(srv.close)
        got = []

        def run():
            conn, _ = srv.accept()
            with conn:
                got.append(conn.recv(256).decode())
                for r in replies:
                    conn.sendall(r)
                    _t.sleep(0.05)
                if delay:
                    _t.sleep(delay)  # silent but still connected: the client must time out

        threading.Thread(target=run, daemon=True).start()
        p = HyprlandPointer.__new__(HyprlandPointer)
        p._sock_path = path
        return p, got

    def test_a_reply_in_fragments_is_read_completely(self):
        p, got = self._serve([b'{"x": 10,', b' "y": 2', b'0}'])
        self.assertEqual(json.loads(p._request("j/cursorpos")), {"x": 10, "y": 20})
        self.assertEqual(got, ["j/cursorpos"])

    def test_an_empty_reply_is_an_empty_string(self):
        p, _ = self._serve([])
        self.assertEqual(p._request("j/monitors"), "")

    def test_a_silent_peer_times_out_instead_of_hanging(self):
        import socket

        p, _ = self._serve([b"partial"], delay=3.0)
        with self.assertRaises(socket.timeout):
            p._request("j/monitors")

    def test_cursor_pos_survives_a_broken_reply(self):
        p, _ = self._serve([b"not json"])
        p.origin = (0, 0)
        self.assertIsNone(p.cursor_pos())

    def test_dispatch_reads_ok(self):
        p, got = self._serve([b"ok"])
        p.origin = (100, 50)
        self.assertTrue(p.move_to(5, 6))
        self.assertEqual(got, ["dispatch movecursor 105 56"])

    def test_dispatch_rejects_an_error_reply(self):
        p, _ = self._serve([b"invalid dispatcher"])
        p.origin = (0, 0)
        self.assertFalse(p.move_to(1, 1))



if __name__ == "__main__":
    unittest.main()
