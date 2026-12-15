"""Tests for the on-screen feedback state logic and the HUD helper process plumbing."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.action_executor import ActionExecutor
from cammy.screen_feedback import FeedbackState, ScreenFeedback


def state(engaged, progress=0.0):
    return {"type": "pointer_state", "engaged": engaged, "progress": progress}


def debug(active=True, status="ok", button=False):
    return {"type": "pointer_debug", "active": active, "status": status, "button": button}


class TestExecutorFeedbackMessages(unittest.TestCase):
    def _engaged_executor(self):
        from cammy.common.engage import EngageGate

        gate = EngageGate()
        gate.engaged = True
        ex = ActionExecutor(engage_gate=gate)
        events = []
        ex.set_on_action_executed(events.append)
        return ex, events

    def test_engaged_without_a_track_reports_no_track_once(self):
        ex, events = self._engaged_executor()
        for _ in range(5):
            ex.execute([])
        inactive = [e for e in events if e["type"] == "pointer_debug" and not e["active"]]
        self.assertEqual(len(inactive), 1)
        fb = FeedbackState()
        fb.update(state(True))
        self.assertEqual(fb.update(inactive[0])["state"], "lost")  # "point a finger", not green

    def test_disabling_releases_the_engagement_for_the_hud(self):
        ex, events = self._engaged_executor()
        ex.disable()
        self.assertFalse(ex.engaged)
        self.assertEqual(events[-1], {"type": "pointer_state", "engaged": False, "progress": 0.0})
        fb = FeedbackState()
        fb.update(state(True))
        self.assertEqual(fb.update(events[-1])["state"], "released")

    def test_disabling_the_mouse_control_releases_the_engagement_too(self):
        ex, events = self._engaged_executor()
        ex.disable_mouse_control()
        self.assertFalse(ex.engaged)
        self.assertFalse(events[-1]["engaged"])


class TestFeedbackState(unittest.TestCase):
    def test_hold_progress_then_engaged_then_released(self):
        fs = FeedbackState()
        self.assertEqual(fs.update(state(False, 0.4)), {"state": "holding", "progress": 0.4})
        self.assertEqual(fs.update(state(False, 0.8)), {"state": "holding", "progress": 0.8})
        self.assertEqual(fs.update(state(True)), {"state": "engaged", "progress": 0.0})
        self.assertEqual(fs.update(state(False)), {"state": "released", "progress": 0.0})

    def test_nothing_shown_while_idle(self):
        fs = FeedbackState()
        self.assertIsNone(fs.update(state(False)))  # already idle
        self.assertIsNone(fs.update(debug()))  # not engaged: ignore tracker messages

    def test_button_and_lost_states_only_when_engaged(self):
        fs = FeedbackState()
        fs.update(state(True))
        self.assertEqual(fs.update(debug(button=True))["state"], "pressed")
        self.assertEqual(fs.update(debug(button=False))["state"], "engaged")
        self.assertEqual(fs.update(debug(active=False))["state"], "lost")
        self.assertEqual(fs.update(debug())["state"], "engaged")
        self.assertEqual(fs.update(debug(status="coast"))["state"], "lost")

    def test_only_changes_are_reported(self):
        fs = FeedbackState()
        fs.update(state(True))
        self.assertIsNone(fs.update(state(True)))
        self.assertIsNone(fs.update(debug()))  # already "engaged"
        self.assertIsNotNone(fs.update(debug(button=True)))
        self.assertIsNone(fs.update(debug(button=True)))

    def test_unrelated_messages_are_ignored(self):
        self.assertIsNone(FeedbackState().update({"type": "action_executed"}))


class TestFeedbackReviewFixes(unittest.TestCase):
    def test_a_cancelled_hold_clears_the_holding_indicator(self):
        fs = FeedbackState()
        self.assertEqual(fs.update(state(False, 0.6))["state"], "holding")
        self.assertEqual(fs.update(state(False, 0.0)), {"state": "idle", "progress": 0.0})

    def test_always_on_pointer_is_shown_from_debug_messages_alone(self):
        fs = FeedbackState()  # require_engage=false: no pointer_state message ever arrives
        self.assertEqual(fs.update(debug())["state"], "engaged")
        self.assertEqual(fs.update(debug(button=True))["state"], "pressed")
        self.assertEqual(fs.update(debug())["state"], "engaged")
        self.assertEqual(fs.update(debug(active=False))["state"], "idle")

    def test_gated_mode_still_ignores_debug_when_not_engaged(self):
        fs = FeedbackState()
        fs.update(state(False))
        self.assertIsNone(fs.update(debug()))


class TestHeartbeats(unittest.TestCase):
    def test_an_engagement_heartbeat_does_not_overwrite_lost_or_pressed(self):
        fs = FeedbackState()
        fs.update(state(True))
        fs.update(debug(active=False))
        self.assertIsNone(fs.update(state(True)))  # the executor repeats pointer_state every second
        self.assertEqual(fs._current["state"], "lost")
        fs.update(debug(button=True))
        self.assertIsNone(fs.update(state(True)))
        self.assertEqual(fs._current["state"], "pressed")

    def test_re_engaging_after_release_shows_engaged(self):
        fs = FeedbackState()
        fs.update(state(True))
        fs.update(state(False))
        self.assertEqual(fs.update(state(True))["state"], "engaged")


class TestLineBuffer(unittest.TestCase):
    def test_all_queued_lines_are_returned_at_once(self):
        from cammy.overlay.linebuffer import LineBuffer

        r, w = os.pipe()
        buf = LineBuffer(r)
        os.write(w, b'{"a": 1}\n{"a": 2}\n{"a": 3}\n')
        self.assertEqual(buf.read_lines(), ['{"a": 1}', '{"a": 2}', '{"a": 3}'])
        self.assertEqual(buf.read_lines(), [])  # nothing is left behind in a Python-side buffer

    def test_partial_lines_wait_for_their_end(self):
        from cammy.overlay.linebuffer import LineBuffer

        r, w = os.pipe()
        buf = LineBuffer(r)
        os.write(w, b'{"a"')
        self.assertEqual(buf.read_lines(), [])
        os.write(w, b': 1}\n{"b"')
        self.assertEqual(buf.read_lines(), ['{"a": 1}'])
        os.write(w, b": 2}\n")
        self.assertEqual(buf.read_lines(), ['{"b": 2}'])

    def test_eof_is_reported_after_the_last_lines(self):
        from cammy.overlay.linebuffer import LineBuffer

        r, w = os.pipe()
        buf = LineBuffer(r)
        os.write(w, b"x\n")
        os.close(w)
        self.assertEqual(buf.read_lines(), ["x"])
        self.assertTrue(buf.eof)


class TestScreenFeedbackProcess(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.out = Path(self.dir.name) / "received.jsonl"

    def helper(self, body: str = None):
        """A fake HUD: appends every stdin line to a file."""
        code = body or f"import sys\nf=open({str(self.out)!r},'a')\nfor l in sys.stdin:\n    f.write(l); f.flush()\n"
        return [sys.executable, "-c", code]

    def wait_for_lines(self, n):
        for _ in range(100):
            if self.out.exists() and len(self.out.read_text().splitlines()) >= n:
                break
            time.sleep(0.05)
        return [json.loads(l) for l in self.out.read_text().splitlines()]

    def test_changes_are_sent_to_the_helper_as_json_lines(self):
        fb = ScreenFeedback(command=self.helper())
        self.addCleanup(fb.close)
        self.assertTrue(fb.enabled)
        fb.handle(state(False, 0.5))
        fb.handle(state(False, 0.5))  # unchanged: not sent again
        fb.handle(state(True))
        self.assertEqual(
            self.wait_for_lines(2),
            [{"state": "holding", "progress": 0.5}, {"state": "engaged", "progress": 0.0}],
        )

    def test_a_dead_helper_switches_feedback_off(self):
        fb = ScreenFeedback(command=[sys.executable, "-c", "pass"])
        fb._proc.wait()
        fb.handle(state(True))
        self.assertFalse(fb.enabled)
        fb.handle(state(False))  # harmless afterwards
        fb.close()

    def test_helper_that_cannot_start_leaves_feedback_off(self):
        fb = ScreenFeedback(command=["/nonexistent/hud"])
        self.assertFalse(fb.enabled)
        fb.handle(state(True))

    def test_no_wayland_means_off_without_starting_anything(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WAYLAND_DISPLAY", None)
            with mock.patch("subprocess.Popen") as popen:
                fb = ScreenFeedback()
        self.assertFalse(fb.enabled)
        popen.assert_not_called()

    def test_a_helper_that_never_reads_cannot_block_handle_or_close(self):
        fb = ScreenFeedback(command=[sys.executable, "-c", "import time; time.sleep(60)"])
        started = time.monotonic()
        for i in range(20000):  # far more than a pipe holds: alternate states so each is sent
            fb.handle(state(i % 2 == 0))
        self.assertLess(time.monotonic() - started, 2.0)  # the hand thread was never held up
        started = time.monotonic()
        proc = fb._proc
        fb.close()
        self.assertLess(time.monotonic() - started, 4.0)
        self.assertIsNotNone(proc.poll())  # the stuck helper was killed

    def test_close_ends_the_helper(self):
        fb = ScreenFeedback(command=self.helper())
        proc = fb._proc
        fb.close()
        self.assertIsNotNone(proc.poll())
        self.assertFalse(fb.enabled)


class TestExecutorListeners(unittest.TestCase):
    def test_added_listener_is_called_after_the_existing_callback(self):
        ex = ActionExecutor(mouse_control_enabled=False)
        calls = []
        ex.set_on_action_executed(lambda m: calls.append(("first", m["n"])))
        ex.add_on_action_executed(lambda m: calls.append(("second", m["n"])))
        ex._send({"n": 1})
        self.assertEqual(calls, [("first", 1), ("second", 1)])

    def test_listener_works_without_an_existing_callback(self):
        ex = ActionExecutor(mouse_control_enabled=False)
        seen = []
        ex.add_on_action_executed(seen.append)
        ex._send({"n": 2})
        self.assertEqual(seen, [{"n": 2}])


if __name__ == "__main__":
    unittest.main()
