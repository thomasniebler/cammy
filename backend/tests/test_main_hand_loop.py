"""Tests for CammyApp._hand_processing_loop."""

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.common import CammyConfig
from cammy.main import CammyApp


def make_app(frames, executor=None, pipeline=None):
    """App whose camera yields ``frames`` then stops the loop."""
    app = CammyApp(config=CammyConfig())
    app.HAND_STALE_RELEASE_S = 0.0
    app._running = True
    app._server = None
    app._action_executor = executor
    app._hand_pipeline = pipeline or Mock(process=Mock(return_value=[]))
    it = iter(frames)

    def wait(previous, timeout=0.1):
        try:
            nxt = next(it)
        except StopIteration:
            app._running = False
            return None
        return nxt

    app._camera = Mock()
    app._camera.is_running.return_value = True
    app._camera.wait_for_new_frame.side_effect = wait
    return app


class TestHandLoop(unittest.TestCase):
    def test_processes_each_frame_and_releases_on_exit(self):
        executor = Mock()
        executor.execute.return_value = []
        app = make_app([Mock(frame=1), Mock(frame=2)], executor)
        app._config.action.enabled = True
        app._hand_processing_loop()
        self.assertEqual(executor.execute.call_count, 2)
        executor.release_drag.assert_called()

    def test_pipeline_error_does_not_kill_loop_and_releases(self):
        executor = Mock()
        pipeline = Mock()
        pipeline.process.side_effect = [RuntimeError("boom"), []]
        app = make_app([Mock(), Mock()], executor, pipeline)
        app._config.action.enabled = True
        app._hand_processing_loop()
        self.assertEqual(pipeline.process.call_count, 2)
        self.assertEqual(executor.execute.call_count, 1)
        executor.release_drag.assert_called()

    def test_disabled_actions_release_drag(self):
        executor = Mock()
        app = make_app([Mock()], executor)
        app._config.action.enabled = False
        app._hand_processing_loop()
        executor.execute.assert_not_called()
        executor.release_drag.assert_called()

    def test_stale_frames_release_drag(self):
        executor = Mock()
        app = make_app([Mock(), None, None], executor)  # None = timeout, no new frame
        app._config.action.enabled = True
        executor.execute.return_value = []
        app._hand_processing_loop()
        self.assertGreaterEqual(executor.release_drag.call_count, 2)

    def test_runs_without_executor(self):
        app = make_app([Mock()], None)
        app._hand_processing_loop()  # must not raise


if __name__ == "__main__":
    unittest.main()
