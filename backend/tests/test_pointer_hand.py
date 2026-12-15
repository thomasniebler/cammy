"""Only one hand may drive the pointer (regression: two pointing hands made the
cursor jump between both fingertips on every frame)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.action_executor import ActionExecutor, ActionResult
from cammy.common.types import DetectedHand, GestureType, HandType


def hand(tip, gesture=GestureType.POINTING, conf=0.9, hand_type=HandType.RIGHT):
    lm = [[0.5, 0.5, 0.0] for _ in range(21)]
    lm[8] = [tip[0], tip[1], 0.0]
    return DetectedHand(gesture=gesture, gesture_confidence=conf, hand_type=hand_type, landmarks=lm)


class RecordingMouse:
    def __init__(self):
        self.moves = []
        self.tracked = None
        self.button_down = False

    def move(self, x, y, ts=None):
        self.moves.append((round(x, 3), round(y, 3)))
        self.tracked = (x, y)
        return ActionResult.SUCCESS

    def tracked_position(self):
        return self.tracked

    def press(self, lag, ts=None):
        self.button_down = True
        return ActionResult.SUCCESS

    def release(self, ts=None):
        self.button_down = False
        return ActionResult.SKIP

    def debug_state(self):
        return None

    def coast(self, ts=None):
        return ActionResult.SKIP

    def reset_smoothing(self):
        self.tracked = None

    def scroll(self, n):
        return ActionResult.SKIP


class TestSinglePointerHand(unittest.TestCase):
    def setUp(self):
        self.ex = ActionExecutor()
        self.mouse = RecordingMouse()
        self.ex._mouse_control = self.mouse

    def test_two_pointing_hands_move_the_cursor_with_one_of_them(self):
        left, right = (0.35, 0.42), (0.60, 0.40)
        for i in range(20):
            a = hand((left[0] + 0.001 * i, left[1]), conf=0.95, hand_type=HandType.LEFT)
            b = hand((right[0] + 0.001 * i, right[1]), conf=0.80)
            self.ex.execute([a, b])
        xs = [m[0] for m in self.mouse.moves]
        self.assertEqual(len(xs), 20)  # one move per frame, not two
        self.assertTrue(all(x < 0.45 for x in xs))  # always the more confident hand

    def test_the_driving_hand_keeps_control_when_confidences_change(self):
        a0, b0 = (0.35, 0.42), (0.60, 0.40)
        self.ex.execute([hand(a0, conf=0.95), hand(b0, conf=0.80)])
        # now the other hand scores higher, but the first one is the tracked one
        for i in range(10):
            self.ex.execute([hand((a0[0] + 0.002 * i, a0[1]), conf=0.70), hand(b0, conf=0.99)])
        self.assertTrue(all(m[0] < 0.45 for m in self.mouse.moves))

    def test_control_passes_on_when_the_driving_hand_goes_away(self):
        a0, b0 = (0.35, 0.42), (0.60, 0.40)
        self.ex.execute([hand(a0, conf=0.95), hand(b0, conf=0.80)])
        self.ex.execute([hand(b0, conf=0.80)])  # first hand is gone
        self.assertGreater(self.mouse.moves[-1][0], 0.55)

    def test_second_hand_cannot_press_or_click(self):
        self.ex.execute([hand((0.3, 0.4), conf=0.95),
                         hand((0.6, 0.4), gesture=GestureType.OK_SIGN, conf=0.8)])
        self.assertFalse(self.mouse.button_down)

    def test_single_hand_is_unaffected(self):
        self.ex.execute([hand((0.4, 0.4))])
        self.assertEqual(self.mouse.moves, [(0.4, 0.4)])

    def test_an_ignored_hands_pinch_does_not_keep_the_button_down(self):
        a, b = (0.35, 0.42), (0.60, 0.40)
        pinch = GestureType.OK_SIGN
        self.ex.execute([hand(a, pinch, 0.95), hand(b, pinch, 0.80)])
        self.assertTrue(self.mouse.button_down)
        # the driving (tracked) hand opens into pointing while the other keeps pinching
        self.ex.execute([hand(a, GestureType.POINTING, 0.95), hand(b, pinch, 0.80)])
        self.assertFalse(self.mouse.button_down)


class TestPointerDebugMessages(unittest.TestCase):
    def test_debug_state_is_sent_while_pointing_and_ended_once(self):
        ex = ActionExecutor()
        mouse = RecordingMouse()
        mouse.debug_state = lambda: {"raw": [0.4, 0.4], "track": [0.4, 0.4], "target": [0.4, 0.4],
                                     "status": "ok", "speed": 0.0, "button": False}
        ex._mouse_control = mouse
        events = []
        ex.set_on_action_executed(events.append)
        ex.execute([hand((0.4, 0.4))])
        sent = [e for e in events if e["type"] == "pointer_debug"]
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0]["active"])
        self.assertEqual(sent[0]["track"], [0.4, 0.4])
        mouse.debug_state = lambda: None
        ex.execute([])
        ex.execute([])
        ended = [e for e in events if e["type"] == "pointer_debug" and not e["active"]]
        self.assertEqual(len(ended), 1)  # once, not every frame


if __name__ == "__main__":
    unittest.main()
