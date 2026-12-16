"""Tests for stable hand ids, the ydotool key backend and gesture mapping management."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cammy.action_executor as ae
from cammy.action_executor import (
    ActionExecutor,
    ActionMapper,
    ActionResult,
    KeyPressAction,
    YdotoolKeyboard,
)
from cammy.common.commands import (
    FORMER_DEFAULT_COMMANDS,
    FORMER_DEFAULT_GESTURE_MAPPINGS,
    CommandDef,
    CommandsManager,
)
from cammy.common.engage import EngageGate
from cammy.common.hand_tracker import HandTracker, palm_center
from cammy.common.keys import key_events, parse_combo
from cammy.common.metrics import SystemMetrics
from cammy.common.pinch import PinchTracker
from cammy.common.types import GestureType, HandType
from cammy.hand_pipeline import GestureStabilizer, HandPipeline
from cammy.server import RestAPI

try:
    from fastapi.testclient import TestClient

    HAVE_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_CLIENT = False


def hand_at(x, y):
    """21 landmarks of a small hand whose palm centre is (x, y)."""
    return [[x + 0.01 * ((i % 5) - 2), y + 0.01 * ((i // 5) - 2), 0.0] for i in range(21)]


class TestHandTracker(unittest.TestCase):
    def test_palm_center_needs_21_landmarks(self):
        self.assertIsNone(palm_center([]))
        cx, cy = palm_center(hand_at(0.3, 0.6))
        self.assertAlmostEqual(cx, 0.3, places=1)
        self.assertAlmostEqual(cy, 0.6, places=1)

    def test_id_follows_a_moving_hand(self):
        t = HandTracker()
        first = t.assign([hand_at(0.2, 0.5)])[0]
        for step in range(1, 10):
            self.assertEqual(t.assign([hand_at(0.2 + 0.05 * step, 0.5)]), [first])

    def test_ids_survive_a_swap_of_list_order(self):
        """MediaPipe may list the same two hands in any order."""
        t = HandTracker()
        a, b = t.assign([hand_at(0.2, 0.5), hand_at(0.8, 0.5)])
        self.assertNotEqual(a, b)
        self.assertEqual(t.assign([hand_at(0.8, 0.5), hand_at(0.2, 0.5)]), [b, a])

    def test_short_dropout_keeps_the_id_long_one_retires_it(self):
        t = HandTracker(hold_frames=3)
        first = t.assign([hand_at(0.5, 0.5)])[0]
        for _ in range(3):
            t.assign([])
        self.assertEqual(t.assign([hand_at(0.5, 0.5)]), [first])
        for _ in range(4):
            t.assign([])
        self.assertNotEqual(t.assign([hand_at(0.5, 0.5)]), [first])

    def test_a_hand_far_away_is_a_new_hand(self):
        t = HandTracker(max_distance=0.25)
        first = t.assign([hand_at(0.1, 0.1)])[0]
        self.assertNotEqual(t.assign([hand_at(0.9, 0.9)])[0], first)

    def test_second_hand_gets_its_own_id(self):
        t = HandTracker()
        first = t.assign([hand_at(0.3, 0.5)])[0]
        ids = t.assign([hand_at(0.31, 0.5), hand_at(0.7, 0.5)])
        self.assertEqual(ids[0], first)
        self.assertNotEqual(ids[1], first)

    def test_two_hands_moving_the_same_way_keep_their_ids(self):
        """The left hand lands nearer to the right hand's old place than to its own."""
        t = HandTracker()
        a, b = t.assign([hand_at(0.20, 0.5), hand_at(0.40, 0.5)])
        self.assertEqual(t.assign([hand_at(0.32, 0.5), hand_at(0.50, 0.5)]), [a, b])


class TestPipelineHandIds(unittest.TestCase):
    def _pipeline(self, frames):
        frames = iter(frames)

        class Det:
            def detect(self, frame):
                return next(frames)

        class Cls:
            def classify(self, lm, ht):
                return GestureType.THUMBS_UP, 0.9

        class Learned:
            def capture_status(self):
                return None

        p = HandPipeline.__new__(HandPipeline)
        p._detector, p._classifier, p.learned = Det(), Cls(), Learned()
        p._max_hands, p._min_confidence = 2, 0.8
        p._metrics = SystemMetrics()
        p._stabilizer, p._pinch, p._tracker = GestureStabilizer(), PinchTracker(), HandTracker()
        p._held_conf = {}
        return p

    def test_id_is_stable_although_handedness_flips(self):
        def det(x, hand_type):
            return [{"landmarks": hand_at(x, 0.5), "hand_type": hand_type, "confidence": 1.0}]

        p = self._pipeline([det(0.40, HandType.LEFT), det(0.42, HandType.RIGHT), det(0.44, HandType.LEFT)])
        ids = [p.process(None)[0].id for _ in range(3)]
        self.assertEqual(len(set(ids)), 1)

    def test_two_hands_keep_their_ids_when_the_order_swaps(self):
        def hand(x):
            return {"landmarks": hand_at(x, 0.5), "hand_type": HandType.RIGHT, "confidence": 1.0}

        p = self._pipeline([[hand(0.2), hand(0.8)], [hand(0.8), hand(0.2)]])
        a = {round(h.landmarks[0][0], 1): h.id for h in p.process(None)}
        b = {round(h.landmarks[0][0], 1): h.id for h in p.process(None)}
        self.assertEqual(a, b)
        self.assertEqual(len(set(a.values())), 2)


class TestKeys(unittest.TestCase):
    def test_single_keys_and_aliases(self):
        self.assertEqual(parse_combo("play"), [164])
        self.assertEqual(parse_combo("PlayPause"), [164])
        self.assertEqual(parse_combo("volumeup"), [115])
        self.assertEqual(parse_combo("nexttrack"), [163])

    def test_combination_in_press_order(self):
        self.assertEqual(parse_combo("ctrl+shift+t"), [29, 42, 20])
        self.assertEqual(parse_combo(" super + 1 "), [125, 2])

    def test_unknown_and_empty_are_rejected(self):
        for bad in ("", "  ", "ctrl+nonsense", "hyperkey"):
            with self.assertRaises(ValueError):
                parse_combo(bad)

    def test_events_press_in_order_release_in_reverse(self):
        self.assertEqual(key_events([29, 46]), ["29:1", "46:1", "46:0", "29:0"])
        self.assertEqual(key_events([115], count=2), ["115:1", "115:0", "115:1", "115:0"])


def make_keyboard(which="/usr/bin/ydotool", socket_exists=True, returncode=0):
    """A YdotoolKeyboard with the system mocked; returns (keyboard, recorded commands)."""
    ran = []

    def fake_run(cmd, **kw):
        ran.append((cmd, kw.get("env", {}).get("YDOTOOL_SOCKET")))
        return subprocess.CompletedProcess(cmd, returncode, stdout=b"", stderr=b"")

    patches = [
        mock.patch.dict("os.environ", {"XDG_RUNTIME_DIR": "/run/user/1"}, clear=True),
        mock.patch("os.path.exists", return_value=socket_exists),
        mock.patch("shutil.which", return_value=which),
        mock.patch("subprocess.run", side_effect=fake_run),
        # The keyboard layout has its own tests (test_keyboard_layout.py)
        mock.patch("cammy.common.keyboard_layout.detect_layout", return_value=("us", "", "test")),
        mock.patch("cammy.common.keyboard_layout.load_keymap", return_value=None),
    ]
    return patches, ran


class TestYdotoolKeyboard(unittest.TestCase):
    def _with(self, **kw):
        patches, ran = make_keyboard(**kw)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return ran

    def test_unavailable_without_binary_or_daemon(self):
        self._with(which=None)
        self.assertFalse(YdotoolKeyboard().available)

    def test_unavailable_without_socket(self):
        self._with(socket_exists=False)
        self.assertFalse(YdotoolKeyboard().available)

    def test_press_sends_key_events_to_the_daemon_socket(self):
        ran = self._with()
        kb = YdotoolKeyboard()
        self.assertTrue(kb.available)
        self.assertTrue(kb.press("ctrl+c"))
        cmd, socket = ran[-1]
        self.assertEqual(cmd, ["/usr/bin/ydotool", "key", "29:1", "46:1", "46:0", "29:0"])
        self.assertEqual(socket, "/run/user/1/.ydotool_socket")

    def test_key_press_action_prefers_ydotool(self):
        ran = self._with()
        action = KeyPressAction()
        self.assertEqual(action.backend, "ydotool")
        self.assertEqual(action.execute({"key": "volumeup", "count": 2}), ActionResult.SUCCESS)
        self.assertEqual(ran[-1][0][2:], ["115:1", "115:0", "115:1", "115:0"])

    def test_unknown_key_and_failing_ydotool_are_failures(self):
        self._with(returncode=1)
        action = KeyPressAction()
        self.assertEqual(action.execute({"key": "play"}), ActionResult.FAILURE)
        self.assertEqual(action.execute({"key": "nonsense"}), ActionResult.FAILURE)


class TestKeyPressFallback(unittest.TestCase):
    def test_pyautogui_uses_hotkey_for_combinations(self):
        calls = []

        class FakePyautogui:
            def press(self, key):
                calls.append(("press", key))

            def hotkey(self, *keys):
                calls.append(("hotkey", keys))

        action = KeyPressAction()
        action._ydotool, action._pyautogui = None, FakePyautogui()
        self.assertEqual(action.backend, "pyautogui")
        action.execute({"key": "ctrl+c"})
        action.execute({"key": "play"})
        self.assertEqual(calls, [("hotkey", ("ctrl", "c")), ("press", "play")])

    def test_no_backend_is_reported_as_skip(self):
        action = KeyPressAction()
        action._ydotool, action._pyautogui = None, None
        self.assertIsNone(action.backend)
        self.assertEqual(action.execute({"key": "play"}), ActionResult.SKIP)

    def test_skipped_action_is_announced_as_skip(self):
        executor = ActionExecutor(
            mapper=ActionMapper(mapping={GestureType.THUMBS_UP: "volume_up"}), mouse_control_enabled=False
        )
        executor._key_press._ydotool = executor._key_press._pyautogui = None
        sent = []
        executor.set_on_action_executed(sent.append)
        from cammy.common.types import DetectedHand

        executor.execute([DetectedHand(gesture=GestureType.THUMBS_UP, gesture_confidence=0.9)])
        fired = [m for m in sent if m.get("type") == "action_executed"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["result"], "skip")


MUTE = CommandDef(name="mute", label="Mute", type="keypress", payload={"key": "volumemute"})


def former_defaults_file(path, commands=None, mappings=None):
    """A commands.json as Cammy wrote it when it still started with defaults."""
    data = {
        "commands": dict(FORMER_DEFAULT_COMMANDS if commands is None else commands),
        "gesture_mappings": dict(FORMER_DEFAULT_GESTURE_MAPPINGS if mappings is None else mappings),
    }
    path.write_text(json.dumps(data))


class TestCommandsPersistence(unittest.TestCase):
    def setUp(self):
        self.file = Path(tempfile.mkdtemp()) / "commands.json"

    def test_starts_without_commands_and_mappings(self):
        manager = CommandsManager(self.file)
        self.assertEqual(manager.get_commands(), {})
        self.assertEqual(manager.get_gesture_mappings(), {})

    def test_file_without_sections_gets_no_defaults(self):
        self.file.write_text(json.dumps({}))
        manager = CommandsManager(self.file)
        self.assertEqual(manager.get_commands(), {})
        self.assertEqual(manager.get_gesture_mappings(), {})

    def test_own_command_and_mapping_survive_a_restart(self):
        manager = CommandsManager(self.file)
        manager.upsert_command(MUTE)
        manager.set_gesture_mapping("peace", "mute")
        again = CommandsManager(self.file)
        self.assertEqual(list(again.get_commands()), ["mute"])
        self.assertEqual(again.get_gesture_mappings(), {"peace": "mute"})

    def test_removed_mapping_stays_removed_after_restart(self):
        manager = CommandsManager(self.file)
        manager.upsert_command(MUTE)
        manager.set_gesture_mapping("peace", "mute")
        manager.remove_gesture_mapping("peace")
        self.assertNotIn("peace", CommandsManager(self.file).get_gesture_mappings())


class TestFormerDefaultsCleanup(unittest.TestCase):
    def setUp(self):
        self.file = Path(tempfile.mkdtemp()) / "commands.json"

    def test_untouched_former_defaults_are_removed(self):
        former_defaults_file(self.file)
        manager = CommandsManager(self.file)
        self.assertEqual(manager.get_commands(), {})
        self.assertEqual(manager.get_gesture_mappings(), {})

    def test_own_command_and_mapping_stay(self):
        commands = dict(FORMER_DEFAULT_COMMANDS, lights={"label": "Lights", "type": "shell",
                                                         "payload": {"command": "true"}, "cooldown_ms": 1000})
        former_defaults_file(self.file, commands, dict(FORMER_DEFAULT_GESTURE_MAPPINGS, swipe_up="lights"))
        manager = CommandsManager(self.file)
        self.assertEqual(list(manager.get_commands()), ["lights"])
        self.assertEqual(manager.get_gesture_mappings(), {"swipe_up": "lights"})

    def test_changed_default_command_stays(self):
        commands = dict(FORMER_DEFAULT_COMMANDS)
        commands["volume_up"] = dict(commands["volume_up"], payload={"key": "volumeup", "count": 5})
        former_defaults_file(self.file, commands)
        manager = CommandsManager(self.file)
        self.assertEqual(list(manager.get_commands()), ["volume_up"])
        # ... and so does the gesture that runs it
        self.assertEqual(manager.get_gesture_mappings(), {"thumbs_up": "volume_up"})

    def test_default_command_mapped_by_the_user_stays_with_that_mapping(self):
        former_defaults_file(self.file, mappings={"thumbs_up": "volume_up", "swipe_right": "media_next"})
        manager = CommandsManager(self.file)
        self.assertEqual(list(manager.get_commands()), ["media_next"])
        self.assertEqual(manager.get_gesture_mappings(), {"swipe_right": "media_next"})

    def test_default_gesture_remapped_by_the_user_stays(self):
        former_defaults_file(self.file, mappings={"thumbs_up": "volume_mute"})
        manager = CommandsManager(self.file)
        self.assertEqual(manager.get_gesture_mappings(), {"thumbs_up": "volume_mute"})
        self.assertEqual(list(manager.get_commands()), ["volume_mute"])

    def test_cleanup_runs_once(self):
        former_defaults_file(self.file)
        manager = CommandsManager(self.file)
        # The user adds a former default again by hand, on purpose
        manager.upsert_command(CommandDef(name="volume_up", **FORMER_DEFAULT_COMMANDS["volume_up"]))
        manager.set_gesture_mapping("thumbs_up", "volume_up")
        again = CommandsManager(self.file)
        self.assertEqual(list(again.get_commands()), ["volume_up"])
        self.assertEqual(again.get_gesture_mappings(), {"thumbs_up": "volume_up"})


class TestReservedGestures(unittest.TestCase):
    def test_pointer_engage_and_scroll_gestures_are_reserved(self):
        executor = ActionExecutor(engage_gate=EngageGate(), scroll_gesture=GestureType.PEACE)
        reserved = executor.reserved_gestures()
        self.assertEqual(
            set(reserved), {"pointing", "ok_sign", "open_palm", "fist", "peace"}
        )

    def test_nothing_reserved_without_mouse_control(self):
        executor = ActionExecutor(mouse_control_enabled=False, engage_gate=EngageGate())
        self.assertEqual(executor.reserved_gestures(), {})

    def test_remove_mapping_in_memory(self):
        mapper = ActionMapper(mapping={GestureType.FIST: "media_pause"})
        self.assertIsNotNone(mapper.get_action(GestureType.FIST))
        mapper.remove_mapping(GestureType.FIST)
        self.assertIsNone(mapper.get_action(GestureType.FIST))


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestMappingEndpoints(unittest.TestCase):
    def setUp(self):
        self.manager = CommandsManager(Path(tempfile.mkdtemp()) / "commands.json")
        for name in ("volume_up", "volume_mute"):
            self.manager.upsert_command(CommandDef(name=name, **FORMER_DEFAULT_COMMANDS[name]))
        self.manager.set_gesture_mapping("thumbs_up", "volume_up")
        self.executor = ActionExecutor(
            mapper=ActionMapper(commands_manager=self.manager), engage_gate=EngageGate()
        )
        api = RestAPI()
        api.set_dependencies(action_executor=self.executor, commands_manager=self.manager)
        self.client = TestClient(api.create_app())

    def test_lists_all_gestures_with_reservations_and_key_backend(self):
        data = self.client.get("/api/gestures/mapping").json()
        names = {g["name"]: g["reserved"] for g in data["gestures"]}
        self.assertIn("thumbs_down", names)
        self.assertIsNone(names["thumbs_up"])
        self.assertIsNotNone(names["pointing"])
        self.assertIn("key_backend", data)

    def test_unmap_then_map_again(self):
        self.assertEqual(self.client.delete("/api/gestures/mapping/thumbs_up").status_code, 200)
        self.assertNotIn("thumbs_up", self.client.get("/api/gestures/mapping").json()["mappings"])
        # The gesture is still offered, so it can be mapped again
        self.assertIn(
            "thumbs_up",
            [g["name"] for g in self.client.get("/api/gestures/mapping").json()["gestures"]],
        )
        r = self.client.post("/api/gestures/mapping", json={"gesture": "thumbs_up", "action": "volume_mute"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            self.client.get("/api/gestures/mapping").json()["mappings"]["thumbs_up"]["action"],
            "volume_mute",
        )

    def test_gesture_stays_listed_after_its_command_is_deleted(self):
        self.client.delete("/api/commands/volume_up")
        data = self.client.get("/api/gestures/mapping").json()
        self.assertNotIn("thumbs_up", data["mappings"])
        self.assertIn("thumbs_up", [g["name"] for g in data["gestures"]])

    def test_rejects_unknown_command_and_gesture(self):
        r = self.client.post("/api/gestures/mapping", json={"gesture": "thumbs_up", "action": "nope"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/gestures/mapping", json={"gesture": "wave", "action": "volume_up"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.delete("/api/gestures/mapping/wave").status_code, 400)


if __name__ == "__main__":
    unittest.main()
