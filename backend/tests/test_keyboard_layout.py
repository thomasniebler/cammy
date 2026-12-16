"""Tests for key presses that follow the keyboard layout in use."""

import json
import shutil
import unittest
from unittest import mock

from cammy.common import keyboard_layout as kl
from cammy.common.keyboard_layout import LayoutKeys, detect_layout, keysym_name, parse_keymap
from cammy.common.keys import KEY_CODES, parse_combo

# Shaped like `xkbcli compile-keymap --layout de` (codes are Linux codes + 8)
GERMAN = """
xkb_keycodes "(unnamed)" {
	<AE01>               = 10;
	<AE11>               = 20;
	<AD06>               = 29;
	<AD11>               = 34;
	<AD12>               = 35;
	<AB01>               = 52;
	<AB10>               = 61;
	alias <LatZ>         = <AD06>;
};
xkb_symbols "(unnamed)" {
	key <AE01>               {	[               1,          exclam,     onesuperior,      exclamdown ] };
	key <AE11>               {
		type= "FOUR_LEVEL",
		symbols[Group1]= [          ssharp,        question,       backslash,    questiondown ]
	};
	key <AD06>               {	[               z,               Z,       leftarrow,             yen ] };
	key <AD11>               {	[      udiaeresis,      Udiaeresis,  dead_diaeresis,  dead_abovering ] };
	key <AD12>               {	[            plus,        asterisk,      asciitilde,          macron ] };
	key <AB01>               {	[               y,               Y,  guillemetright,           U203A ] };
	key <AB10>               {	[           minus,      underscore,          endash,          emdash ] };
};
"""


def german_keys():
    return LayoutKeys(detect=lambda configured: ("de", "", "test"), load=lambda *_: parse_keymap(GERMAN))


class TestParseKeymap(unittest.TestCase):
    def test_letters_land_on_their_german_keys(self):
        keymap = parse_keymap(GERMAN)
        self.assertEqual(keymap["z"], (KEY_CODES["y"], 0))  # Z is where US has Y
        self.assertEqual(keymap["y"], (KEY_CODES["z"], 0))

    def test_levels_are_plain_shift_altgr(self):
        keymap = parse_keymap(GERMAN)
        self.assertEqual(keymap["exclam"], (2, 1))
        self.assertEqual(keymap["asciitilde"], (27, 2))
        self.assertNotIn("macron", keymap)  # level 4 is not used

    def test_multi_line_key_blocks_are_read(self):
        self.assertEqual(parse_keymap(GERMAN)["ssharp"], (12, 0))

    def test_lowest_level_wins(self):
        # backslash exists on AltGr+ß only here; a plain key elsewhere would win
        self.assertEqual(parse_keymap(GERMAN)["backslash"], (12, 2))


class TestKeysymName(unittest.TestCase):
    def test_names(self):
        self.assertEqual(keysym_name("z"), "z")
        self.assertEqual(keysym_name("7"), "7")
        self.assertEqual(keysym_name("ä"), "adiaeresis")
        self.assertEqual(keysym_name("-"), "minus")
        self.assertIsNone(keysym_name("volumeup"))
        self.assertIsNone(keysym_name("→"))


class TestParseComboWithLayout(unittest.TestCase):
    def test_z_and_y_follow_the_german_layout(self):
        self.assertEqual(parse_combo("z", german_keys()), [KEY_CODES["y"]])
        self.assertEqual(parse_combo("ctrl+z", german_keys()), [29, KEY_CODES["y"]])
        self.assertEqual(parse_combo("y", german_keys()), [KEY_CODES["z"]])

    def test_without_a_layout_the_us_positions_are_used(self):
        self.assertEqual(parse_combo("z"), [KEY_CODES["z"]])

    def test_umlaut_and_shifted_and_altgr_characters(self):
        keys = german_keys()
        self.assertEqual(parse_combo("ü", keys), [26])
        self.assertEqual(parse_combo("!", keys), [42, 2])
        self.assertEqual(parse_combo("~", keys), [100, 27])
        self.assertEqual(parse_combo("+", keys), [27])  # a plain key on German
        self.assertEqual(parse_combo("-", keys), [53])

    def test_named_keys_do_not_depend_on_the_layout(self):
        self.assertEqual(parse_combo("volumeup", german_keys()), [115])
        self.assertEqual(parse_combo("ctrl+shift+f5", german_keys()), [29, 42, 63])

    def test_a_character_the_layout_lacks_is_an_error(self):
        with self.assertRaises(ValueError):
            parse_combo("ö", german_keys())  # not in the shortened test keymap

    def test_qwertz_swap_without_xkbcli(self):
        keys = LayoutKeys(detect=lambda configured: ("de", "", "test"), load=lambda *_: None)
        self.assertEqual(parse_combo("z", keys), [KEY_CODES["y"]])
        self.assertEqual(parse_combo("a", keys), [KEY_CODES["a"]])

    def test_us_layout_without_xkbcli_is_unchanged(self):
        keys = LayoutKeys(detect=lambda configured: ("us", "", "test"), load=lambda *_: None)
        self.assertEqual(parse_combo("z", keys), [KEY_CODES["z"]])


class TestDetectLayout(unittest.TestCase):
    def _detect(self, configured="auto", env=None, devices=None, localectl=None):
        return detect_layout(
            configured,
            env=env or {},
            hyprland_request=lambda cmd: json.dumps(devices) if devices is not None else None,
            localectl=lambda: localectl,
        )

    def test_configured_value_wins(self):
        self.assertEqual(self._detect("de:nodeadkeys", env={"LANG": "en_US.UTF-8"}), ("de", "nodeadkeys", "config"))

    def test_hyprland_keyboard_ydotool_types_on(self):
        devices = {"keyboards": [
            {"name": "at-keyboard", "layout": "us", "variant": "", "main": True},
            {"name": "ydotoold-virtual-device", "layout": "us,de", "variant": ",nodeadkeys", "active_layout_index": 1},
        ]}
        self.assertEqual(self._detect(devices=devices), ("de", "nodeadkeys", "Hyprland"))

    def test_hyprland_main_keyboard_otherwise(self):
        devices = {"keyboards": [
            {"name": "other", "layout": "fr", "variant": ""},
            {"name": "at-keyboard", "layout": "de", "variant": "", "main": True},
        ]}
        self.assertEqual(self._detect(devices=devices), ("de", "", "Hyprland"))

    def test_environment_then_localectl_then_locale(self):
        self.assertEqual(self._detect(env={"XKB_DEFAULT_LAYOUT": "ch,us", "XKB_DEFAULT_VARIANT": "fr"})[:2], ("ch", "fr"))
        self.assertEqual(self._detect(localectl=("gb", "")), ("gb", "", "localectl"))
        self.assertEqual(self._detect(env={"LANG": "de_DE.UTF-8"}), ("de", "", "locale"))
        self.assertEqual(self._detect(env={"LANG": "en_US.UTF-8"}), ("us", "", "locale"))
        self.assertEqual(self._detect(env={"LC_ALL": "de_AT.UTF-8", "LANG": "en_US.UTF-8"})[0], "at")

    def test_nothing_known_means_us(self):
        self.assertEqual(self._detect(env={"LANG": "C"}), ("us", "", "default"))

    def test_broken_hyprland_answer_is_ignored(self):
        self.assertEqual(
            detect_layout("auto", env={"LANG": "de_DE"}, hyprland_request=lambda cmd: "not json", localectl=lambda: None),
            ("de", "", "locale"),
        )


class TestLayoutKeysCaching(unittest.TestCase):
    def test_layout_is_looked_up_again_after_a_while_and_keymaps_are_cached(self):
        now = [0.0]
        layouts = [("us", "", "t"), ("de", "", "t")]
        loads = []

        def load(layout, variant):
            loads.append(layout)
            return parse_keymap(GERMAN) if layout == "de" else {"z": (KEY_CODES["z"], 0)}

        keys = LayoutKeys(detect=lambda configured: layouts[0], load=load, clock=lambda: now[0])
        self.assertEqual(parse_combo("z", keys), [KEY_CODES["z"]])
        layouts.pop(0)
        self.assertEqual(parse_combo("z", keys), [KEY_CODES["z"]])  # still trusted
        now[0] += kl.REDETECT_S + 1
        self.assertEqual(parse_combo("z", keys), [KEY_CODES["y"]])
        parse_combo("z", keys)
        self.assertEqual(loads, ["us", "de"])


@unittest.skipUnless(shutil.which("xkbcli"), "xkbcli not installed")
class TestRealXkbcli(unittest.TestCase):
    def test_german_keymap_from_xkbcli(self):
        keymap = kl.load_keymap("de")
        self.assertEqual(keymap["z"], (KEY_CODES["y"], 0))
        self.assertEqual(keymap["odiaeresis"][1], 0)

    def test_unknown_layout_gives_none(self):
        self.assertIsNone(kl.load_keymap("no-such-layout"))


class TestYdotoolUsesTheLayout(unittest.TestCase):
    def test_press_sends_the_layout_key(self):
        import cammy.action_executor as ae

        keyboard = ae.YdotoolKeyboard.__new__(ae.YdotoolKeyboard)
        keyboard._ydotool, keyboard._env, keyboard._layout = "/usr/bin/ydotool", {}, german_keys()
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as run:
            self.assertTrue(keyboard.press("ctrl+z"))
        self.assertEqual(run.call_args[0][0][2:], ["29:1", "21:1", "21:0", "29:0"])
