"""Key names -> Linux input key codes (for ydotool / uinput).

The codes are those of linux/input-event-codes.h. They name physical keys of
a US layout; which character a key types depends on the keyboard layout in
use, so single characters ("z", "ä", "-") are looked up on that layout
(``keyboard_layout.LayoutKeys``). Named keys (media, volume, function,
navigation, modifiers) are the same everywhere.

CODEMAP:
- KEY_CODES: name -> code (names as pyautogui uses them, plus common aliases)
- parse_combo("ctrl+shift+t") -> [29, 42, 20]; ValueError for an unknown key
- key_events(codes, count) -> ["29:1", "42:1", "20:1", "20:0", "42:0", "29:0"] (ydotool key args)
"""

from typing import Dict, List, Optional

from .keyboard_layout import LayoutKeys

KEY_CODES: Dict[str, int] = {
    "esc": 1, "escape": 1,
    "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10, "0": 11,
    "minus": 12, "-": 12, "equal": 13, "=": 13, "backspace": 14, "tab": 15,
    "q": 16, "w": 17, "e": 18, "r": 19, "t": 20, "y": 21, "u": 22, "i": 23, "o": 24, "p": 25,
    "[": 26, "]": 27, "enter": 28, "return": 28,
    "ctrl": 29, "control": 29, "ctrlleft": 29,
    "a": 30, "s": 31, "d": 32, "f": 33, "g": 34, "h": 35, "j": 36, "k": 37, "l": 38,
    ";": 39, "'": 40, "`": 41,
    "shift": 42, "shiftleft": 42, "\\": 43,
    "z": 44, "x": 45, "c": 46, "v": 47, "b": 48, "n": 49, "m": 50,
    ",": 51, ".": 52, "/": 53, "shiftright": 54,
    "alt": 56, "altleft": 56, "space": 57, "capslock": 58,
    "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64, "f7": 65, "f8": 66,
    "f9": 67, "f10": 68, "f11": 87, "f12": 88,
    "ctrlright": 97, "printscreen": 99, "altright": 100, "altgr": 100,
    "home": 102, "up": 103, "pageup": 104, "pgup": 104, "left": 105, "right": 106,
    "end": 107, "down": 108, "pagedown": 109, "pgdn": 109, "insert": 110,
    "delete": 111, "del": 111,
    "volumemute": 113, "mute": 113, "volumedown": 114, "volumeup": 115,
    "super": 125, "win": 125, "winleft": 125, "meta": 125, "command": 125,
    "nexttrack": 163, "next": 163,
    "playpause": 164, "play": 164, "pause": 164,
    "prevtrack": 165, "prev": 165, "stop": 166,
    "brightnessdown": 224, "brightnessup": 225,
}


def parse_combo(key: str, layout: Optional[LayoutKeys] = None) -> List[int]:
    """Key codes of a key or "+"-joined combination, in press order.

    Args:
        key: e.g. "volumeup", "z", "ctrl+shift+t"
        layout: keyboard layout in use; single characters are then looked up on
            it (may add shift or AltGr). Without it, the US positions are used.

    Raises:
        ValueError: empty input, an unknown key name, or a character the layout cannot type.
    """
    text = (key or "").strip().lower()
    if not text:
        raise ValueError("no key given")
    # "ctrl++" means ctrl and the "+" key (= shift+equal on US); keep it simple: "+" alone only
    parts = ["+"] if text == "+" else [p.strip() for p in text.split("+")]
    codes = []
    for part in parts:
        if layout is not None and len(part) == 1:
            found = layout.codes_for(part, KEY_CODES)
            if found is not None:
                codes.extend(found)
                continue
        if part == "+":
            codes.extend([KEY_CODES["shift"], KEY_CODES["="]])
            continue
        if part not in KEY_CODES:
            raise ValueError(f"unknown key: {part!r}")
        codes.append(KEY_CODES[part])
    return codes


def key_events(codes: List[int], count: int = 1) -> List[str]:
    """ydotool ``key`` arguments: all keys down in order, up in reverse, ``count`` times."""
    once = [f"{c}:1" for c in codes] + [f"{c}:0" for c in reversed(codes)]
    return once * max(1, int(count))
