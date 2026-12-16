"""Which key types which character on the keyboard layout in use.

ydotool presses *physical* keys (Linux key codes); the compositor's keyboard
layout decides which character comes out. To type "z" on a German layout the
key labelled "Y" on a US keyboard has to be pressed. This module finds the
layout in use and, through ``xkbcli`` (libxkbcommon), the key for a character.

CODEMAP:
- detect_layout(): (layout, variant, source) from config, Hyprland, environment, localectl, locale
- parse_keymap(text): xkb keymap text -> {keysym name: (key code, level)}
- load_keymap(layout, variant): the same through ``xkbcli compile-keymap`` (None if unavailable)
- keysym_name(char): "ä" -> "adiaeresis", "-" -> "minus"
- LayoutKeys: character -> key codes (with shift / AltGr) for the layout in use
"""

import json
import os
import re
import shutil
import socket
import subprocess
import time
from typing import Callable, Dict, List, Optional, Tuple

from .logging import setup_logger

logger = setup_logger(__name__)

KEY_SHIFT = 42
KEY_ALTGR = 100
# xkb key codes are the Linux input codes plus 8
XKB_OFFSET = 8
# How long a detected layout is trusted before it is looked up again
REDETECT_S = 10.0

# Layouts whose letters differ from US only by swapped Y and Z; used when xkbcli is missing
QWERTZ_LAYOUTS = {"de", "at", "ch", "cz", "sk", "hu", "si", "hr"}

# Characters whose xkb keysym name is not the character itself
_KEYSYM_NAMES = {
    " ": "space", "-": "minus", "+": "plus", "=": "equal", ",": "comma", ".": "period",
    "/": "slash", "\\": "backslash", ";": "semicolon", ":": "colon", "'": "apostrophe",
    '"': "quotedbl", "`": "grave", "[": "bracketleft", "]": "bracketright",
    "{": "braceleft", "}": "braceright", "(": "parenleft", ")": "parenright",
    "<": "less", ">": "greater", "!": "exclam", "?": "question", "@": "at",
    "#": "numbersign", "$": "dollar", "%": "percent", "&": "ampersand", "*": "asterisk",
    "_": "underscore", "|": "bar", "~": "asciitilde", "^": "asciicircum",
    "ä": "adiaeresis", "ö": "odiaeresis", "ü": "udiaeresis", "ß": "ssharp",
    "é": "eacute", "è": "egrave", "à": "agrave", "ç": "ccedilla", "ù": "ugrave",
    "ñ": "ntilde", "å": "aring", "æ": "ae", "ø": "oslash", "€": "EuroSign",
}


def keysym_name(char: str) -> Optional[str]:
    """xkb keysym name of a single character, None if this module does not know it."""
    if len(char) != 1:
        return None
    if char in _KEYSYM_NAMES:
        return _KEYSYM_NAMES[char]
    if char.isascii() and char.isalnum():
        return char
    return None


def parse_keymap(text: str) -> Dict[str, Tuple[int, int]]:
    """Read an xkb keymap (``xkbcli compile-keymap`` output).

    Returns:
        keysym name -> (Linux key code, level); level 0 = plain, 1 = with shift,
        2 = with AltGr. Of several keys for one keysym the lowest level wins.
    """
    codes = {
        name: int(code) - XKB_OFFSET
        for name, code in re.findall(r"<(\w+)>\s*=\s*(\d+);", text)
    }
    symbols: Dict[str, Tuple[int, int]] = {}
    # First symbol list of each key = the first (active by default) layout group
    for name, body in re.findall(r"key\s+<(\w+)>\s*\{(.*?)\};", text, re.DOTALL):
        code = codes.get(name)
        if code is None or code <= 0:
            continue
        # Either a bare "[ a, A ]" or 'type= "...", symbols[Group1]= [ a, A ]'
        found = re.search(r"symbols\[\w+\]\s*=\s*\[([^\]]*)\]", body) or re.search(r"\[([^\]]*)\]", body)
        if not found:
            continue
        levels = found.group(1)
        for level, sym in enumerate(s.strip() for s in levels.split(",")):
            if level > 2:
                break
            if sym and sym != "NoSymbol" and (sym not in symbols or level < symbols[sym][1]):
                symbols[sym] = (code, level)
    return symbols


def load_keymap(layout: str, variant: str = "") -> Optional[Dict[str, Tuple[int, int]]]:
    """Keymap of a layout through xkbcli; None when xkbcli is missing or fails."""
    xkbcli = shutil.which("xkbcli")
    if not xkbcli:
        return None
    cmd = [xkbcli, "compile-keymap", "--layout", layout]
    if variant:
        cmd += ["--variant", variant]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning(f"xkbcli failed: {e}")
        return None
    if r.returncode != 0:
        logger.warning(f"xkbcli does not know layout {layout!r} {variant!r}: {r.stderr.strip()[:200]}")
        return None
    return parse_keymap(r.stdout) or None


def _hyprland_request(command: str) -> Optional[str]:
    """One request on the Hyprland IPC socket; None when not on Hyprland or on any error."""
    sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if not sig or not hasattr(os, "getuid"):
        return None
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(f"{runtime}/hypr/{sig}/.socket.sock")
            s.sendall(command.encode())
            chunks = []
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks).decode(errors="replace")
    except OSError:
        return None


def _pick(layouts: str, variants: str, index: int = 0) -> Tuple[str, str]:
    """One entry of comma-separated layout/variant lists ("us,de", ",nodeadkeys")."""
    names = [n.strip() for n in layouts.split(",")]
    kinds = [v.strip() for v in (variants or "").split(",")]
    if not 0 <= index < len(names):
        index = 0
    return names[index], kinds[index] if index < len(kinds) else ""


def _from_hyprland(request: Callable[[str], Optional[str]]) -> Optional[Tuple[str, str]]:
    """Layout of the keyboard ydotool types on (else the main keyboard) on Hyprland."""
    try:
        keyboards = json.loads(request("j/devices") or "{}").get("keyboards", [])
    except (ValueError, AttributeError):
        return None
    keyboards = [k for k in keyboards if isinstance(k, dict) and k.get("layout")]
    if not keyboards:
        return None
    chosen = next((k for k in keyboards if "ydotool" in str(k.get("name", ""))), None)
    chosen = chosen or next((k for k in keyboards if k.get("main")), keyboards[0])
    try:
        index = int(chosen.get("active_layout_index", 0))
    except (TypeError, ValueError):
        index = 0
    return _pick(str(chosen["layout"]), str(chosen.get("variant", "")), index)


def _from_localectl() -> Optional[Tuple[str, str]]:
    localectl = shutil.which("localectl")
    if not localectl:
        return None
    try:
        out = subprocess.run([localectl, "status"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    layout = re.search(r"X11 Layout:\s*(\S+)", out)
    if not layout or layout.group(1) in ("n/a", "(unset)"):
        return None
    variant = re.search(r"X11 Variant:\s*(\S+)", out)
    return _pick(layout.group(1), variant.group(1) if variant else "")


def detect_layout(
    configured: str = "auto",
    env: Optional[Dict[str, str]] = None,
    hyprland_request: Callable[[str], Optional[str]] = _hyprland_request,
    localectl: Callable[[], Optional[Tuple[str, str]]] = _from_localectl,
) -> Tuple[str, str, str]:
    """The keyboard layout in use as (layout, variant, where it was found).

    Order: the configured value ("de" or "de:nodeadkeys"; "auto" = detect), the
    compositor (Hyprland), ``$XKB_DEFAULT_LAYOUT``, ``localectl``, the language
    of the locale (``$LC_ALL`` / ``$LANG``), and finally "us".
    """
    env = os.environ if env is None else env
    if configured and configured != "auto":
        layout, _, variant = configured.partition(":")
        return layout.strip(), variant.strip(), "config"

    found = _from_hyprland(hyprland_request)
    if found:
        return found[0], found[1], "Hyprland"

    if env.get("XKB_DEFAULT_LAYOUT"):
        layout, variant = _pick(env["XKB_DEFAULT_LAYOUT"], env.get("XKB_DEFAULT_VARIANT", ""))
        return layout, variant, "XKB_DEFAULT_LAYOUT"

    found = localectl()
    if found:
        return found[0], found[1], "localectl"

    locale = env.get("LC_ALL") or env.get("LANG") or ""
    match = re.match(r"([a-z]{2})_([A-Z]{2})", locale)
    if match:
        # en_US -> us, en_GB -> gb, de_DE -> de: the country names the layout better
        return match.group(2).lower(), "", "locale"
    return "us", "", "default"


class LayoutKeys:
    """Key codes for a character on the keyboard layout in use."""

    def __init__(
        self,
        configured: str = "auto",
        detect: Optional[Callable[..., Tuple[str, str, str]]] = None,
        load: Optional[Callable[[str, str], Optional[Dict[str, Tuple[int, int]]]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """
        Args:
            configured: "auto" or a layout such as "de" / "de:nodeadkeys"
            detect: replaces detect_layout (tests)
            load: replaces load_keymap (tests)
            clock: monotonic seconds
        """
        self._configured = configured
        self._detect = detect or detect_layout
        self._load = load or load_keymap
        self._clock = clock
        self._layout: Optional[Tuple[str, str]] = None
        self._checked = -1e9
        self._keymaps: Dict[Tuple[str, str], Optional[Dict[str, Tuple[int, int]]]] = {}

    @property
    def layout(self) -> Tuple[str, str]:
        """(layout, variant) in use; looked up again every few seconds (it can be switched)."""
        now = self._clock()
        if self._layout is None or now - self._checked > REDETECT_S:
            layout, variant, source = self._detect(self._configured)
            if (layout, variant) != self._layout:
                logger.info(f"Keys follow keyboard layout {layout!r} {variant!r} (from {source})")
            self._layout = (layout, variant)
            self._checked = now
        return self._layout

    def _keymap(self) -> Optional[Dict[str, Tuple[int, int]]]:
        layout = self.layout
        if layout not in self._keymaps:
            keymap = self._load(*layout)
            if keymap is None and layout[0] != "us":
                logger.warning(
                    f"No keymap for layout {layout[0]!r} (is xkbcli from libxkbcommon installed?): "
                    "only the Y/Z swap of QWERTZ layouts is applied"
                )
            self._keymaps[layout] = keymap
        return self._keymaps[layout]

    def codes_for(self, char: str, us_codes: Dict[str, int]) -> Optional[List[int]]:
        """Key codes that type ``char``, None when the US position should be used.

        Raises:
            ValueError: the layout is known and has no key for the character.
        """
        keymap = self._keymap()
        if keymap is None:
            if self.layout[0] in QWERTZ_LAYOUTS and char in ("y", "z"):
                return [us_codes["z" if char == "y" else "y"]]
            return None
        name = keysym_name(char)
        if name is None or name not in keymap:
            raise ValueError(f"key {char!r} cannot be typed on the {self.layout[0]!r} keyboard layout")
        code, level = keymap[name]
        return {0: [code], 1: [KEY_SHIFT, code], 2: [KEY_ALTGR, code]}[level]
