#!/usr/bin/env python3
"""On-screen feedback HUD for pointer control (Wayland, wlr-layer-shell).

Run as a separate script with the *system* Python (it needs PyGObject, GTK 3
and gtk-layer-shell, which the backend's virtualenv does not have). The backend
(``cammy.screen_feedback``) starts it and writes one JSON object per line to
its stdin: ``{"state": "engaged", "progress": 0.0}``. It exits when stdin closes.

States: idle (hidden), holding (palm held: progress ring), engaged, pressed
(button down), lost (engaged but no hand), released (flashes, then hides).

The window is an overlay layer surface that takes no input and no keyboard
focus: clicks and keys go through to whatever is below.

Usage: hud.py [--position top-right|top-left|bottom-right|bottom-left|top|bottom]
"""

import argparse
import json
import math
import sys

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
from gi.repository import GLib, Gdk, Gtk, GtkLayerShell  # noqa: E402

import cairo  # noqa: E402

from linebuffer import LineBuffer  # noqa: E402  (next to this script)

WIDTH, HEIGHT = 230, 56
RELEASED_FLASH_MS = 1200

# state -> (label, emoji, rgb of the accent)
STYLE = {
    "holding": ("Hold to take over…", "", (0.98, 0.75, 0.15)),
    "engaged": ("Pointer on", "", (0.20, 0.75, 0.40)),
    "pressed": ("Button down", "", (0.93, 0.28, 0.28)),
    "lost": ("Point a finger", "", (0.98, 0.55, 0.10)),
    "released": ("Pointer off", "", (0.55, 0.58, 0.65)),
}

ANCHORS = {
    "top-right": (GtkLayerShell.Edge.TOP, GtkLayerShell.Edge.RIGHT),
    "top-left": (GtkLayerShell.Edge.TOP, GtkLayerShell.Edge.LEFT),
    "bottom-right": (GtkLayerShell.Edge.BOTTOM, GtkLayerShell.Edge.RIGHT),
    "bottom-left": (GtkLayerShell.Edge.BOTTOM, GtkLayerShell.Edge.LEFT),
    "top": (GtkLayerShell.Edge.TOP, None),
    "bottom": (GtkLayerShell.Edge.BOTTOM, None),
}


def rounded_rect(cr, x, y, w, h, r):
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cr.close_path()


class Hud(Gtk.Window):
    def __init__(self, position: str) -> None:
        super().__init__(type=Gtk.WindowType.TOPLEVEL)
        self.state = "idle"
        self.progress = 0.0
        self._hide_timer = None

        self.set_app_paintable(True)
        self.set_decorated(False)
        self.set_size_request(WIDTH, HEIGHT)
        visual = self.get_screen().get_rgba_visual()
        if visual is not None:
            self.set_visual(visual)

        GtkLayerShell.init_for_window(self)
        GtkLayerShell.set_namespace(self, "cammy-hud")
        GtkLayerShell.set_layer(self, GtkLayerShell.Layer.OVERLAY)
        GtkLayerShell.set_keyboard_mode(self, GtkLayerShell.KeyboardMode.NONE)
        GtkLayerShell.set_exclusive_zone(self, -1)  # do not push other windows around
        vertical, horizontal = ANCHORS.get(position, ANCHORS["top-right"])
        GtkLayerShell.set_anchor(self, vertical, True)
        GtkLayerShell.set_margin(self, vertical, 18)
        if horizontal is not None:
            GtkLayerShell.set_anchor(self, horizontal, True)
            GtkLayerShell.set_margin(self, horizontal, 18)

        self.connect("draw", self.on_draw)
        self.connect("realize", self.on_realize)

    def on_realize(self, *_):
        # An empty input region: every click and scroll goes to the window below
        self.get_window().input_shape_combine_region(cairo.Region(), 0, 0)

    def on_draw(self, _widget, cr):
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        if self.state not in STYLE:
            return False
        label, emoji, accent = STYLE[self.state]
        rounded_rect(cr, 2, 2, WIDTH - 4, HEIGHT - 4, 16)
        cr.set_source_rgba(0.08, 0.09, 0.12, 0.88)
        cr.fill_preserve()
        cr.set_source_rgba(*accent, 0.95)
        cr.set_line_width(2.5)
        cr.stroke()

        # Accent dot / progress ring
        cx, cy, radius = 30, HEIGHT / 2, 13
        if self.state == "holding":
            cr.set_source_rgba(*accent, 0.25)
            cr.set_line_width(4)
            cr.arc(cx, cy, radius, 0, 2 * math.pi)
            cr.stroke()
            cr.set_source_rgba(*accent, 1.0)
            cr.arc(cx, cy, radius, -math.pi / 2, -math.pi / 2 + 2 * math.pi * self.progress)
            cr.stroke()
        else:
            cr.set_source_rgba(*accent, 1.0)
            cr.arc(cx, cy, radius if self.state != "pressed" else radius + 2, 0, 2 * math.pi)
            cr.fill()

        cr.select_font_face("sans-serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        cr.set_font_size(16)
        cr.set_source_rgba(1, 1, 1, 0.95)
        cr.move_to(56, HEIGHT / 2 + 5.5)
        cr.show_text(label)
        return False

    def apply(self, message: dict) -> None:
        state = message.get("state", "idle")
        self.progress = float(message.get("progress", 0.0))
        if self._hide_timer is not None:
            GLib.source_remove(self._hide_timer)
            self._hide_timer = None
        self.state = state
        if state in STYLE:
            self.show_all()
            self.queue_draw()
            if state == "released":
                self._hide_timer = GLib.timeout_add(RELEASED_FLASH_MS, self._hide_after_flash)
        else:
            self.hide()

    def _hide_after_flash(self):
        self._hide_timer = None
        self.state = "idle"
        self.hide()
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", default="top-right", choices=sorted(ANCHORS))
    args = ap.parse_args()
    if not Gdk.Display.get_default():
        print("hud: no display", file=sys.stderr)
        return 1
    if not GtkLayerShell.is_supported():
        print("hud: the compositor does not support wlr-layer-shell", file=sys.stderr)
        return 1

    hud = Hud(args.position)

    lines = LineBuffer(sys.stdin.fileno())

    def on_stdin(fd, condition):
        # Apply every message that has arrived (a watch fires once per readiness, not per line)
        for line in lines.read_lines():
            try:
                hud.apply(json.loads(line))
            except ValueError:
                pass
        if lines.eof:  # the backend is gone
            Gtk.main_quit()
            return False
        return True

    GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN | GLib.IO_HUP, on_stdin)
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
