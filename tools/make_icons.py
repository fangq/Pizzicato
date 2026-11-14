#!/usr/bin/env python3
"""Pizzicato's toolbar icons. Where LED's painted artwork has a matching
action (data/icons/painted, from LED's data/icons) the PNG is scaled in;
the photo-specific icons are drawn here in the same style (LED's
tools/visual_icons.py): thick rounded strokes in a cyan-to-violet gradient
over a pale translucent fill, accents in green/red/orange/yellow.

    python3 tools/make_icons.py            # data/icons/*.png + src/pzicons.inc
    python3 tools/make_icons.py --sheet sheet.png

Every icon is drawn as vectors at each embedded size (so small sizes stay
crisp instead of being resampled from the 128 px master), and the PNGs are
embedded in src/pzicons.inc so the program needs no data files at runtime.
"""

import io
import math
import os
import sys

import cairo

S = 128.0
W = 11.0  # the main stroke at 128 px
SIZES = (16, 20, 24, 32, 40, 48)

# ---------- palette and primitives (as in LED) ----------

BLUE = [(0.0, (0.02, 0.74, 1.0)), (0.55, (0.30, 0.40, 1.0)), (1.0, (0.70, 0.22, 0.96))]
GREEN = [(0.0, (0.10, 0.86, 0.45)), (1.0, (0.0, 0.62, 0.86))]
RED = [(0.0, (1.0, 0.36, 0.42)), (1.0, (0.88, 0.12, 0.42))]
ORANGE = [(0.0, (1.0, 0.72, 0.10)), (1.0, (1.0, 0.40, 0.25))]
GOLD = [(0.0, (1.0, 0.90, 0.25)), (1.0, (1.0, 0.62, 0.08))]
GREY = [(0.0, (0.85, 0.85, 0.85)), (1.0, (0.25, 0.25, 0.28))]
BROWN = [(0.0, (0.93, 0.74, 0.48)), (1.0, (0.55, 0.33, 0.16))]
YELLOW = (1.0, 0.86, 0.12)


def grad(stops=BLUE, x0=8, y0=8, x1=120, y1=120, alpha=1.0):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, (r, gg, b) in stops:
        g.add_color_stop_rgba(o, r, gg, b, alpha)
    return g


def rrect(c, x, y, w, h, r):
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()


def pale(c, stops=BLUE):
    c.set_source_rgba(1, 1, 1, 0.82)
    c.fill_preserve()
    c.set_source(grad(stops, alpha=0.22))
    c.fill_preserve()


def stroke(c, stops=BLUE, width=W):
    c.set_source(grad(stops))
    c.set_line_width(width)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke()


def bar(c, x0, y0, x1, y1, stops=BLUE, width=W):
    c.move_to(x0, y0)
    c.line_to(x1, y1)
    stroke(c, stops, width)


def body(c, x, y, w, h, r=16, stops=BLUE):
    rrect(c, x, y, w, h, r)
    pale(c, stops)
    stroke(c, stops)


def dot(c, x, y, r, stops=BLUE):
    c.arc(x, y, r, 0, 2 * math.pi)
    c.set_source(grad(stops, x - r, y - r, x + r, y + r))
    c.fill()


def text(c, s, x, y, size, stops=BLUE):
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    c.set_font_size(size)
    e = c.text_extents(s)
    c.move_to(x - e.x_bearing - e.width / 2, y - e.y_bearing - e.height / 2)
    c.text_path(s)
    c.set_source(grad(stops))
    c.fill()


def head(c, x, y, ang, stops=BLUE, width=W, size=18):
    """an open arrow head at (x, y) pointing along ang"""
    for s in (-1, 1):
        c.move_to(x, y)
        c.line_to(x - size * math.cos(ang + s * 0.62), y - size * math.sin(ang + s * 0.62))
        stroke(c, stops, width)


def badge(c, kind, x=96, y=96, r=24):
    stops = {"plus": GREEN, "check": GREEN, "minus": RED, "cross": RED}[kind]
    c.arc(x, y, r, 0, 2 * math.pi)
    c.set_source_rgb(1, 1, 1)
    c.fill_preserve()
    c.set_source(grad(stops, x - r, y - r, x + r, y + r))
    c.fill()
    c.set_source_rgb(1, 1, 1)
    c.set_line_width(8)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    k = r * 0.5
    if kind in ("plus", "minus"):
        c.move_to(x - k, y)
        c.line_to(x + k, y)
        if kind == "plus":
            c.move_to(x, y - k)
            c.line_to(x, y + k)
    elif kind == "cross":
        c.move_to(x - k, y - k)
        c.line_to(x + k, y + k)
        c.move_to(x + k, y - k)
        c.line_to(x - k, y + k)
    else:
        c.move_to(x - k, y)
        c.line_to(x - k * 0.2, y + k * 0.7)
        c.line_to(x + k, y - k * 0.6)
    c.stroke()


def photo(c, x=14, y=24, w=100, h=80, stops=BLUE, sun=ORANGE, hills=None):
    """a framed landscape: the app's basic 'picture' glyph"""
    rrect(c, x, y, w, h, 14)
    pale(c, stops)
    c.save()
    rrect(c, x, y, w, h, 14)
    c.clip()
    c.move_to(x - 4, y + h * 0.86)
    c.line_to(x + w * 0.34, y + h * 0.40)
    c.line_to(x + w * 0.56, y + h * 0.66)
    c.line_to(x + w * 0.72, y + h * 0.50)
    c.line_to(x + w + 4, y + h * 0.88)
    c.line_to(x + w + 4, y + h + 4)
    c.line_to(x - 4, y + h + 4)
    c.close_path()
    c.set_source(grad(hills or stops, alpha=0.75))
    c.fill()
    c.restore()
    if sun:
        dot(c, x + w * 0.74, y + h * 0.27, h * 0.12, sun)
    rrect(c, x, y, w, h, 14)
    stroke(c, stops)


def star_path(c, cx, cy, r, inner=0.45):
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * inner
        (c.move_to if i == 0 else c.line_to)(cx + rr * math.cos(a), cy + rr * math.sin(a))
    c.close_path()


def curved_arrow(c, cx, cy, r, a0, a1, stops=BLUE, width=W):
    """an arc from a0 to a1 (radians, cairo's clockwise sense) with a head at a1"""
    if a1 > a0:
        c.arc(cx, cy, r, a0, a1)
    else:
        c.arc_negative(cx, cy, r, a0, a1)
    stroke(c, stops, width)
    x, y = cx + r * math.cos(a1), cy + r * math.sin(a1)
    tang = a1 + (math.pi / 2 if a1 > a0 else -math.pi / 2)
    head(c, x, y, tang, stops, width, 20)


# ---------- the icons ----------

ICONS = {}


def icon(name):
    def reg(f):
        ICONS[name] = f
        return f
    return reg






@icon("star")
def _(c):
    star_path(c, 64, 68, 56)
    c.set_source(grad(GOLD))
    c.fill_preserve()
    stroke(c, ORANGE, W * 0.8)


@icon("rotleft")
def _(c):
    photo(c, 34, 50, 70, 56, sun=None)
    curved_arrow(c, 52, 50, 34, -0.15 * math.pi, -0.95 * math.pi, GREEN)


@icon("rotright")
def _(c):
    photo(c, 24, 50, 70, 56, sun=None)
    curved_arrow(c, 76, 50, 34, -0.85 * math.pi, -0.05 * math.pi, GREEN)







@icon("crop")
def _(c):
    c.move_to(36, 10)
    c.line_to(36, 92)
    c.line_to(118, 92)
    stroke(c, BLUE, W * 1.2)
    c.move_to(10, 36)
    c.line_to(92, 36)
    c.line_to(92, 118)
    stroke(c, ORANGE, W * 1.2)


@icon("apply")
def _(c):
    c.move_to(18, 66)
    c.line_to(50, 98)
    c.line_to(112, 30)
    stroke(c, GREEN, W * 1.7)


@icon("cancel")
def _(c):
    bar(c, 26, 26, 102, 102, RED, W * 1.7)
    bar(c, 102, 26, 26, 102, RED, W * 1.7)


@icon("enhance")  # I'm Feeling Lucky: a magic wand
def _(c):
    bar(c, 22, 108, 82, 48, BLUE, W * 1.4)
    star_path(c, 92, 36, 26)
    c.set_source(grad(GOLD, 66, 10, 118, 62))
    c.fill_preserve()
    stroke(c, ORANGE, W * 0.6)
    dot(c, 40, 30, 7, GOLD)
    dot(c, 110, 86, 6, GOLD)
    dot(c, 62, 16, 5, GOLD)


@icon("autolight")  # auto contrast: a half-filled disc
def _(c):
    c.arc(64, 64, 50, 0, 2 * math.pi)
    c.set_source_rgba(1, 1, 1, 0.9)
    c.fill()
    c.move_to(64, 14)
    c.arc(64, 64, 50, -math.pi / 2, math.pi / 2)
    c.close_path()
    c.set_source(grad(BLUE))
    c.fill()
    c.arc(64, 64, 50, 0, 2 * math.pi)
    stroke(c)



@icon("picker")  # neutral colour picker: an eyedropper
def _(c):
    c.save()
    c.translate(64, 64)
    c.rotate(math.pi / 4)
    rrect(c, -10, -14, 20, 66, 8)
    pale(c)
    stroke(c)
    rrect(c, -20, -38, 40, 26, 10)
    c.set_source(grad(BLUE, -20, -38, 20, -12))
    c.fill()
    c.restore()
    dot(c, 24, 104, 9, GREY)


@icon("bw")
def _(c):
    photo(c, stops=GREY, sun=[(0, (0.95, 0.95, 0.95)), (1, (0.7, 0.7, 0.7))], hills=GREY)


@icon("sepia")
def _(c):
    photo(c, stops=BROWN, sun=[(0, (1.0, 0.92, 0.75)), (1, (0.85, 0.65, 0.40))], hills=BROWN)


@icon("warm")  # warmify: a sun
def _(c):
    for i in range(8):
        a = i * math.pi / 4
        bar(c, 64 + 38 * math.cos(a), 64 + 38 * math.sin(a), 64 + 54 * math.cos(a), 64 + 54 * math.sin(a), ORANGE, W)
    dot(c, 64, 64, 28, ORANGE)


@icon("tab_basic")  # a wrench
def _(c):
    c.save()
    c.translate(64, 64)
    c.rotate(-math.pi / 4)
    rrect(c, -9, -10, 18, 66, 9)
    pale(c)
    stroke(c)
    c.arc(0, -30, 26, 0, 2 * math.pi)
    pale(c)
    stroke(c)
    rrect(c, -9, -60, 18, 30, 4)
    c.set_operator(cairo.OPERATOR_CLEAR)
    c.fill()
    c.set_operator(cairo.OPERATOR_OVER)
    c.restore()


@icon("tab_tuning")  # sliders
def _(c):
    for y, k in ((28, 84), (64, 44), (100, 72)):
        bar(c, 16, y, 112, y, BLUE, W * 0.8)
        c.arc(k, y, 13, 0, 2 * math.pi)
        c.set_source_rgb(1, 1, 1)
        c.fill_preserve()
        stroke(c, ORANGE, W * 0.8)


@icon("tab_effects")  # sparkles
def _(c):
    star_path(c, 54, 66, 44, 0.32)
    c.set_source(grad(BLUE))
    c.fill()
    star_path(c, 100, 28, 20, 0.32)
    c.set_source(grad(GOLD, 80, 8, 120, 48))
    c.fill()
    star_path(c, 104, 100, 14, 0.32)
    c.set_source(grad(GOLD, 90, 86, 118, 114))
    c.fill()


@icon("tab_ai")  # a chip with its pins, "AI" on it
def _(c):
    for k in range(3):
        p = 44 + k * 20
        bar(c, p, 10, p, 26, BLUE, W * 0.6)
        bar(c, p, 102, p, 118, BLUE, W * 0.6)
        bar(c, 10, p, 26, p, BLUE, W * 0.6)
        bar(c, 102, p, 118, p, BLUE, W * 0.6)
    rrect(c, 26, 26, 76, 76, 14)
    pale(c)
    stroke(c, BLUE, W * 0.8)
    text(c, "AI", 64, 66, 40, GOLD)


# painted artwork: icon name -> data/icons/painted/<file>.png
PAINTED = {
    "addfolder": "newfolder",
    "search": "find",
    "undo": "undo",
    "redo": "redo",
    "export": "saveas",
    "library": "shading",
    "zoom100": "zoomin",
    "autocolor": "theme",
    "thumbsize": "insertpicture",
    "folder": "open",
}
PAINTED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "data", "icons", "painted")


def painted(c, fname):
    img = cairo.ImageSurface.create_from_png(os.path.join(PAINTED_DIR, fname + ".png"))
    c.save()
    c.scale(S / img.get_width(), S / img.get_height())
    c.set_source_surface(img, 0, 0)
    c.get_source().set_filter(cairo.FILTER_BEST)
    c.paint()
    c.restore()


for _n, _f in PAINTED.items():
    ICONS[_n] = (lambda f: lambda c: painted(c, f))(_f)


@icon("pin")  # hold the selection in the tray: a green push pin
def _(c):
    c.save()
    c.translate(64, 64)
    c.rotate(math.pi / 5)
    rrect(c, -22, -54, 44, 18, 8)
    c.set_source(grad(GREEN, -22, -54, 22, -36))
    c.fill()
    c.move_to(-14, -36)
    c.line_to(14, -36)
    c.line_to(20, 4)
    c.line_to(-20, 4)
    c.close_path()
    pale(c, GREEN)
    stroke(c, GREEN)
    rrect(c, -34, 0, 68, 14, 7)
    c.set_source(grad(GREEN, -34, 0, 34, 14))
    c.fill()
    bar(c, 0, 16, 0, 58, GREY, W * 0.8)
    c.restore()


@icon("clearsel")  # clear the selection: Picasa's red ring
def _(c):
    c.arc(64, 64, 42, 0, 2 * math.pi)
    stroke(c, RED, W * 1.5)


@icon("tag")  # a luggage tag
def _(c):
    c.move_to(18, 24)
    c.line_to(64, 24)
    c.line_to(110, 70)
    c.line_to(70, 110)
    c.line_to(24, 64)
    c.close_path()
    pale(c, ORANGE)
    stroke(c, ORANGE)
    c.arc(44, 46, 9, 0, 2 * math.pi)
    stroke(c, ORANGE, W * 0.8)
    bar(c, 60, 64, 82, 86, ORANGE, W * 0.8)


@icon("info")  # properties
def _(c):
    c.arc(64, 64, 52, 0, 2 * math.pi)
    c.set_source(grad(BLUE))
    c.fill()
    dot(c, 64, 36, 9, [(0, (1, 1, 1)), (1, (1, 1, 1))])
    c.set_source_rgb(1, 1, 1)
    c.set_line_width(W * 1.4)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.move_to(64, 58)
    c.line_to(64, 94)
    c.stroke()


@icon("calendar")  # a year in the album list
def _(c):
    rrect(c, 14, 22, 100, 92, 14)
    pale(c)
    stroke(c)
    rrect(c, 14, 22, 100, 28, 14)
    c.set_source(grad(RED, 14, 22, 114, 50))
    c.fill()
    bar(c, 40, 12, 40, 32, BLUE, W * 0.9)
    bar(c, 88, 12, 88, 32, BLUE, W * 0.9)
    for r in range(2):
        for k in range(3):
            dot(c, 36 + k * 28, 70 + r * 24, 7)


@icon("straighten")  # a tilted photo over a level line
def _(c):
    c.save()
    c.translate(64, 58)
    c.rotate(-0.22)
    photo(c, -46, -34, 92, 68, sun=ORANGE)
    c.restore()
    bar(c, 8, 108, 120, 108, ORANGE, W)
    dot(c, 64, 108, 9, GOLD)


@icon("plus")  # add: a round green plus
def _(c):
    badge(c, "plus", 64, 64, 54)


@icon("gear")  # settings
def _(c):
    c.save()
    c.translate(64, 64)
    for i in range(8):
        c.save()
        c.rotate(i * math.pi / 4)
        rrect(c, -11, -58, 22, 26, 6)
        c.set_source(grad(ORANGE, -40, -60, 40, 60))
        c.fill()
        c.restore()
    c.arc(0, 0, 40, 0, 2 * math.pi)
    c.set_source(grad(ORANGE, -40, -40, 40, 40))
    c.fill()
    c.arc(0, 0, 16, 0, 2 * math.pi)
    c.set_source_rgb(1, 1, 1)
    c.fill()
    c.restore()


def hand(c, closed):
    """a white glove with a dark outline: readable over any photo"""
    c.new_path()
    fingers = [(32, 22), (50, 12), (68, 14), (86, 26)] if not closed else [(32, 52), (50, 46), (68, 46), (86, 52)]
    for (x, top) in fingers:
        rrect(c, x, top, 16, 80 - top, 8)
    # palm
    rrect(c, 30, 56, 74, 58, 22)
    # thumb
    c.save()
    c.translate(30, 78)
    c.rotate(-0.9 if not closed else -0.3)
    rrect(c, -8, -34 if not closed else -18, 16, 40 if not closed else 26, 8)
    c.restore()
    c.set_source_rgb(0.08, 0.08, 0.10)
    c.set_line_width(10)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke_preserve()
    c.set_source_rgb(1, 1, 1)
    c.fill()
    # finger separations
    c.set_source_rgb(0.08, 0.08, 0.10)
    c.set_line_width(4)
    for (x, top) in fingers[1:]:
        c.move_to(x, max(top, 56) + 6)
        c.line_to(x, 76)
    c.stroke()


@icon("hand")  # the 1:1 view's cursor: an open hand
def _(c):
    hand(c, False)


@icon("grab")  # while dragging: a closed hand
def _(c):
    hand(c, True)


@icon("undoall")  # the painted undo with a red cross badge
def _(c):
    painted(c, "undo")
    badge(c, "cross", 98, 98, 26)


# ---------- output ----------


def eye(c, stops=BLUE):
    c.move_to(10, 64)
    c.curve_to(36, 26, 92, 26, 118, 64)
    c.curve_to(92, 102, 36, 102, 10, 64)
    c.close_path()
    pale(c, stops)
    stroke(c, stops)
    c.arc(64, 64, 18, 0, 2 * math.pi)
    c.set_source(grad(stops, 46, 46, 82, 82))
    c.fill()
    dot(c, 70, 58, 5, [(0, (1, 1, 1)), (1, (1, 1, 1))])


@icon("hide")  # hide a photo: a crossed-out eye
def _(c):
    eye(c)
    bar(c, 22, 110, 106, 18, RED, W * 1.1)


@icon("unhide")  # show hidden photos / unhide: an open eye
def _(c):
    eye(c, GREEN)


@icon("trash")  # delete from disk: a waste bin
def _(c):
    rrect(c, 22, 22, 84, 14, 6)
    c.set_source(grad(RED, 22, 22, 106, 36))
    c.fill()
    bar(c, 50, 14, 78, 14, RED, W * 0.8)
    c.move_to(30, 42)
    c.line_to(98, 42)
    c.line_to(90, 116)
    c.line_to(38, 116)
    c.close_path()
    pale(c, RED)
    stroke(c, RED)
    for x in (52, 64, 76):
        bar(c, x, 56, x, 102, RED, W * 0.6)



def sparkle(c, cx, cy, r, stops=GOLD):
    """a four-pointed AI sparkle"""
    c.move_to(cx, cy - r)
    for k in range(4):
        a0 = -math.pi / 2 + k * math.pi / 2
        a1 = a0 + math.pi / 4
        a2 = a0 + math.pi / 2
        c.line_to(cx + 0.22 * r * math.cos(a1), cy + 0.22 * r * math.sin(a1))
        c.line_to(cx + r * math.cos(a2), cy + r * math.sin(a2))
    c.close_path()
    c.set_source(grad(stops, cx - r, cy - r, cx + r, cy + r))
    c.fill_preserve()
    stroke(c, ORANGE, W * 0.35)


def person(c, cx, cy, r, stops=BLUE):
    c.arc(cx, cy - r * 0.9, r * 0.55, 0, 2 * math.pi)
    c.set_source(grad(stops, cx - r, cy - 2 * r, cx + r, cy))
    c.fill()
    c.arc(cx, cy + r * 1.25, r * 1.05, math.pi, 2 * math.pi)
    c.close_path()
    c.set_source(grad(stops, cx - r, cy, cx + r, cy + 2 * r))
    c.fill()


@icon("denoise")  # AI denoise: grain on the left, smooth on the right
def _(c):
    photo(c, 8, 30, 96, 76, sun=None)
    c.save()
    rrect(c, 8, 30, 48, 76, 14)
    c.clip()
    import random
    rnd = random.Random(7)
    for _k in range(70):
        x, y = 10 + rnd.random() * 44, 32 + rnd.random() * 72
        c.arc(x, y, 1.8 + rnd.random() * 1.6, 0, 2 * math.pi)
        c.set_source_rgba(0.15, 0.15, 0.25, 0.55)
        c.fill()
    c.restore()
    sparkle(c, 100, 28, 24)


@icon("deblur")  # AI deblur: a shaken ball with motion trails turned crisp
def _(c):
    photo(c, 8, 30, 96, 76, sun=None)
    c.save()
    rrect(c, 8, 30, 96, 76, 14)
    c.clip()
    for k, a in enumerate((0.18, 0.32, 0.5)):
        c.arc(42 + k * 9, 62, 13, 0, 2 * math.pi)
        c.set_source_rgba(0.15, 0.15, 0.25, a)
        c.fill()
    for y in (52, 62, 72):
        c.move_to(16, y)
        c.line_to(36, y)
    c.set_line_width(W * 0.45)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_source_rgba(0.15, 0.15, 0.25, 0.45)
    c.stroke()
    c.restore()
    dot(c, 70, 62, 13, ORANGE)
    sparkle(c, 100, 28, 24)


@icon("lensblur")  # AI lens blur: a sharp subject before soft bokeh discs
def _(c):
    photo(c, 8, 30, 96, 76, sun=None)
    c.save()
    rrect(c, 8, 30, 96, 76, 14)
    c.clip()
    for x, y, r, a in ((26, 46, 9, 0.35), (50, 40, 7, 0.28), (86, 50, 10, 0.3), (34, 70, 6, 0.22)):
        c.arc(x, y, r, 0, 2 * math.pi)
        c.set_source_rgba(1.0, 0.85, 0.45, a)
        c.fill()
    c.restore()
    dot(c, 64, 76, 15, ORANGE)
    sparkle(c, 100, 28, 24)


@icon("upscale")  # AI upscale: a small and a large frame with an arrow
def _(c):
    rrect(c, 10, 66, 42, 42, 8)
    pale(c)
    stroke(c, BLUE, W * 0.8)
    rrect(c, 34, 22, 84, 84, 12)
    stroke(c, BLUE, W * 0.8)
    bar(c, 56, 84, 92, 48, GREEN, W)
    head_arrow = [(92, 48), (70, 48), (92, 70)]
    c.move_to(*head_arrow[1])
    c.line_to(*head_arrow[0])
    c.line_to(*head_arrow[2])
    stroke(c, GREEN, W)
    sparkle(c, 22, 26, 18)


@icon("remove")  # remove an object: an eraser over a photo
def _(c):
    photo(c, 6, 18, 92, 72, sun=ORANGE)
    c.save()
    c.translate(84, 86)
    c.rotate(-math.pi / 4)
    rrect(c, -34, -16, 68, 32, 8)
    c.set_source(grad(RED, -34, -16, 34, 16))
    c.fill()
    rrect(c, 6, -16, 28, 32, 6)
    c.set_source_rgb(1, 1, 1)
    c.fill()
    rrect(c, -34, -16, 68, 32, 8)
    stroke(c, RED, W * 0.5)
    c.restore()
    sparkle(c, 26, 102, 16)


@icon("subject")  # select subject: a person inside a dashed frame
def _(c):
    person(c, 64, 60, 26, GREEN)
    c.set_dash([10, 8])
    rrect(c, 14, 12, 100, 104, 14)
    stroke(c, BLUE, W * 0.6)
    c.set_dash([])
    sparkle(c, 104, 22, 18)


@icon("people")  # people / faces
def _(c):
    person(c, 44, 58, 22, BLUE)
    person(c, 86, 64, 24, GREEN)


@icon("facerestore")  # restore faces: a face with a sparkle
def _(c):
    c.arc(60, 64, 40, 0, 2 * math.pi)
    pale(c)
    stroke(c, BLUE, W)
    for ex in (46, 74):
        c.arc(ex, 56, 5, 0, 2 * math.pi)
        c.set_source_rgb(0.2, 0.3, 0.6)
        c.fill()
    c.arc(60, 70, 18, 0.15 * math.pi, 0.85 * math.pi)
    stroke(c, BLUE, W * 0.7)
    sparkle(c, 100, 26, 20)


@icon("hdrmerge")  # merge brackets to HDR: three stacked frames, dark to bright
def _(c):
    for k, (x, y) in enumerate(((10, 14), (26, 30), (42, 46))):
        rrect(c, x, y, 70, 56, 8)
        g = 0.25 + 0.3 * k
        c.set_source_rgb(g, g, min(1, g + 0.15))
        c.fill_preserve()
        stroke(c, BLUE, W * 0.6)
    sparkle(c, 98, 24, 18)


@icon("fx_hdr")  # HDR look: a photo, dark half and bright half, with a sparkle
def _(c):
    photo(c, sun=GOLD)
    c.save()
    rrect(c, 14, 24, 100, 80, 14)
    c.clip()
    c.rectangle(14, 24, 50, 80)
    c.set_source_rgba(0.05, 0.05, 0.15, 0.45)
    c.fill()
    c.restore()
    sparkle(c, 100, 22, 18)


@icon("fx_sharpen")  # sharpen: a crisp triangle edge
def _(c):
    c.move_to(18, 106)
    c.line_to(64, 20)
    c.line_to(110, 106)
    c.close_path()
    pale(c)
    stroke(c, BLUE, W)
    bar(c, 40, 80, 88, 80, BLUE, W * 0.5)
    bar(c, 52, 58, 76, 58, BLUE, W * 0.5)


@icon("fx_saturation")  # saturation: three overlapping colour discs
def _(c):
    for (x, y, col) in ((48, 50, (1.0, 0.25, 0.35)), (80, 50, (0.15, 0.75, 1.0)), (64, 78, (0.25, 0.9, 0.35))):
        c.arc(x, y, 28, 0, 2 * math.pi)
        c.set_source_rgba(col[0], col[1], col[2], 0.7)
        c.fill()


@icon("fx_boost")  # boost: a rising arrow over a bar chart
def _(c):
    for i, h in enumerate((26, 44, 66)):
        rrect(c, 16 + i * 32, 110 - h, 22, h, 5)
        pale(c, GREEN)
        stroke(c, GREEN, W * 0.5)
    bar(c, 18, 70, 104, 22, ORANGE, W)
    c.move_to(84, 20)
    c.line_to(108, 18)
    c.line_to(104, 42)
    stroke(c, ORANGE, W)


@icon("fx_softfocus")  # soft focus: a sharp centre fading into rings
def _(c):
    for r, a in ((54, 0.15), (42, 0.25), (30, 0.4)):
        c.arc(64, 64, r, 0, 2 * math.pi)
        c.set_source_rgba(0.55, 0.6, 1.0, a)
        c.fill()
    dot(c, 64, 64, 16, BLUE)


@icon("fx_vignette")  # vignette: a photo with darkened corners
def _(c):
    photo(c)
    c.save()
    rrect(c, 14, 24, 100, 80, 14)
    c.clip()
    g = cairo.RadialGradient(64, 64, 22, 64, 64, 70)
    g.add_color_stop_rgba(0, 0, 0, 0, 0)
    g.add_color_stop_rgba(1, 0, 0, 0, 0.75)
    c.set_source(g)
    c.paint()
    c.restore()


@icon("tune_wb")  # white balance: a thermometer, cool to warm
def _(c):
    rrect(c, 50, 14, 28, 78, 14)
    c.set_source(grad([(0, (1.0, 0.55, 0.15)), (1, (0.2, 0.6, 1.0))], 64, 14, 64, 92))
    c.fill_preserve()
    stroke(c, BLUE, W * 0.6)
    dot(c, 64, 100, 18, [(0, (0.3, 0.7, 1.0)), (1, (0.1, 0.4, 0.95))])
    for y in (34, 50, 66):
        bar(c, 86, y, 104, y, BLUE, W * 0.45)


@icon("tune_light")  # light: a sun over a horizon, half in shade
def _(c):
    for i in range(7):
        a = math.pi + i * math.pi / 6
        bar(c, 64 + 34 * math.cos(a), 78 + 34 * math.sin(a), 64 + 50 * math.cos(a), 78 + 50 * math.sin(a), GOLD, W * 0.7)
    c.arc(64, 78, 26, math.pi, 2 * math.pi)
    c.close_path()
    c.set_source(grad(GOLD, 38, 52, 90, 78))
    c.fill()
    bar(c, 12, 82, 116, 82, BLUE, W * 0.8)
    bar(c, 28, 100, 100, 100, BLUE, W * 0.5)


@icon("tune_color")  # colour temperature: a blue-to-orange bar and a picker drop
def _(c):
    rrect(c, 14, 54, 100, 26, 13)
    c.set_source(grad([(0, (0.2, 0.55, 1.0)), (0.5, (0.95, 0.95, 0.95)), (1, (1.0, 0.55, 0.15))], 14, 0, 114, 0))
    c.fill_preserve()
    stroke(c, BLUE, W * 0.5)
    c.move_to(64, 18)
    c.line_to(76, 40)
    c.line_to(52, 40)
    c.close_path()
    c.set_source(grad(RED))
    c.fill()
    bar(c, 64, 86, 64, 110, BLUE, W * 0.6)


@icon("tune_recover")  # highlight recovery: a bright cloud getting its detail back
def _(c):
    for (x, y, r) in ((44, 66, 22), (68, 54, 28), (92, 68, 20)):
        c.arc(x, y, r, 0, 2 * math.pi)
        c.new_sub_path()
    c.rectangle(44, 66, 48, 22)
    c.set_source_rgb(0.96, 0.96, 0.98)
    c.fill()
    for y in (62, 72):
        bar(c, 46, y, 90, y, BLUE, W * 0.35)
    curved_arrow(c, 64, 64, 54, math.pi * 0.75, math.pi * 1.35, ORANGE, W * 0.7)


@icon("tune_bc")  # brightness and contrast: a half-dark disc with rays
def _(c):
    for i in range(8):
        a = i * math.pi / 4
        bar(c, 64 + 42 * math.cos(a), 64 + 42 * math.sin(a), 64 + 56 * math.cos(a), 64 + 56 * math.sin(a), GOLD, W * 0.6)
    c.arc(64, 64, 32, 0, 2 * math.pi)
    c.set_source_rgb(0.97, 0.97, 0.97)
    c.fill()
    c.arc(64, 64, 32, math.pi / 2, 3 * math.pi / 2)
    c.close_path()
    c.set_source_rgb(0.15, 0.15, 0.2)
    c.fill()
    c.arc(64, 64, 32, 0, 2 * math.pi)
    stroke(c, BLUE, W * 0.5)


@icon("tune_vibrance")  # vibrance: a colour drop
def _(c):
    c.move_to(64, 14)
    c.curve_to(64, 14, 100, 58, 100, 78)
    c.curve_to(100, 100, 84, 114, 64, 114)
    c.curve_to(44, 114, 28, 100, 28, 78)
    c.curve_to(28, 58, 64, 14, 64, 14)
    c.close_path()
    c.set_source(grad([(0, (1.0, 0.3, 0.45)), (0.5, (0.7, 0.3, 1.0)), (1, (0.1, 0.7, 1.0))], 28, 14, 100, 114))
    c.fill()
    dot(c, 50, 84, 7, [(0, (1, 1, 1)), (1, (0.9, 0.9, 1))])


@icon("tune_clarity")  # clarity: a crisp diamond with facets
def _(c):
    pts = [(64, 14), (112, 54), (64, 114), (16, 54)]
    c.move_to(*pts[0])
    for p_ in pts[1:]:
        c.line_to(*p_)
    c.close_path()
    pale(c)
    stroke(c, BLUE, W * 0.8)
    bar(c, 16, 54, 112, 54, BLUE, W * 0.45)
    bar(c, 40, 54, 64, 114, BLUE, W * 0.4)
    bar(c, 88, 54, 64, 114, BLUE, W * 0.4)
    sparkle(c, 98, 22, 14)


@icon("tune_dehaze")  # dehaze: mountains clearing out of mist
def _(c):
    c.move_to(8, 104)
    c.line_to(46, 40)
    c.line_to(66, 70)
    c.line_to(84, 46)
    c.line_to(120, 104)
    c.close_path()
    c.set_source(grad(GREEN, 8, 40, 120, 104))
    c.fill()
    for y, a in ((74, 0.75), (88, 0.6)):
        bar(c, 12, y, 116, y, [(0, (0.9, 0.9, 1.0)), (1, (0.7, 0.75, 0.9))], W * 0.6)
    sparkle(c, 100, 22, 14)


@icon("tune_curve")  # tone curve: an S in a box
def _(c):
    rrect(c, 14, 14, 100, 100, 12)
    pale(c)
    stroke(c, BLUE, W * 0.5)
    c.move_to(22, 106)
    c.curve_to(60, 106, 68, 22, 106, 22)
    stroke(c, ORANGE, W * 0.8)
    dot(c, 64, 64, 8, GOLD)


@icon("smartsearch")  # describe-it search: a magnifier with a sparkle
def _(c):
    c.arc(54, 56, 34, 0, 2 * math.pi)
    pale(c)
    stroke(c, BLUE, W)
    bar(c, 80, 82, 112, 114, BLUE, W * 1.4)
    sparkle(c, 54, 56, 20)


def render(name, size):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    c = cairo.Context(surf)
    c.scale(size / S, size / S)
    ICONS[name](c)
    buf = io.BytesIO()
    surf.write_to_png(buf)
    return buf.getvalue()


def write_inc(path, blobs):
    out = ["{ generated by tools/make_icons.py -- do not edit }", ""]
    names = sorted(ICONS)
    allb = bytearray()
    recs = []
    for n in names:
        for s in SIZES:
            b = blobs[(n, s)]
            recs.append((n, s, len(allb), len(b)))
            allb += b
    out.append("const")
    out.append("  PZ_ICON_COUNT = %d;" % len(recs))
    out.append("  PZ_ICON_INDEX: array[0..PZ_ICON_COUNT - 1] of TPzIconRec = (")
    out.append(",\n".join("    (Name: '%s'; Size: %d; Offset: %d; Len: %d)" % r for r in recs))
    out.append("  );")
    out.append("  PZ_ICON_BYTES: array[0..%d] of Byte = (" % (len(allb) - 1))
    lines = []
    for i in range(0, len(allb), 24):
        lines.append("    " + ", ".join("$%02x" % v for v in allb[i:i + 24]))
    out.append(",\n".join(lines))
    out.append("  );")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    if len(sys.argv) > 2 and sys.argv[1] == "--sheet":
        names = sorted(ICONS)
        cols = 8
        rows = (len(names) + cols - 1) // cols
        cell = 150
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, cols * cell, rows * cell)
        c = cairo.Context(surf)
        c.set_source_rgb(0.19, 0.19, 0.19)
        c.paint()
        for i, n in enumerate(names):
            img = cairo.ImageSurface.create_from_png(io.BytesIO(render(n, 128)))
            x, y = (i % cols) * cell + 11, (i // cols) * cell + 6
            c.set_source_surface(img, x, y)
            c.paint()
            # small sizes too, as the toolbar shows them
            for k, s in enumerate((20, 24)):
                im2 = cairo.ImageSurface.create_from_png(io.BytesIO(render(n, s)))
                c.set_source_surface(im2, x + 128 - (k + 1) * 26, y + 116)
                c.paint()
            c.set_source_rgb(0.85, 0.85, 0.85)
            c.select_font_face("DejaVu Sans")
            c.set_font_size(11)
            c.move_to(x, y + 140)
            c.show_text(n)
        surf.write_to_png(sys.argv[2])
        return
    outdir = os.path.join(root, "data", "icons")
    os.makedirs(outdir, exist_ok=True)
    blobs = {}
    for n in sorted(ICONS):
        with open(os.path.join(outdir, n + ".png"), "wb") as f:
            f.write(render(n, 128))
        for s in SIZES:
            blobs[(n, s)] = render(n, s)
    write_inc(os.path.join(root, "src", "pzicons.inc"), blobs)
    print("%d icons x %d sizes -> data/icons, src/pzicons.inc" % (len(ICONS), len(SIZES)))


if __name__ == "__main__":
    main()
