"""Pictures of the template pages: what to write on every row, typeset as PNG.

TEMPLATE.md shows the template pages with LaTeX that only a Markdown preview with KaTeX can
display; the program's window (tkinter) cannot show that.  This script typesets every page of
``template/manifest.txt`` with PIL into one picture: a header with the instructions TEMPLATE.md
gives for the page, the page code (row 0) and every row, numbered at the left, with the marks
and notes TEMPLATE.md shows (``↓N``, ``← 2 cells apart``, row notes, notes for a range of rows).
Items of a row are separated by the gaps the writer leaves (``template.cell_gap``); formulas are
set in two dimensions (fractions, roots, scripts, limits, tall brackets, systems, accents,
tables).

usage:  python -m tools.guide_pages [--only W1,A7] [--fonts DIR] [--out DIR]

Writes ``handwriter/guide/<page id>.png`` and ``handwriter/guide/index.json`` (per page: id,
title, part, file, size, number of rows and the vertical pixel range of every row, so that the
window can scroll to a row or mark it).  With ``--only`` just those pages are drawn and their
entries in index.json are replaced.  The pictures are committed; the fonts (Cambria, Cambria Math
and Segoe UI from ``C:/Windows/Fonts``) are needed only to run this script.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import mathparse as mp  # noqa: E402
from handwriter.inline import MathSeg, TextSeg, UnderlineSeg  # noqa: E402
from handwriter.symbols import BY_LABEL  # noqa: E402
from handwriter.template import TPage, TRow, cell_gap, load_manifest  # noqa: E402
from tools.build_template import MANIFEST, page_minutes  # noqa: E402

OUT_DIR = ROOT / "handwriter" / "guide"
FONT_DIR = Path("C:/Windows/Fonts")

# ---------------------------------------------------------------------------------------
# page geometry and colours (pixels)
# ---------------------------------------------------------------------------------------

PAGE_W = 1500
MARGIN = 56
NUM_COL = 116  # the column of row numbers (and ↓N marks)
CONTENT_X = MARGIN + NUM_COL
CONTENT_R = PAGE_W - MARGIN
TEXT_PX = 34  # Ukrainian text
MATH_PX = 36  # formulas (main size)
UI_PX = 23  # instructions, notes, marks
CELL_PX = 44  # one empty cell between items
HANG = 56  # hanging indent of a row that continues on a second line
ROW_PAD = 18
LINE_GAP = 22
SS = 4  # supersampling of drawn shapes

INK = (17, 17, 17)
MUTED = (84, 104, 140)  # marks with a meaning: ↓N, ← 2 cells apart, the page-code remark
NOTE = (105, 105, 105)
INTRO = (64, 64, 64)
NUM_FG = (86, 92, 106)
NUM_BG = (233, 236, 241)
RULE = (224, 227, 232)
BG = (255, 255, 255)

# ---------------------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------------------

FONT_FILES: dict[str, tuple[str, int]] = {
    "math": ("cambria.ttc", 1),  # Cambria Math
    "serif": ("cambria.ttc", 0),  # Cambria
    "serif_b": ("cambriab.ttf", 0),
    "ui": ("segoeui.ttf", 0),
    "ui_b": ("segoeuib.ttf", 0),
    "ui_i": ("segoeuii.ttf", 0),
    "sym": ("seguisym.ttf", 0),  # fallbacks
    "times": ("times.ttf", 0),
}
REQUIRED = ("math", "serif", "serif_b", "ui", "ui_b", "ui_i")
CHAINS: dict[str, tuple[str, ...]] = {
    "math": ("math", "serif", "sym", "times"),
    "text": ("serif", "math", "times", "ui", "sym"),
    "text_b": ("serif_b", "serif", "math", "sym"),
    "ui": ("ui", "sym", "math"),
    "ui_b": ("ui_b", "ui", "sym", "math"),
    "ui_i": ("ui_i", "ui", "sym", "math"),
}


class FontError(RuntimeError):
    pass


class Fonts:
    """The font files, per-character choice of a font that has the glyph, ink metrics."""

    def __init__(self, folder: Path):
        self.files: dict[str, tuple[Path, int]] = {}
        missing = []
        for key, (name, index) in FONT_FILES.items():
            p = folder / name
            if p.is_file():
                self.files[key] = (p, index)
            elif key in REQUIRED and name not in missing:
                missing.append(name)
        if missing:
            raise FontError(f"font file(s) {', '.join(missing)} not found in {folder.as_posix()}. "
                            f"The guide pages are typeset with Cambria, Cambria Math and Segoe UI "
                            f"(standard Windows fonts); give their folder with --fonts DIR.")
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._notdef: dict[str, tuple] = {}
        self._has: dict[tuple[str, str], bool] = {}
        self.missing_chars: set[str] = set()

    def get(self, key: str, size: float) -> ImageFont.FreeTypeFont:
        px = max(6, int(round(size)))
        f = self._fonts.get((key, px))
        if f is None:
            path, index = self.files[key]
            f = ImageFont.truetype(str(path), px, index=index)
            self._fonts[(key, px)] = f
        return f

    def has(self, key: str, ch: str) -> bool:
        if key not in self.files:
            return False
        r = self._has.get((key, ch))
        if r is None:
            f = self.get(key, 40)
            if key not in self._notdef:
                m = f.getmask("\U0010FFFD")
                self._notdef[key] = (m.size, bytes(m))
            m = f.getmask(ch)
            r = m.getbbox() is not None and (m.size, bytes(m)) != self._notdef[key]
            self._has[(key, ch)] = r
        return r

    def pick(self, role: str, ch: str) -> str:
        if ch.isspace():
            return CHAINS[role][0]
        for key in CHAINS[role]:
            if self.has(key, ch):
                return key
        self.missing_chars.add(ch)
        return CHAINS[role][0]

    def runs(self, role: str, text: str) -> list[tuple[str, str]]:
        """Split a text into runs of characters that one font can draw."""
        out: list[tuple[str, str]] = []
        for ch in text:
            key = self.pick(role, ch)
            if out and out[-1][0] == key:
                out[-1] = (key, out[-1][1] + ch)
            else:
                out.append((key, ch))
        return out

    @lru_cache(maxsize=None)
    def _bitmap(self, key: str, size: int, text: str) -> tuple[np.ndarray, int, int, float]:
        f = self.get(key, size)
        adv = f.getlength(text)
        pad = 2 * size
        w, h = int(adv + 2 * pad + size), int(4 * size)
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((pad, h // 2), text, font=f, fill=255, anchor="ls")
        return np.asarray(im) > 24, pad, h // 2, adv

    @lru_cache(maxsize=None)
    def ink(self, key: str, size: int, text: str) -> tuple[float, float, float, float, float]:
        """(x0, top, x1, bottom, advance) of the ink relative to the origin on the baseline
        (top is negative above the baseline)."""
        a, ox, oy, adv = self._bitmap(key, size, text)
        ys, xs = np.nonzero(a)
        if len(xs) == 0:
            return 0.0, 0.0, adv, 0.0, adv
        return (float(xs.min() - ox), float(ys.min() - oy), float(xs.max() + 1 - ox),
                float(ys.max() + 1 - oy), adv)

    def right_edge(self, key: str, size: int, text: str, y0: float, y1: float) -> float | None:
        """The rightmost ink between y0 and y1 (relative to the baseline, y down), or None."""
        a, ox, oy, _ = self._bitmap(key, size, text)
        r0, r1 = max(0, int(math.floor(y0 + oy))), min(a.shape[0], int(math.ceil(y1 + oy)))
        if r1 <= r0:
            return None
        cols = np.nonzero(a[r0:r1].any(axis=0))[0]
        return float(cols.max() + 1 - ox) if len(cols) else None


# ---------------------------------------------------------------------------------------
# boxes: what is drawn, relative to an origin on the baseline (y grows downwards)
# ---------------------------------------------------------------------------------------

Color = tuple[int, int, int]


@dataclass
class Glyph:
    text: str
    key: str
    size: int
    color: Color = INK


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float
    color: Color = INK


@dataclass
class Shape:
    polys: list[list[tuple[float, float]]]
    color: Color = INK


@dataclass
class RoundRect:
    x0: float
    y0: float
    x1: float
    y1: float
    r: float
    color: Color = NUM_BG


@dataclass
class Box:
    w: float = 0.0
    a: float = 0.0  # height above the baseline
    d: float = 0.0  # depth below the baseline
    parts: list = field(default_factory=list)  # (x, y, Box | Glyph | Rect | Shape | RoundRect)
    cl: str = "ord"  # spacing class at the left and right edge
    cr: str = "ord"
    italic: float = 0.0  # italic correction (included in w)
    char: bool = False  # a single glyph (scripts are placed differently on it)
    ink: tuple[float, float] = (0.0, 0.0)  # horizontal ink extent of a single glyph
    skew: float = 0.0  # where an accent goes over an italic letter
    src: tuple[str, int, str] | None = None  # (font, size, text) of a single italic glyph

    def put(self, x: float, y: float, item) -> None:
        self.parts.append((x, y, item))


def hbox(items: list[tuple[float, Box]]) -> Box:
    """Boxes placed side by side at the given x positions on one baseline."""
    out = Box()
    for x, b in items:
        out.put(x, 0.0, b)
        out.w = max(out.w, x + b.w)
        out.a = max(out.a, b.a)
        out.d = max(out.d, b.d)
    return out


def text_box(fonts: Fonts, text: str, role: str, size: float, color: Color = INK, strut: bool = True) -> Box:
    """A line of text in one style; with ``strut`` its height is that of a normal line."""
    b = Box()
    x = 0.0
    px = int(round(size))
    for key, run in fonts.runs(role, text):
        x0, top, x1, bottom, adv = fonts.ink(key, px, run)
        b.put(x, 0.0, Glyph(run, key, px, color))
        b.a = max(b.a, -top)
        b.d = max(b.d, bottom)
        x += adv
    b.w = x
    if strut:
        b.a = max(b.a, 0.74 * size)
        b.d = max(b.d, 0.24 * size)
    return b


def wrap_text(fonts: Fonts, text: str, role: str, size: float, width: float, color: Color) -> list[Box]:
    """Lines of running text, broken at spaces to fit ``width``."""
    words = text.split()
    lines: list[Box] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w) if cur else w
        if cur and text_box(fonts, trial, role, size).w > width:
            lines.append(text_box(fonts, cur, role, size, color))
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(text_box(fonts, cur, role, size, color))
    return lines


# ---------------------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------------------

def seg_poly(p: tuple[float, float], q: tuple[float, float], w: float) -> list[tuple[float, float]]:
    """A straight stroke of width w from p to q (a quadrilateral)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    n = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / n * w / 2, dx / n * w / 2
    return [(p[0] + nx, p[1] + ny), (q[0] + nx, q[1] + ny), (q[0] - nx, q[1] - ny), (p[0] - nx, p[1] - ny)]


def disc(c: tuple[float, float], r: float, n: int = 12) -> list[tuple[float, float]]:
    return [(c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def polyline(points: list[tuple[float, float]], widths: list[float]) -> list[list[tuple[float, float]]]:
    """Straight strokes through the points (width per segment), with round joins."""
    polys = []
    for i in range(len(points) - 1):
        polys.append(seg_poly(points[i], points[i + 1], widths[i]))
        if i > 0:
            polys.append(disc(points[i], min(widths[i - 1], widths[i]) / 2))
    return polys


def ribbon(points: list[tuple[float, float]], widths: list[float]) -> list[tuple[float, float]]:
    """A smooth stroke of varying width along a sampled curve, as one polygon."""
    left, right = [], []
    n = len(points)
    for i, (p, w) in enumerate(zip(points, widths)):
        a = points[max(0, i - 1)]
        b = points[min(n - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln * w / 2, dx / ln * w / 2
        left.append((p[0] + nx, p[1] + ny))
        right.append((p[0] - nx, p[1] - ny))
    return left + right[::-1]


def quad_bezier(p0, c, p2, n: int = 24) -> list[tuple[float, float]]:
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p2[1]) for t in (k / n for k in range(n + 1))]


class Painter:
    def __init__(self, img: Image.Image, fonts: Fonts):
        self.img = img
        self.draw = ImageDraw.Draw(img)
        self.fonts = fonts

    def box(self, b: Box, x: float, y: float) -> None:
        for dx, dy, it in b.parts:
            X, Y = x + dx, y + dy
            if isinstance(it, Box):
                self.box(it, X, Y)
            elif isinstance(it, Glyph):
                self.draw.text((X, Y), it.text, font=self.fonts.get(it.key, it.size), fill=it.color, anchor="ls")
            elif isinstance(it, Rect):
                x0 = round(X + it.x0)
                x1 = max(x0 + 1, round(X + it.x1))
                y0 = round(Y + it.y0)
                y1 = max(y0 + 1, round(Y + it.y1))
                self.draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=it.color)
            elif isinstance(it, Shape):
                self.shape([[(X + px, Y + py) for px, py in poly] for poly in it.polys], it.color)
            elif isinstance(it, RoundRect):
                self.round_rect(X + it.x0, Y + it.y0, X + it.x1, Y + it.y1, it.r, it.color)

    def _mask(self, bbox: tuple[float, float, float, float]):
        x0, y0 = math.floor(bbox[0]) - 1, math.floor(bbox[1]) - 1
        x1, y1 = math.ceil(bbox[2]) + 1, math.ceil(bbox[3]) + 1
        m = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS), 0)
        return m, x0, y0, x1, y1

    def shape(self, polys: list[list[tuple[float, float]]], color: Color) -> None:
        xs = [p[0] for poly in polys for p in poly]
        ys = [p[1] for poly in polys for p in poly]
        m, x0, y0, x1, y1 = self._mask((min(xs), min(ys), max(xs), max(ys)))
        d = ImageDraw.Draw(m)
        for poly in polys:
            d.polygon([((px - x0) * SS, (py - y0) * SS) for px, py in poly], fill=255)
        m = m.reduce(SS)
        self.img.paste(color, (x0, y0, x1, y1), m)

    def round_rect(self, X0: float, Y0: float, X1: float, Y1: float, r: float, color: Color) -> None:
        m, x0, y0, x1, y1 = self._mask((X0, Y0, X1, Y1))
        ImageDraw.Draw(m).rounded_rectangle(((X0 - x0) * SS, (Y0 - y0) * SS, (X1 - x0) * SS, (Y1 - y0) * SS),
                                            radius=r * SS, fill=255)
        m = m.reduce(SS)
        self.img.paste(color, (x0, y0, x1, y1), m)


# ---------------------------------------------------------------------------------------
# formulas: a small TeX-like layout of handwriter.mathparse trees
# ---------------------------------------------------------------------------------------

D, T, S, SS2 = 0, 1, 2, 3  # display, text, script, scriptscript style
SCALE = (1.0, 1.0, 0.70, 0.60)  # (TeX: 0.5 for scriptscript; larger here so it can be read and copied)


def script_style(st: int) -> int:
    return S if st <= T else SS2


def frac_style(st: int) -> int:
    return T if st == D else (S if st == T else SS2)


# spacing between neighbouring atoms (TeX's table): 1 thin, 2 medium, 3 thick; (n) only in
# display and text style, * cannot happen
_ORDER = ("ord", "op", "bin", "rel", "open", "close", "punct", "inner")
_SPACING = """
ord   0   1   (2) (3) 0   0   0   (1)
op    1   1   *   (3) 0   0   0   (1)
bin   (2) (2) *   *   (2) *   *   (2)
rel   (3) (3) *   0   (3) 0   0   (3)
open  0   0   *   0   0   0   0   0
close 0   1   (2) (3) 0   0   0   (1)
punct (2) (2) *   (2) (2) (2) (2) (2)
inner (1) 1   (2) (3) (1) 0   (1) (1)
"""  # (TeX has a thin space after punctuation; a medium one keeps "1, 2" apart from "0,25")
_MU = {0: 0.0, 1: 3.0, 2: 4.5, 3: 5.5}  # in 1/18 em; a little wider than TeX, for copying by hand
_SPACE_TABLE: dict[tuple[str, str], tuple[int, bool]] = {}
for _line in _SPACING.strip().splitlines():
    _l, *_cells = _line.split()
    for _r, _c in zip(_ORDER, _cells):
        if _c != "*":
            _SPACE_TABLE[(_l, _r)] = (int(_c.strip("()")), _c.startswith("("))
_SPACE_MU = {"thin": 3.0, "med": 4.0, "quad": 18.0, "qquad": 36.0, "neg": -3.0}

ITALIC_H = "ℎ"  # the italic h has its own code point


class MathSetter:
    """Two-dimensional typesetting of a parsed formula (``handwriter.mathparse`` trees)."""

    def __init__(self, fonts: Fonts):
        self.fonts = fonts
        self.unshown: set[str] = set()
        x0, top, x1, bottom, _ = fonts.ink("math", 200, "−")
        self.axis_em = -(top + bottom) / 2 / 200
        self.xh_em = -fonts.ink("math", 200, "\U0001d465")[1] / 200

    # -- metrics ---------------------------------------------------------------------------
    def px(self, st: int) -> float:
        return MATH_PX * SCALE[st]

    def axis(self, st: int) -> float:
        return self.axis_em * self.px(st)

    def xh(self, st: int) -> float:
        return self.xh_em * self.px(st)

    def rule(self, st: int) -> float:
        return max(1.6, 0.055 * self.px(st))

    # -- entry points ----------------------------------------------------------------------
    def formula(self, tree: mp.Row, src: str = "") -> Box:
        """A whole formula in display style (as TEMPLATE.md shows it: \\displaystyle)."""
        return self.hlist(tree.items, D, False)[0]

    def pieces(self, tree: mp.Row, src: str = "") -> list[tuple[Box, float]]:
        """The formula cut where a line may break (after a relation or operator of the top level,
        and at a \\quad), each piece with the space before it."""
        box, atoms = self.hlist(tree.items, D, False)
        cuts = [i for i, (x, b, sp) in enumerate(atoms[:-1]) if b.cr in ("rel", "bin") or sp >= self.px(D)]
        out: list[tuple[Box, float]] = []
        start, prev_end = 0, 0.0
        for end in cuts + [len(atoms) - 1]:
            seg = atoms[start:end + 1]
            if not seg:
                continue
            xs = seg[0][0]
            xe = seg[-1][0] + seg[-1][1].w
            fb = hbox([(x - xs, b) for x, b, _ in seg])
            fb.w = xe - xs
            out.append((fb, xs - prev_end))
            prev_end = xe
            start = end + 1
        return out or [(box, 0.0)]

    # -- glyphs ----------------------------------------------------------------------------
    def char_of(self, label: str, st: int) -> tuple[str, bool]:
        """The printable character of a symbol label and whether it is set in italic."""
        if label == "degree":
            return ("∘" if st >= S else "°"), False
        if len(label) == 1 and "a" <= label <= "z":
            return (ITALIC_H if label == "h" else chr(0x1D44E + ord(label) - 97)), True
        if len(label) == 1 and "A" <= label <= "Z":
            return chr(0x1D434 + ord(label) - 65), True
        if len(label) == 1 and label.isdigit():
            return label, False
        sym = BY_LABEL.get(label)
        if sym is not None and sym.cat == "greek_lower" and sym.unicode and "α" <= sym.unicode[0] <= "ω":
            return chr(0x1D6FC + ord(sym.unicode[0]) - 0x3B1), True
        if sym is not None and sym.unicode:
            return sym.unicode[0], False
        if len(label) == 1 and label.isalpha():
            return label, False
        self.unshown.add(label)
        return "?", False

    def glyph(self, ch: str, size: float, italic: bool = False, color: Color = INK) -> Box:
        b = text_box(self.fonts, ch, "math", size, color, strut=False)
        key = self.fonts.pick("math", ch[0])
        x0, top, x1, bottom, adv = self.fonts.ink(key, int(round(size)), ch)
        b.ink = (x0, x1)
        b.char = True
        b.src = (key, int(round(size)), ch)
        if italic:
            b.italic = max(0.0, x1 - adv)
            b.w += b.italic
            b.skew = 0.12 * b.a
        return b

    def script_x(self, base: Box, y0: float, y1: float, sub: bool, s: float) -> float:
        """Where a script that occupies rows y0..y1 starts after an italic letter: against the
        letter's ink in those rows (the subscript of f tucks under its hook), never further from
        the advance than that."""
        adv = base.w - base.italic
        if base.src is None or not base.skew:  # upright: scripts start at the advance
            return adv if sub else base.w
        edge = self.fonts.right_edge(*base.src, y0 - 0.08 * s, y1 + 0.08 * s)
        if edge is None:
            return adv if sub else base.w
        if sub:
            return min(adv, max(edge + 0.1 * s, adv - 0.12 * s))
        return max(base.w, edge + 0.04 * s)

    # -- dispatch --------------------------------------------------------------------------
    def node(self, n: mp.Node, st: int, cr: bool) -> Box:
        if isinstance(n, mp.Sym):
            return self.sym(n, st)
        if isinstance(n, mp.Fn):
            b = text_box(self.fonts, n.name, "math", self.px(st), strut=False)
            sym = BY_LABEL.get("fn:" + n.name)
            b.cl = b.cr = "ord" if sym is None or sym.cls != "op" else "op"
            return b
        if isinstance(n, mp.Text):
            return text_box(self.fonts, n.text, "text", self.px(st), strut=False)
        if isinstance(n, mp.Row):
            b = self.hlist(n.items, st, cr)[0]
            b.cl = b.cr = "ord"
            return b
        if isinstance(n, mp.Script):
            return self.script(n, st, cr)
        if isinstance(n, mp.Frac):
            return self.frac(n, st, cr)
        if isinstance(n, mp.Binom):
            return self.binom(n, st, cr)
        if isinstance(n, mp.Sqrt):
            return self.sqrt(n, st, cr)
        if isinstance(n, mp.BigOp):
            return self.bigop(n, st, cr)
        if isinstance(n, mp.Delim):
            return self.delim(n, st, cr)
        if isinstance(n, mp.Accent):
            return self.accent(n, st, cr)
        if isinstance(n, mp.Cases):
            return self.cases(n, st, cr)
        if isinstance(n, mp.Space):
            return Box(w=_SPACE_MU[n.kind] * self.px(st) / 18)
        raise TypeError(type(n))

    def row(self, r: mp.Row, st: int, cr: bool) -> Box:
        """A sub-formula (script, numerator, body ...); a single item keeps its own box."""
        if len(r.items) == 1 and not isinstance(r.items[0], mp.Space):
            return self.node(r.items[0], st, cr)
        return self.hlist(r.items, st, cr)[0]

    def hlist(self, items: list[mp.Node], st: int, cr: bool) -> tuple[Box, list[tuple[float, Box, float]]]:
        """Atoms side by side with TeX's spacing; also returns (x, box, explicit space after)."""
        mu = self.px(st) / 18
        seq: list[Box | float] = []
        for it in items:
            if isinstance(it, mp.Space):
                seq.append(_SPACE_MU[it.kind] * mu)
            else:
                seq.append(self.node(it, st, cr))
        boxes = [b for b in seq if isinstance(b, Box)]
        prev: Box | None = None
        for b in boxes:  # a sign with nothing to its left is unary (TeX rules 5 and 6)
            if b.cl == "bin" and (prev is None or prev.cr in ("bin", "op", "rel", "open", "punct")):
                b.cl = b.cr = "ord"
            if b.cl in ("rel", "close", "punct") and prev is not None and prev.cr == "bin":
                prev.cl = prev.cr = "ord"
            prev = b
        if prev is not None and prev.cr == "bin":
            prev.cl = prev.cr = "ord"
        out = Box()
        atoms: list[tuple[float, Box, float]] = []
        x = 0.0
        prev = None
        for v in seq:
            if not isinstance(v, Box):
                x += v
                if atoms:
                    atoms[-1] = (atoms[-1][0], atoms[-1][1], atoms[-1][2] + v)
                continue
            if prev is not None:
                amount, text_only = _SPACE_TABLE.get((prev.cr, v.cl), (0, False))
                if not (text_only and st >= S):
                    x += _MU[amount] * mu
            out.put(x, 0.0, v)
            atoms.append((x, v, 0.0))
            out.a = max(out.a, v.a)
            out.d = max(out.d, v.d)
            x += v.w
            prev = v
        out.w = x
        if boxes:
            out.cl, out.cr = boxes[0].cl, boxes[-1].cr
        return out, atoms

    # -- symbols -----------------------------------------------------------------------------
    def sym(self, n: mp.Sym, st: int) -> Box:
        s = self.px(st)
        sym = BY_LABEL.get(n.label)
        cls = sym.cls if sym is not None else "ord"
        if n.decimal or cls == "op":
            cls = "ord"
        if n.tall:
            b = self.fence(n.label, st, 0.95 * s, 0.4 * s, force=True)
        else:
            ch, italic = self.char_of(n.label, st)
            b = self.glyph(ch, s, italic)
        b.cl = b.cr = cls
        return b

    # -- scripts -----------------------------------------------------------------------------
    def script(self, n: mp.Script, st: int, cr: bool) -> Box:
        s = self.px(st)
        xh = self.xh(st)
        th = self.rule(st)
        base = self.node(n.base, st, cr) if n.base is not None else Box(char=True)
        sst = script_style(st)
        ss = self.px(sst)
        sup = self.row(n.sup, sst, cr) if n.sup is not None else None
        sub = self.row(n.sub, sst, True) if n.sub is not None else None
        out = Box(a=base.a, d=base.d, cl=base.cl, cr=base.cr)
        out.put(0.0, 0.0, base)
        x_sub = base.w - base.italic
        x_sup = base.w
        if n.primes:
            pb = self.glyph("′" * n.primes, s)
            lift = 0.0 if base.char else max(0.0, base.a - 0.72 * s)
            out.put(x_sup + 0.03 * s, -lift, pb)
            out.a = max(out.a, pb.a + lift)
            x_sup += pb.w + 0.05 * s
        w = x_sup
        if sup is None and sub is None:
            out.w = w
            return out
        u, v = (0.0, 0.0) if base.char else (base.a - 0.386 * ss, base.d + 0.05 * ss)
        if sup is None:
            v = max(v, 0.15 * s, sub.a - 0.8 * xh)
        else:
            p = 0.289 * s if cr else (0.413 * s if st == D else 0.363 * s)
            u = max(u, p, sup.d + 0.25 * xh)
            if sub is not None:
                v = max(v, 0.247 * s)
                if (u - sup.d) - (sub.a - v) < 4 * th:
                    v = 4 * th - u + sup.d + sub.a
                    psi = 0.8 * xh - (u - sup.d)
                    if psi > 0:
                        u += psi
                        v -= psi
        if sup is not None:
            if not n.primes:
                x_sup = self.script_x(base, -u - sup.a, -u + sup.d, False, s)
            out.put(x_sup, -u, sup)
            w = max(w, x_sup + sup.w)
            out.a = max(out.a, u + sup.a)
        if sub is not None:
            x_sub = self.script_x(base, v - sub.a, v + sub.d, True, s)
            out.put(x_sub, v, sub)
            w = max(w, x_sub + sub.w)
            out.d = max(out.d, v + sub.d)
        out.w = w + 0.09 * s  # script space: keeps the next letter off the index
        return out

    # -- fractions -----------------------------------------------------------------------------
    def frac(self, n: mp.Frac, st: int, cr: bool) -> Box:
        s, th, ax = self.px(st), self.rule(st), self.axis(st)
        fst = frac_style(st)
        num = self.row(n.num, fst, cr)
        den = self.row(n.den, fst, True)
        if st == D:
            u, v, phi = 0.677 * s, 0.686 * s, 3 * th
        else:
            u, v, phi = 0.394 * s, 0.345 * s, th
        if (u - num.d) - (ax + th / 2) < phi:
            u = phi + ax + th / 2 + num.d
        if (ax - th / 2) - (den.a - v) < phi:
            v = phi - ax + th / 2 + den.a
        pad, margin = 0.08 * s, 0.12 * s
        bar = max(num.w, den.w) + 2 * pad
        out = Box(w=bar + 2 * margin, a=u + num.a, d=v + den.d)
        out.put(margin + (bar - num.w) / 2, -u, num)
        out.put(margin + (bar - den.w) / 2, v, den)
        out.put(0.0, 0.0, Box(parts=[(0.0, 0.0, Rect(margin, -ax - th / 2, margin + bar, -ax + th / 2))]))
        return out

    def binom(self, n: mp.Binom, st: int, cr: bool) -> Box:
        s, th = self.px(st), self.rule(st)
        fst = frac_style(st)
        top = self.row(n.top, fst, cr)
        bottom = self.row(n.bottom, fst, True)
        u, v, phi = (0.677 * s, 0.686 * s, 7 * th) if st == D else (0.443 * s, 0.345 * s, 3 * th)
        gap = (u - top.d) - (bottom.a - v)
        if gap < phi:
            u += (phi - gap) / 2
            v += (phi - gap) / 2
        wid = max(top.w, bottom.w)
        inner = Box(w=wid, a=u + top.a, d=v + bottom.d)
        inner.put((wid - top.w) / 2, -u, top)
        inner.put((wid - bottom.w) / 2, v, bottom)
        left = self.fence("lparen", st, inner.a, inner.d, force=True)
        right = self.fence("rparen", st, inner.a, inner.d, force=True)
        out = hbox([(0.0, left), (left.w + 0.04 * s, inner), (left.w + wid + 0.08 * s, right)])
        out.w = left.w + wid + 0.08 * s + right.w
        return out

    # -- roots ---------------------------------------------------------------------------------
    def sqrt(self, n: mp.Sqrt, st: int, cr: bool) -> Box:
        s, th = self.px(st), self.rule(st)
        body = self.row(n.body, st, True)
        phi = self.xh(st) if st == D else th
        clear = th + phi / 4 + 0.04 * s
        top = -(max(body.a, 0.7 * s) + clear + th / 2)  # centre line of the roof (y down)
        bot = max(body.d + 0.06 * s, 0.16 * s)
        H = bot - top
        hs = min(H, 1.05 * s)
        p0 = (0.02 * s, bot - 0.44 * hs)
        p1 = (0.13 * s, bot - 0.53 * hs)
        p2 = (0.34 * s + 0.02 * H, bot)
        p3 = (p2[0] + min(0.55 * s, 0.18 * s + 0.16 * H), top)
        x_body = p3[0] + 0.08 * s
        end = x_body + body.w + 0.08 * s
        shift = 0.0
        index = None
        if n.index is not None:
            index = self.row(n.index, SS2, cr)
            room = p1[0] + 0.1 * s
            shift = max(0.0, index.w - room)
        pts = [p0, p1, p2, p3, (end, top)]
        pts = [(x + shift, y) for x, y in pts]
        widths = [0.05 * s, 0.10 * s, 0.05 * s, th]
        out = Box(w=end + shift + 0.04 * s, a=-top + th, d=bot + 0.02 * s)
        out.put(0.0, 0.0, Box(parts=[(0.0, 0.0, Shape(polyline(pts, widths)))]))
        out.put(x_body + shift, 0.0, body)
        if index is not None:
            y = bot - 0.6 * H
            out.put(shift + p1[0] + 0.1 * s - index.w, y - 0.05 * s, index)
            out.a = max(out.a, -(y - 0.05 * s) + index.a)
        return out

    # -- large operators ------------------------------------------------------------------------
    def bigop(self, n: mp.BigOp, st: int, cr: bool) -> Box:
        s, ax = self.px(st), self.axis(st)
        sst = script_style(st)
        ss = self.px(sst)
        sup = self.row(n.sup, sst, cr) if n.sup is not None else None
        sub = self.row(n.sub, sst, True) if n.sub is not None else None
        integral = n.label in ("int", "iint", "iiint", "oint")
        if n.label.startswith("fn:"):
            op = text_box(self.fonts, n.label[3:], "math", s, strut=False)
            shift = 0.0
            limits = st == D
        else:
            sym = BY_LABEL.get(n.label)
            if sym is None or not sym.unicode:
                self.unshown.add(n.label)
                ch = "?"
            else:
                ch = sym.unicode[0]
            scale = (2.0 if integral else 1.45) if st == D else (1.15 if integral else 1.2)
            op = self.glyph(ch, s * scale)
            shift = (op.a - op.d) / 2 - ax  # moves the middle of the sign onto the axis
            limits = st == D and not integral
        a_op, d_op = op.a - shift, op.d + shift
        out = Box(cl="op", cr="op")
        if limits:
            W = max(op.w, sup.w if sup else 0.0, sub.w if sub else 0.0)
            out.put((W - op.w) / 2, shift, op)
            out.a, out.d, out.w = a_op, d_op, W
            gap = 0.14 * s
            if sup is not None:
                out.put((W - sup.w) / 2, -(a_op + gap + sup.d), sup)
                out.a = a_op + gap + sup.d + sup.a
            if sub is not None:
                out.put((W - sub.w) / 2, d_op + gap + sub.a, sub)
                out.d = d_op + gap + sub.a + sub.d
            return out
        out.put(0.0, shift, op)
        out.a, out.d, out.w = a_op, d_op, op.w
        if sup is None and sub is None:
            return out
        u = a_op - 0.386 * ss
        v = d_op + 0.05 * ss
        if n.label.startswith("fn:"):
            u, v = 0.363 * s, max(0.15 * s, (sub.a if sub else 0.0) - 0.8 * self.xh(st))
        x_sup = x_sub = op.w + 0.03 * s
        if integral and op.src is not None:
            # the limits go against the slanted sign: the upper one after its top hook, the
            # lower one after its foot, each measured in the rows the limit occupies
            if sup is not None:
                e = self.fonts.right_edge(*op.src, -u - sup.a - shift, -u + sup.d - shift)
                x_sup = (e if e is not None else op.ink[1]) + 0.06 * s
            if sub is not None:
                e = self.fonts.right_edge(*op.src, v - sub.a - shift - 0.05 * s, v + sub.d - shift)
                x_sub = (e if e is not None else op.ink[1]) + 0.06 * s
        w = op.w
        if sup is not None:
            out.put(x_sup, -u, sup)
            out.a = max(out.a, u + sup.a)
            w = max(w, x_sup + sup.w)
        if sub is not None:
            out.put(x_sub, v, sub)
            out.d = max(out.d, v + sub.d)
            w = max(w, x_sub + sub.w)
        out.w = w + 0.04 * s
        return out

    # -- brackets --------------------------------------------------------------------------------
    def delim(self, n: mp.Delim, st: int, cr: bool) -> Box:
        s = self.px(st)
        body = self.row(n.body, st, cr) if n.body.items else Box()
        # \left ... \right fits its content; a plain bracket grows only around what the hand
        # writes tall (fractions, systems, large operators: the renderer's own rule)
        grow = n.explicit or mp._is_tall(n.body)
        left = self.fence(n.left, st, body.a, body.d, grow=grow)
        right = self.fence(n.right, st, body.a, body.d, grow=grow)
        kl = 0.0 if left.char or n.left is None else 0.05 * s  # drawn fences keep off the content
        kr = 0.0 if right.char else 0.06 * s
        out = hbox([(0.0, left), (left.w + kl, body), (left.w + kl + body.w + kr, right)])
        out.w = left.w + kl + body.w + kr + right.w
        out.cl, out.cr = ("inner", "inner") if n.explicit else ("open", "close")
        return out

    def fence(self, label: str | None, st: int, a: float, d: float, force: bool = False,
              grow: bool = True) -> Box:
        """A bracket of the label around content reaching a above and d below the baseline:
        the font's glyph when it covers the content (or must not grow), else drawn to the
        height needed."""
        s, ax = self.px(st), self.axis(st)
        if label is None:
            return Box(w=0.06 * s)
        ch, _ = self.char_of(label, st)
        g = self.glyph(ch, s)
        tol = 0.12 * s
        if not force and (not grow or (a <= g.a + tol and d <= g.d + tol)):
            return g
        half = max(a - ax, d + ax) + 0.07 * s
        return self.tall_fence(label, s, -ax - half, -ax + half)

    def tall_fence(self, label: str, s: float, top: float, bot: float) -> Box:
        """A bracket drawn from y=top to y=bot (y down, origin on the baseline)."""
        H = bot - top
        mid = (top + bot) / 2
        out = Box(a=-top, d=bot)
        shapes: list[list[tuple[float, float]]] = []
        rects: list[Rect] = []
        if label in ("lparen", "rparen"):
            tm, te = 0.085 * s, 0.03 * s
            wp = 0.2 * s + 0.07 * H
            side = 0.07 * s
            bulge = wp - tm
            xr = side + wp - te / 2
            n = 48
            pts = quad_bezier((xr, top), (xr - 2 * bulge, mid), (xr, bot), n)
            widths = [te + (tm - te) * math.sin(math.pi * k / n) for k in range(n + 1)]
            out.w = wp + 2 * side
            if label == "rparen":
                pts = [(out.w - x, y) for x, y in pts]
            shapes.append(ribbon(pts, widths))
        elif label in ("lbrack", "rbrack"):
            tv, th, arm, side = 0.075 * s, 0.05 * s, 0.25 * s, 0.09 * s
            out.w = 2 * side + arm
            x = side if label == "lbrack" else out.w - side - tv
            ax_ = side if label == "lbrack" else out.w - side - arm
            rects += [Rect(x, top, x + tv, bot), Rect(ax_, top, ax_ + arm, top + th), Rect(ax_, bot - th, ax_ + arm, bot)]
        elif label in ("lbrace", "rbrace"):
            wb = min(0.5 * s, 0.3 * s + 0.03 * H)
            side = 0.06 * s
            xr, xm, xl = side + wb, side + 0.55 * wb, side
            r = min(0.2 * s, H / 8)
            tm, te = 0.08 * s, 0.025 * s
            halves = [quad_bezier((xr, top), (xm, top), (xm, top + r), 12)
                      + [(xm, top + r + (mid - 2 * r - top) * k / 12) for k in range(1, 13)]
                      + quad_bezier((xm, mid - r), (xm, mid), (xl, mid), 12)[1:]]
            halves.append([(x, 2 * mid - y) for x, y in halves[0]])
            out.w = wb + 2 * side
            for pts in halves:
                n = len(pts) - 1
                widths = [te + (tm - te) * math.sin(math.pi * k / n) ** 0.7 for k in range(n + 1)]
                if label == "rbrace":
                    pts = [(out.w - x, y) for x, y in pts]
                shapes.append(ribbon(pts, widths))
        elif label in ("vert", "dvert"):
            tb, side = 0.06 * s, 0.1 * s
            xs = [side] if label == "vert" else [side, side + tb + 0.1 * s]
            out.w = xs[-1] + tb + side
            rects += [Rect(x, top, x + tb, bot) for x in xs]
        elif label == "slash":
            out.w = 0.25 * s + 0.25 * H
            shapes += polyline([(out.w - 0.1 * s, top), (0.1 * s, bot)], [0.06 * s])
        else:
            self.unshown.add(label)
            return self.glyph("?", s)
        parts = [(0.0, 0.0, r) for r in rects]
        if shapes:
            parts.append((0.0, 0.0, Shape(shapes)))
        out.put(0.0, 0.0, Box(parts=parts))
        return out

    # -- accents ---------------------------------------------------------------------------------
    def accent(self, n: mp.Accent, st: int, cr: bool) -> Box:
        s, th = self.px(st), self.rule(st)
        body = self.row(n.body, st, True)
        if body.char:
            x0, x1 = body.ink
            c = (x0 + x1) / 2 + body.skew
            wid = x1 - x0
        else:
            x0, x1 = 0.03 * s, body.w - 0.03 * s
            wid = x1 - x0
            c = (x0 + x1) / 2 + 0.03 * s
        out = Box(w=body.w, a=body.a, d=body.d)
        out.put(0.0, 0.0, body)
        polys: list[list[tuple[float, float]]] = []
        rects: list[Rect] = []
        top = -body.a
        if n.kind == "overline":
            ln = max(0.85 * wid, 0.38 * s) if body.char else wid
            y = top - 0.13 * s
            rects.append(Rect(c - ln / 2, y - th, c + ln / 2, y))
            out.a = -(y - th)
        elif n.kind == "hat":
            ln = max(0.42 * s, min(0.9 * wid, 0.6 * s)) if body.char else 0.94 * wid
            hh = 0.17 * s if body.char else 0.2 * s
            y = top - 0.1 * s
            polys += polyline([(c - ln / 2, y), (c, y - hh), (c + ln / 2, y)], [0.055 * s, 0.055 * s])
            out.a = -(y - hh) + 0.03 * s
        elif n.kind == "tilde":
            ln = max(0.45 * s, min(0.9 * wid, 0.6 * s)) if body.char else 0.94 * wid
            amp = 0.06 * s
            y = top - 0.16 * s
            k = 32
            pts = [(c - ln / 2 + ln * i / k, y - amp * math.sin(2 * math.pi * i / k)) for i in range(k + 1)]
            widths = [0.04 * s + 0.025 * s * math.sin(math.pi * i / k) for i in range(k + 1)]
            polys.append(ribbon(pts, widths))
            out.a = -(y - amp) + 0.04 * s
        elif n.kind == "vec":
            ln = max(0.55 * s, wid + 0.08 * s)
            y = top - 0.14 * s
            tip = (c + ln / 2, y)
            polys += polyline([(c - ln / 2, y), tip], [0.045 * s])
            polys += polyline([(tip[0] - 0.16 * s, y - 0.1 * s), tip, (tip[0] - 0.16 * s, y + 0.1 * s)],
                              [0.045 * s, 0.045 * s])
            out.a = -(y - 0.1 * s) + 0.03 * s
        elif n.kind == "underline":
            y = body.d + 0.1 * s
            rects.append(Rect(0.0, y, body.w, y + th))
            out.d = y + th
        else:
            self.unshown.add("accent:" + n.kind)
        parts = [(0.0, 0.0, r) for r in rects]
        if polys:
            parts.append((0.0, 0.0, Shape(polys)))
        out.put(0.0, 0.0, Box(parts=parts))
        return out

    # -- systems -----------------------------------------------------------------------------------
    def cases(self, n: mp.Cases, st: int, cr: bool) -> Box:
        s, ax = self.px(st), self.axis(st)
        cst = T if st <= T else st
        rows = [[self.row(c, cst, cr) for c in r] for r in n.rows]
        w1 = max(r[0].w for r in rows)
        col2 = w1 + 1.0 * s
        ys = [0.0]
        for i in range(1, len(rows)):
            prev_d = max(b.d for b in rows[i - 1])
            cur_a = max(b.a for b in rows[i])
            ys.append(ys[-1] + max(1.4 * s, prev_d + cur_a + 0.3 * s))
        top = -max(b.a for b in rows[0])
        bottom = ys[-1] + max(b.d for b in rows[-1])
        shift = -ax - (top + bottom) / 2
        brace = self.tall_fence("lbrace", s, top + shift - 0.08 * s, bottom + shift + 0.08 * s)
        x0 = brace.w + 0.14 * s
        out = Box(cl="open", cr="ord")
        out.put(0.0, 0.0, brace)
        w = x0
        for y, r in zip(ys, rows):
            for j, b in enumerate(r):
                x = x0 if j == 0 else x0 + col2
                out.put(x, y + shift, b)
                w = max(w, x + b.w)
        out.w = w + 0.1 * s
        out.a = max(brace.a, -(top + shift))
        out.d = max(brace.d, bottom + shift)
        return out


# ---------------------------------------------------------------------------------------
# rows and pages
# ---------------------------------------------------------------------------------------

STEP_NAME = {"words": "Step 1", "core": "Step 2", "ext": "Step 3"}


def page_intro(page: TPage) -> list[str]:
    """The instructions TEMPLATE.md gives above the rows of this page (tools/build_template.py:
    show_word_page and write_template_md), plus the rule about the distance of rows."""
    rows = page.rows[1:]
    if page.part == "words":
        if any(r.kind == "para" for r in rows):
            return ["Copy this text as ordinary running text, the way you would write it in your notebook: "
                    "on every second line, from your usual left edge to the right edge, breaking the lines "
                    "wherever they end for you (split a word at the end of a line only if that is what you "
                    "normally do). Begin the second paragraph the way you begin a new paragraph. Punctuation "
                    "as printed."]
        return ["One numbered row is one line in the notebook, on every second grid line. Between words: "
                "your normal gap, about one cell, not narrower."]
    kinds = {r.kind for r in rows}
    natural = all(r.natural or r.table is not None for r in rows)
    if natural and kinds <= {"math", "table"}:
        first = "Each row is one formula. Write it as you would in a solution — normal spacing, normal size."
    elif natural:
        first = "Each row is one line of a solution. Joined handwriting, normal spacing, normal speed."
    elif kinds == {"text"}:
        first = ("Joined handwriting, normal speed. Rows shown with wide gaps are separate items "
                 "(two empty cells between them); the others are ordinary lines.")
    else:
        first = "One empty cell between items (two where marked)."
    return [first, "Start every row 3 lines below the previous one; a row marked ↓4, ↓5 … starts that many "
                   "lines lower (it is a tall one)."]


def row_step_mark(page: TPage, row: TRow) -> str:
    """'↓N' where TEMPLATE.md marks the row (rows of the symbol and formula pages)."""
    if page.part == "words" or row.index == 0 or row.step == 3:
        return ""
    return f"↓{row.step}"


def row_wide_mark(row: TRow) -> bool:
    """TEMPLATE.md: '← 2 cells apart' on a math row of several items with a 2-cell gap."""
    return len(row.cells) > 1 and row.table is None and cell_gap(row) >= 2 and row.kind == "math"


def range_note(page: TPage, row: TRow) -> bool:
    """Notes of the word pages say which rows they are for ('rows 1-7: ...'); TEMPLATE.md lists
    them above the rows.  Here each is shown above the first row it is about."""
    return page.part == "words" and bool(row.note)


@dataclass
class Placed:
    x: float
    y: float  # baseline
    box: Box


class PageSetter:
    def __init__(self, fonts: Fonts):
        self.fonts = fonts
        self.math = MathSetter(fonts)

    # -- items ---------------------------------------------------------------------------
    def inline(self, segs: list, size: float = TEXT_PX) -> list[tuple[Box, float]]:
        """Fragments of a text cell (text with $formulas$ and underlines): words and formulas,
        each with the space before it."""
        frags: list[tuple[Box, float]] = []
        space = self.fonts.get("serif", size).getlength(" ")
        pending = 0.0
        for s in segs:
            if isinstance(s, TextSeg):
                t = s.text
                parts = t.split(" ")
                for k, word in enumerate(parts):
                    if k > 0:
                        pending += space
                    if word:
                        frags.append((text_box(self.fonts, word, "text", size), pending))
                        pending = 0.0
            elif isinstance(s, MathSeg):
                b = self.math.formula(s.tree, s.src)
                frags.append((b, pending))
                pending = 0.0
            elif isinstance(s, UnderlineSeg):
                inner = self.inline(s.body, size)
                b = self.join(inner)
                th = max(2.0, 0.06 * size)
                y = b.d + 0.02 * size if b.d > 0.3 * size else 0.2 * size
                b.put(0, 0, Box(parts=[(0, 0, Rect(0, y, b.w, y + th))]))
                b.d = max(b.d, y + th)
                frags.append((b, pending))
                pending = 0.0
        return frags

    @staticmethod
    def join(frags: list[tuple[Box, float]]) -> Box:
        x = 0.0
        items = []
        for k, (b, gap) in enumerate(frags):
            if k:
                x += gap
            items.append((x, b))
            x += b.w
        out = hbox(items)
        out.w = x
        return out

    def cell_frags(self, cell) -> list[tuple[Box, float]]:
        if cell.kind == "math":
            return self.math.pieces(cell.segs[0].tree, cell.src)
        return self.inline(cell.segs)

    def table(self, row: TRow) -> Box:
        cells = [[self.math.formula(c.segs[0].tree, c.src) for c in r] for r in row.table]
        ncol = len(cells[0])
        padx, pady = 0.55 * MATH_PX, 0.3 * MATH_PX
        col_w = [max(r[j].w for r in cells) + 2 * padx for j in range(ncol)]
        heights = [(max(c.a for c in r), max(c.d for c in r)) for r in cells]
        out = Box()
        y = 0.0  # baseline of the current table row
        tops = []
        for i, (r, (a, d)) in enumerate(zip(cells, heights)):
            if i:
                y += heights[i - 1][1] + 2 * pady + a
            tops.append(y - a - pady)
            x = 0.0
            for j, c in enumerate(r):
                out.put(x + (col_w[j] - c.w) / 2, y, c)
                x += col_w[j]
        top = -heights[0][0] - pady
        bottom = y + heights[-1][1] + pady
        width = sum(col_w)
        th = 2.0
        x = 0.0
        for j in range(ncol - 1):
            x += col_w[j]
            out.put(0, 0, Box(parts=[(0, 0, Rect(x - th / 2, top, x + th / 2, bottom))]))
        for t in tops[1:]:
            out.put(0, 0, Box(parts=[(0, 0, Rect(0, t - th / 2, width, t + th / 2))]))
        out.w, out.a, out.d = width, -top, bottom
        return out

    # -- a row ----------------------------------------------------------------------------
    def row_lines(self, row: TRow, width: float) -> list[list[tuple[float, Box]]]:
        """The row's content broken into lines that fit ``width`` (x relative to the content
        column; continuation lines start at the hanging indent)."""
        if row.table is not None:
            return [[(0.0, self.table(row))]]
        gap = cell_gap(row) * CELL_PX
        frags: list[tuple[Box, float, bool]] = []  # box, space before, first piece of an item
        for k, cell in enumerate(row.cells):
            pieces = self.cell_frags(cell)
            whole = self.join(pieces)
            if whole.w <= width - HANG or len(pieces) == 1:
                frags.append((whole, gap if k else 0.0, True))
            else:
                for i, (b, g) in enumerate(pieces):
                    frags.append((b, (gap if k else 0.0) if i == 0 else g, i == 0))
        lines: list[list[tuple[float, Box]]] = [[]]
        x = 0.0
        for b, g, _first in frags:
            if lines[-1] and x + g + b.w > width:
                lines.append([])
                x = HANG
            elif lines[-1]:
                x += g
            lines[-1].append((x, b))
            x += b.w
        return lines

    def number_box(self, n: int, baseline: float, mark: str, page: Box) -> None:
        label = text_box(self.fonts, str(n), "ui_b", 24, NUM_FG, strut=False)
        bw, bh = max(44.0, label.w + 22), 38.0
        cy = baseline - 0.30 * TEXT_PX
        x0 = MARGIN
        page.put(0, 0, Box(parts=[(0, 0, RoundRect(x0, cy - bh / 2, x0 + bw, cy + bh / 2, 9))]))
        page.put(x0 + (bw - label.w) / 2, cy + 8.5, label)
        if mark:
            m = text_box(self.fonts, mark, "ui_b", UI_PX + 1, MUTED, strut=False)
            page.put(x0 + bw + 9, cy + 8.5, m)

    def page(self, p: TPage) -> tuple[Box, int, list[dict]]:
        f = self.fonts
        out = Box()
        width = CONTENT_R - CONTENT_X
        y = 40.0
        # header
        title = text_box(f, f"Page {p.id} — {p.title}", "ui_b", 36, INK, strut=False)
        y += title.a
        out.put(MARGIN, y, title)
        sub = text_box(f, f"{STEP_NAME[p.part]}  ·  about {page_minutes(p):.0f} min", "ui", UI_PX, NOTE,
                       strut=False)
        if MARGIN + title.w + 22 + sub.w <= CONTENT_R:
            out.put(MARGIN + title.w + 22, y, sub)
        else:  # a long title: the step goes on a line of its own
            y += title.d + 8 + sub.a
            out.put(MARGIN, y, sub)
        y += title.d + 16
        for para in page_intro(p):
            for line in wrap_text(f, para, "ui", UI_PX, CONTENT_R - MARGIN, INTRO):
                y += line.a
                out.put(MARGIN, y, line)
                y += line.d + 6
            y += 6
        y += 10
        out.put(0, 0, Box(parts=[(0, 0, Rect(MARGIN, y, CONTENT_R, y + 2, (200, 204, 212)))]))
        y += 2
        rows_info: list[dict] = []
        for row in p.rows:
            if range_note(p, row):
                y += 14
                for line in wrap_text(f, row.note, "ui_i", UI_PX, CONTENT_R - MARGIN, NOTE):
                    y += line.a
                    out.put(MARGIN, y, line)
                    y += line.d + 4
            top = y
            y += ROW_PAD
            if row.index == 0:
                code = text_box(f, p.id, "text", TEXT_PX)
                remark = text_box(f, "← the page code, on the 2nd line from the top", "ui_i", UI_PX, MUTED)
                lines = [[(0.0, code), (code.w + 26, remark)]]
            elif row.kind == "para":
                lines = [[(0.0, b)] for b in wrap_text(f, row.cells[0].src, "text", TEXT_PX, width, INK)]
            else:
                lines = self.row_lines(row, width)
            if row_wide_mark(row):
                mark = text_box(f, "← 2 cells apart", "ui_i", UI_PX, MUTED)
                last = lines[-1]
                end = max(x + b.w for x, b in last)
                if end + 30 + mark.w <= width:
                    last.append((end + 30, mark))
                else:
                    lines.append([(HANG, mark)])
            first = True
            for line in lines:
                a = max([b.a for _, b in line] + [0.74 * TEXT_PX])
                d = max([b.d for _, b in line] + [0.3 * TEXT_PX])
                if first:
                    a = max(a, 0.30 * TEXT_PX + 19)
                y += a if first else LINE_GAP + a
                if first:
                    self.number_box(row.index, y, row_step_mark(p, row), out)
                    first = False
                for x, b in line:
                    out.put(CONTENT_X + x, y, b)
                y += d
            if row.note and not range_note(p, row):
                y += 8
                for line in wrap_text(f, row.note, "ui_i", UI_PX, width, NOTE):
                    y += line.a
                    out.put(CONTENT_X, y, line)
                    y += line.d + 4
            y += ROW_PAD
            rows_info.append({"row": row.index, "top": int(math.floor(top)), "bottom": int(math.ceil(y))})
            out.put(0, 0, Box(parts=[(0, 0, Rect(MARGIN, y, CONTENT_R, y + 1, RULE))]))
            y += 1
        height = int(math.ceil(y + 40))
        return out, height, rows_info


def render_page(p: TPage, setter: PageSetter) -> tuple[Image.Image, dict]:
    """The picture of one template page and its entry for index.json."""
    box, height, rows = setter.page(p)
    img = Image.new("RGB", (PAGE_W, height), BG)
    Painter(img, setter.fonts).box(box, 0.0, 0.0)
    info = {"id": p.id, "title": p.title, "part": p.part, "file": f"{p.id}.png", "width": PAGE_W,
            "height": height, "n_rows": len(p.rows) - 1, "rows": rows}
    return img, info


def build_guide(manifest: Path = MANIFEST, out_dir: Path = OUT_DIR, fonts_dir: Path = FONT_DIR,
                only: set[str] | None = None) -> list[dict]:
    """Draw the pages (all, or those in ``only``) into ``out_dir`` and write index.json."""
    fonts = Fonts(fonts_dir)
    setter = PageSetter(fonts)
    pages = load_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    old: dict[str, dict] = {}
    if only and index_path.is_file():
        old = {e["id"]: e for e in json.loads(index_path.read_text(encoding="utf-8"))["pages"]}
    entries = []
    for p in pages:
        if only and p.id not in only:
            if p.id in old:
                entries.append(old[p.id])
            continue
        img, info = render_page(p, setter)
        img.save(out_dir / info["file"], optimize=True)
        entries.append(info)
        print(f"{p.id}: {info['width']}x{info['height']}, {info['n_rows']} rows")
    index = {"generated_by": "tools/guide_pages.py", "manifest": "template/manifest.txt", "pages": entries}
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    problems = []
    if fonts.missing_chars:
        problems.append("characters no font has: " + " ".join(sorted(fonts.missing_chars)))
    if setter.math.unshown:
        problems.append("labels without a printable form: " + " ".join(sorted(setter.math.unshown)))
    for m in problems:
        print("PROBLEM:", m)
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Typeset the template pages as PNG pictures (handwriter/guide/).")
    ap.add_argument("--only", help="comma-separated page ids (default: all pages)")
    ap.add_argument("--fonts", type=Path, default=FONT_DIR, help="folder with the font files")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    try:
        build_guide(MANIFEST, args.out, args.fonts, only)
    except FontError as e:
        print(f"guide_pages: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
