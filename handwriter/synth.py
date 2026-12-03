"""Symbols the writer never wrote on the sample pages, built from strokes he did write.

Every recipe takes real glyphs from the library (never drawn shapes or fonts) and turns,
mirrors, crops and overlays them: an ``8`` lying on its side is ``∞``, an upside-down ``i``
is ``!``, a ``B`` without its lower bowl is ``P``, two brackets set end to end make a brace.
The ink, the pen width and the slant therefore stay the writer's; the *shape* is my guess at
how he would write the symbol, which is exactly what the handwritten template replaces.

Every use of a recipe is reported.  ``Synth.RECIPES`` lists what can be built.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import glyphops as ops
from .ink import PPC
from .library import Glyph, Library

C = float(PPC)
K = 0.36  # tan of the slant of the print-like math hand (about 20 degrees)
XH = 0.62  # heights in cells: small letter, digit, capital
DIG = 0.86
CAP = 1.30


class NoSource(Exception):
    pass


class Synth:
    def __init__(self, lib: Library, rng: np.random.Generator, words=None, variants: int = 5):
        self.lib = lib
        self.rng = rng
        self.words = words  # WordSynth: source of single cursive letters
        self.n_variants = variants
        self.cache: dict[tuple[str, int], list[Glyph]] = {}
        self.failed: dict[str, str] = {}

    # ---- sources -------------------------------------------------------------------------
    def real(self, label: str, level: int = 0, tall: bool | None = None, pick=None) -> Glyph:
        gs = [g for g in self.lib.by_label.get((label, level), []) if g.source != "synth"]
        if not gs:
            raise NoSource(label)
        gs = sorted(gs, key=lambda g: -g.quality)[: max(4, len(gs) // 2)]
        if tall is not None:
            hs = np.array([g.asc + g.desc for g in gs])
            order = np.argsort(hs)
            gs = [gs[i] for i in (order[-max(2, len(gs) // 4):] if tall else order[: max(2, len(gs) // 3)])]
        if pick is not None:
            gs = sorted(gs, key=pick)[: max(2, len(gs) // 3)]
        return gs[int(self.rng.integers(len(gs)))]

    def letter(self, ch: str) -> Glyph:
        g = self.words.letter(ch) if self.words is not None else None
        if g is None:
            raise NoSource("letter " + ch)
        return g

    # ---- operations ----------------------------------------------------------------------
    @staticmethod
    def _wrap(g: Glyph, a: np.ndarray, ox: float, oy: float) -> Glyph:
        return ops.remeasure(g, a, ox, oy)

    def mirror(self, g: Glyph, plain: bool = False) -> Glyph:
        """Left-right mirror image.  Letter-like shapes keep leaning the way the hand leans;
        ``plain`` gives the true mirror image (a slash becomes a backslash)."""
        a = np.ascontiguousarray(g.a[:, ::-1])
        if plain:
            return self._wrap(g, a, 0, g.oy)
        out, pad = ops._shear(a, 2 * K, g.oy)
        return self._wrap(g, out, 0, g.oy)

    def squash(self, g: Glyph, sy: float) -> Glyph:
        """Flatten a wavy stroke without thinning it."""
        h, w = g.a.shape
        nh = max(2, int(round(h * sy)))
        a = cv2.resize(g.a, (w, nh), interpolation=cv2.INTER_AREA)
        a = cv2.dilate(a, np.ones((2, 1), np.uint8)) * 0.5 + a * 0.5 if sy < 0.85 else a
        return ops.remeasure(g, a.astype(np.float32), g.ox, g.oy * nh / h)

    def half_of(self, label: str, height: float, upper: bool) -> Glyph:
        """The upper or lower part of a round glyph (0, O): an arch or a cup."""
        g = self.real(label, tall=True)
        g = ops.scale_keep_pen(g, float(np.clip((height / 0.6) * C / max(g.asc + g.desc, 1), 0.6, 2.2)))
        return self.keep(g, 0, 0.0 if upper else 0.4, 1, 0.6 if upper else 1.0, soft=3)

    def dot(self) -> Glyph:
        return self.real("cdot") if self.lib.has("cdot", 0) else self.real("period")

    def flip(self, g: Glyph) -> Glyph:
        """Upside down (mirrored top to bottom), leaning the usual way; the ink then stands on the line."""
        x0, y0, x1, y1 = ops.ink_box(g.a)
        a = np.ascontiguousarray(g.a[::-1, :])
        h = g.a.shape[0]
        out, pad = ops._shear(a, 2 * K, h - y0)
        return self._wrap(g, out, 0, h - y0)

    def turn(self, g: Glyph, deg: float) -> Glyph:
        """Rotate about the centre of the ink; the result stands on the baseline."""
        x0, y0, x1, y1 = ops.ink_box(g.a)
        gg = replace(g, ox=(x0 + x1) // 2, oy=(y0 + y1) // 2)
        r = ops.rotate(gg, deg)
        bx0, by0, bx1, by1 = ops.ink_box(r.a)
        return self._wrap(r, r.a, bx0, by1)

    def half_turn(self, g: Glyph) -> Glyph:
        return self.turn(g, 180.0)

    @staticmethod
    def size(g: Glyph, s: float) -> Glyph:
        return ops.scale_keep_pen(g, s)

    def fit_h(self, g: Glyph, cells: float) -> Glyph:
        """Bring the ink height to ``cells`` (pen kept); small corrections only make sense."""
        h = max(g.asc + g.desc, 1)
        return ops.scale_keep_pen(g, float(np.clip(cells * C / h, 0.55, 1.7)))

    @staticmethod
    def keep(g: Glyph, x0: float = 0.0, y0: float = 0.0, x1: float = 1.0, y1: float = 1.0, soft: int = 4) -> Glyph:
        """Keep a part of the ink box (fractions; y from the top), fading out over ``soft`` px."""
        bx0, by0, bx1, by1 = ops.ink_box(g.a)
        w, h = bx1 - bx0, by1 - by0
        cx0, cx1 = bx0 + x0 * w, bx0 + x1 * w
        cy0, cy1 = by0 + y0 * h, by0 + y1 * h
        xs = np.arange(g.a.shape[1], dtype=np.float32)
        ys = np.arange(g.a.shape[0], dtype=np.float32)
        wx = np.clip((xs - cx0) / soft + 0.5, 0, 1) * np.clip((cx1 - xs) / soft + 0.5, 0, 1)
        wy = np.clip((ys - cy0) / soft + 0.5, 0, 1) * np.clip((cy1 - ys) / soft + 0.5, 0, 1)
        a = g.a * wy[:, None] * wx[None, :]
        return ops.remeasure(g, a, g.ox, g.oy)

    @staticmethod
    def parts_of(g: Glyph) -> list[Glyph]:
        """The separate strokes of a glyph (connected components), top to bottom."""
        n, lab, st, cen = cv2.connectedComponentsWithStats((g.a > 0.25).astype(np.uint8), connectivity=8)
        out = []
        for i in sorted(range(1, n), key=lambda i: cen[i][1]):
            if st[i, cv2.CC_STAT_AREA] < 40:
                continue
            m = cv2.dilate((lab == i).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            out.append(ops.remeasure(g, np.where(m, g.a, 0), g.ox, g.oy))
        return out

    def stroke(self, length: float, upright: bool = False, lean: float | None = None) -> Glyph:
        """A straight stroke of the given length (cells): a fraction bar, turned upright if asked."""
        bar = self.real("fracbar", 0, pick=lambda g: abs(g.w - length * C))
        if abs(bar.w - length * C) > 3:
            bar = ops.stretch_along_x(bar, length * C, 0.1, 0.1)
        if not upright:
            return bar
        ang = 90.0 - np.degrees(np.arctan(K if lean is None else lean)) + float(self.rng.normal(0, 1.5))
        return self.turn(bar, ang)

    def stem(self, height: float) -> Glyph:
        """A slanted stem like the writer's ')' or '|', brought to the given height (cells)."""
        for label in ("vert", "rparen"):
            try:
                g = self.real(label, 0, pick=lambda g: abs((g.asc + g.desc) - height * C))
                break
            except NoSource:
                continue
        else:
            return self.stroke(height, upright=True)
        if abs((g.asc + g.desc) - height * C) > 4:
            g = ops.stretch_along_y(g, height * C)
        # stems of letters lean like the rest of the print-like hand, less than a ')' does
        lean = ops.slant_of(g)
        want = K + float(self.rng.normal(0, 0.04))
        if lean > want + 0.06:
            a, pad = ops._shear(g.a, want - lean, g.oy)
            g = ops.remeasure(g, a, g.ox + pad, g.oy)
        return g

    # ---- composing -----------------------------------------------------------------------
    def compose(self, items: list[tuple[Glyph, float, float]], label: str, ref: Glyph | None = None,
                mode: str = "max") -> Glyph:
        """Overlay glyphs.  Each item: (glyph, x, y) = where the lower-left corner of its ink goes,
        in cells, y upwards from the baseline."""
        boxes = []
        for g, x, y in items:
            bx0, by0, bx1, by1 = ops.ink_box(g.a)
            px = int(round(x * C)) - bx0
            py = int(round(-y * C)) - by1
            boxes.append((g, px, py))
        x0 = min(px for g, px, py in boxes) - 4
        y0 = min(py for g, px, py in boxes) - 4
        x1 = max(px + g.a.shape[1] for g, px, py in boxes) + 4
        y1 = max(py + g.a.shape[0] for g, px, py in boxes) + 4
        out = np.zeros((y1 - y0, x1 - x0), np.float32)
        for g, px, py in boxes:
            dst = out[py - y0: py - y0 + g.a.shape[0], px - x0: px - x0 + g.a.shape[1]]
            if mode == "max":
                np.maximum(dst, g.a, out=dst)
            else:
                np.add(dst, g.a, out=dst)
        base = ref or items[0][0]
        ix0, iy0, ix1, iy1 = ops.ink_box(out)
        peaks = [g.meta.get("peak", 0) for g, _, _ in items if g.meta.get("peak", 0) > 0]
        return Glyph(0, label, 0, "synth", "recipe:" + label, ix0, -y0, ix1 - ix0, -y0 - iy0, iy1 + y0,
                     float(min(g.quality for g, _, _ in items)), "", a=out,
                     meta={"peak": float(np.median(peaks)) if peaks else base.meta.get("peak", 0)})

    def one(self, g: Glyph, label: str, y: float = 0.0, x: float = 0.0) -> Glyph:
        """A single transformed glyph standing with the bottom of its ink at height y."""
        return self.compose([(g, x, y)], label)

    @staticmethod
    def wh(g: Glyph) -> tuple[float, float]:
        return g.w / C, (g.asc + g.desc) / C

    # ---- recipes -------------------------------------------------------------------------
    def build(self, label: str) -> Glyph:
        r = self.rng
        j = lambda s=0.03: float(r.normal(0, s))  # a little wobble in cells
        if label == "infty":
            return self.one(self.turn(self.real("8"), 90 + r.normal(0, 4)), label, 0.12 + j())
        if label == "excl":
            st = self.fit_h(self.real("rparen", tall=False), 0.8)
            return self.compose([(st, 0.07, 0.24), (self.dot(), 0.0, 0.0)], label)
        if label in ("slash", "setminus"):
            # a straight stroke that leans clearly more than the letters do.  (One of the writer's
            # closing brackets used to stand in here: a steep one read as a bar or a «1» - «y|x» -
            # and a round one as a bracket.)
            # (his cursive leans 0.5 and his «1» with it: a slash that leans 0.6 is still read as a
            # bar or a one - «2/9» as «219».  It leans like a diagonal and reaches below the line.)
            st = self.stroke(1.45 + j(0.04), upright=True, lean=0.95 + j(0.05))
            return self.one(st if label == "slash" else self.mirror(st, True), label, -0.2)
        if label == "gt":
            return self.one(self.gt(), label, 0.12 + j())
        if label == "lt":
            return self.one(self.lt(), label, 0.12 + j())
        if label == "sim":
            return self.one(self.tilde(), label, 0.22 + j())
        if label == "approx":
            a, b = self.squash(self.tilde(), 0.75), self.squash(self.tilde(), 0.75)
            return self.compose([(a, 0, 0.47 + j()), (b, j(0.04), 0.12 + j())], label)
        if label == "ne":
            eq = self.real("eq")
            sl = self.fit_h(self.real("rparen", tall=False), 0.75)
            w, h = self.wh(eq)
            return self.compose([(eq, 0, 0.18), (sl, w * 0.25 + j(), 0.05)], label)
        if label == "equiv":
            eq = self.real("eq")
            bar = self.real("minus", pick=lambda g: abs(g.w - eq.w))
            return self.compose([(eq, 0, 0.3), (bar, j(), 0.1)], label)
        if label == "pm":
            return self.compose([(self.real("plus"), 0, 0.3), (self.real("minus"), 0.02 + j(), 0.08)], label)
        if label == "mp":
            return self.compose([(self.real("minus"), 0.02 + j(), 0.72), (self.real("plus"), 0, 0.02)], label)
        if label == "times":
            return self.one(self.turn(self.real("plus"), 45 + r.normal(0, 4)), label, 0.12)
        if label == "div":
            bar = self.real("minus")
            w, _ = self.wh(bar)
            return self.compose([(bar, 0, 0.34), (self.dot(), w * 0.4, 0.55), (self.dot(), w * 0.4, 0.08)], label)
        if label == "to":
            shaft = self.real("minus", pick=lambda g: -g.w)
            head = self.fit_h(self.half_turn(self.lt()), 0.36)
            w, _ = self.wh(shaft)
            hw, hh = self.wh(head)
            return self.compose([(shaft, 0, 0.34), (head, w - hw * 0.8, 0.36 - hh / 2 + j(0.02))], label)
        if label == "Leftrightarrow":
            ra = self.real("Rightarrow")
            head = self.fit_h(self.lt(), 0.5)
            return self.compose([(ra, 0.15, 0.1), (head, 0, 0.12)], label)
        if label in ("nearrow", "searrow"):
            g = self.turn(self.build("to"), 35 if label == "nearrow" else -35)
            return self.one(g, label, 0.05)
        if label == "percent":
            o1, o2 = self.real("0", 1), self.real("0", 1)
            sl = self.real("rparen", tall=False)
            w, h = self.wh(sl)
            return self.compose([(sl, 0.25, -0.05), (o1, 0, h * 0.5), (o2, 0.25 + w * 0.75, -0.02)], label)
        if label == "degree":
            return self.one(self.size(self.real("0", 1), 0.62), label, 0.75)
        if label == "partial":
            return self.one(self.mirror(self.real("6")), label, 0.0)
        if label == "emptyset":
            o = self.real("O") if self.lib.has("O", 0) and r.random() < 0.3 else self.real("0")
            sl = self.fit_h(self.real("rparen", tall=False), 1.25)
            w, h = self.wh(o)
            return self.compose([(o, 0.12, 0), (sl, 0.0, -0.15)], label)
        if label == "notin":
            e = self.real("in")
            sl = self.fit_h(self.real("rparen", tall=False), 1.0)
            return self.compose([(e, 0, 0.1), (sl, 0.12, -0.1)], label)
        if label == "subset":
            return self.one(self.fit_h(self.real("C"), 0.75), label, 0.08)
        if label == "supset":
            return self.one(self.mirror(self.fit_h(self.real("C"), 0.75)), label, 0.08)
        if label == "subseteq":
            c = self.fit_h(self.real("C"), 0.7)
            bar = self.real("minus")
            return self.compose([(c, 0, 0.3), (bar, 0, 0.06)], label)
        if label in ("cup", "bigcup"):
            return self.one(self.half_of("0", 0.8 if label == "cup" else 1.0, upper=False), label, 0.02)
        if label in ("cap", "bigcap"):
            return self.one(self.half_of("0", 0.8 if label == "cap" else 1.0, upper=True), label, 0.02)
        if label == "forall":
            return self.one(self.half_turn(self.real("A")), label, 0.0)
        if label == "exists":
            br = self.fit_h(self.real("rbrack"), 1.1)
            bar = self.real("minus")
            w, h = self.wh(br)
            return self.compose([(br, 0.15, 0), (bar, 0.0, h * 0.45)], label)
        if label == "nabla":
            return self.one(self.half_turn(self.build("Delta")), label, 0.0)
        if label == "angle":
            return self.one(self.fit_h(self.lt(), 0.9), label, 0.0)
        if label == "ldots" or label == "cdots":
            d = [self.dot() for _ in range(3)]
            y = 0.0 if label == "ldots" else 0.35
            return self.compose([(d[0], 0, y), (d[1], 0.3 + j(0.02), y + j(0.02)), (d[2], 0.6 + j(0.02), y + j(0.02))], label)
        if label == "ll" or label == "gg":
            a = self.fit_h(self.lt(), 0.6)
            b = self.fit_h(self.lt(), 0.6)
            g = self.compose([(a, 0, 0.12), (b, 0.3, 0.12 + j())], label)
            return g if label == "ll" else self.one(self.half_turn(g), label, 0.12)
        if label == "propto":
            g = self.keep(self.build("infty"), 0.0, 0.0, 0.8, 1.0)
            return self.one(g, label, 0.12)
        if label == "perp":
            return self.compose([(self.stroke(0.8), 0, 0.0), (self.stroke(0.85, upright=True, lean=0.0), 0.33, 0.02)], label)
        if label == "parallel" or label == "dvert":
            a, b = self.stem(1.2), self.stem(1.2)
            return self.compose([(a, 0, -0.1), (b, 0.22 + j(0.02), -0.1)], label)
        if label == "question":
            return self.one(self.real("question"), label)
        if label == "dash":
            return self.one(self.stroke(0.9), label, 0.32)
        if label == "hyphen":
            return self.one(self.real("minus", pick=lambda g: g.w), label, 0.3)
        if label == "apostrophe":
            return self.one(self.real("prime"), label, 0.75)
        if label in ("laquo", "raquo"):
            g = self.compose([(self.fit_h(self.lt(), 0.45), 0, 0.2), (self.fit_h(self.lt(), 0.45), 0.2, 0.2 + j(0.02))], label)
            return g if label == "laquo" else self.one(self.half_turn(g), label, 0.2)
        # ---- brackets ---------------------------------------------------------------------
        if label in ("lbrace", "rbrace", "casesbrace"):
            # a brace is two S-shaped strokes meeting in a point: an integral sign above an
            # upside-down one
            half = 0.72 if label != "casesbrace" else 1.45
            top = self.real("int", tall=False)
            bot = self.flip(self.real("int", tall=False))
            top = self.fit_h(top, half) if label != "casesbrace" else top
            bot = self.fit_h(bot, half) if label != "casesbrace" else bot
            _, hb = self.wh(bot)
            wt, ht = self.wh(top)
            g = self.compose([(bot, 0.0, -0.3), (top, K * hb * 0.55 + 0.02, -0.3 + hb * 0.97)], "lbrace")
            if label == "rbrace":
                g = self.one(self.mirror(g, True), label, -0.3)
            g.label = label
            return g
        # ---- accents ----------------------------------------------------------------------
        if label == "hat":
            a = self.fit_h(self.real("prime"), 0.3)
            b = self.mirror(self.fit_h(self.real("prime"), 0.3), True)
            wa, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, wa * 0.75, 0)], label)
        if label == "tilde":
            return self.one(self.size(self.tilde(), 0.75), label, 0.0)
        if label == "vec":
            return self.one(self.size(self.build("to"), 0.8), label, 0.0)
        # ---- big operators ----------------------------------------------------------------
        if label in ("Sigma", "sum"):
            return self.sigma(1.25 if label == "Sigma" else 1.5, label)
        if label in ("Pi", "prod"):
            hh = 1.2 if label == "Pi" else 1.45
            a, b = self.stem(hh), self.stem(hh)
            roof = self.stroke(0.95)
            return self.compose([(a, 0.05, 0), (b, 0.6, 0), (roof, 0.0 + K * hh * 0.9, hh - 0.08)], label)
        if label == "iiint":
            a, b, c = self.real("int"), self.real("int"), self.real("int")
            return self.compose([(a, 0, -0.2), (b, 0.45, -0.2), (c, 0.9, -0.2)], label)
        if label == "oint":
            i = self.real("int")
            o = self.real("0", 1)
            _, h = self.wh(i)
            return self.compose([(i, 0, -0.2), (o, 0.12, -0.2 + h * 0.36)], label)
        # ---- Greek ------------------------------------------------------------------------
        if label == "sigma":
            o = self.real("o")
            roof = self.real("minus", pick=lambda g: abs(g.w - 0.5 * C))
            w, h = self.wh(o)
            return self.compose([(o, 0, 0), (roof, w * 0.45, h * 0.8)], label)
        if label == "lambda":
            long = self.mirror(self.fit_h(self.real("rparen", tall=False), 1.25), True)
            leg = self.fit_h(self.real("rparen", tall=False), 0.62)
            w, h = self.wh(long)
            return self.compose([(long, 0.18, 0), (leg, 0.0, 0)], label)
        if label == "Lambda":
            a = self.fit_h(self.real("rparen", tall=False), 1.25)
            b = self.mirror(self.fit_h(self.real("rparen", tall=False), 1.25), True)
            wa, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, wa * 0.85, 0)], label)
        if label == "Delta":
            a = self.fit_h(self.real("rparen", tall=False), 1.2)
            b = self.mirror(self.fit_h(self.real("rparen", tall=False), 1.2), True)
            wa, _ = self.wh(a)
            wb, _ = self.wh(b)
            base = self.stroke(wa * 0.85 + wb)
            return self.compose([(a, 0.02, 0.03), (b, wa * 0.85, 0.03), (base, 0, -0.03)], label)
        if label == "Gamma":
            st = self.stem(1.25)
            roof = self.stroke(0.7)
            return self.compose([(st, 0, 0), (roof, K * 1.15, 1.18)], label)
        if label in ("theta", "Theta"):
            o = self.real("0") if label == "theta" else self.real("O")
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.4 * C))
            w, h = self.wh(o)
            return self.compose([(o, 0, 0), (bar, w * 0.2, h * 0.45)], label)
        if label == "Phi":
            o = self.fit_h(self.real("O") if self.lib.has("O", 0) else self.real("0", tall=True), 1.0)
            st = self.stem(1.55)
            w, h = self.wh(o)
            return self.compose([(o, 0.1, 0.15), (st, 0.1 + w * 0.5 - self.x_at(st, 0.65) - 0.03, -0.12)], label)
        if label == "Psi":
            u = self.fit_h(self.real("u"), 0.85)
            st = self.stem(1.35)
            w, h = self.wh(u)
            return self.compose([(u, 0, 0.42), (st, w * 0.22, 0)], label)
        if label == "psi":
            u = self.real("u")
            st = self.stem(1.3)
            w, h = self.wh(u)
            return self.compose([(u, 0, 0), (st, w * 0.15, -0.45)], label)
        if label == "Omega":
            arc = self.half_of("0", 1.15, upper=True)
            f1 = self.real("minus", pick=lambda g: g.w)
            f2 = self.real("minus", pick=lambda g: g.w)
            w, h = self.wh(arc)
            return self.compose([(arc, 0.18, 0.04), (f1, 0, 0), (f2, w * 0.8, 0)], label)
        if label == "omega":
            a, b = self.real("v"), self.real("v")
            w, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, w * 0.72, j(0.02))], label)
        if label == "epsilon":
            return self.one(self.fit_h(self.mirror(self.real("3")), 0.72), label, 0.0)
        if label == "delta":
            g = self.mirror(self.real("6"))
            hook = self.fit_h(self.real("prime"), 0.28)
            w, h = self.wh(g)
            return self.compose([(g, 0, 0), (hook, w * 0.55, h - 0.12)], label)
        if label == "rho":
            o = self.real("o")
            st = self.fit_h(self.real("rparen", tall=False), 0.95)
            return self.compose([(o, 0.12, 0), (st, 0.0, -0.55)], label)
        if label == "chi":
            return self.one(self.fit_h(self.real("x"), 1.0), label, -0.35)
        if label == "nu":
            return self.one(self.real("v"), label, 0.0)
        if label == "tau":
            roof = self.tilde() if r.random() < 0.5 else self.real("minus", pick=lambda g: abs(g.w - 0.55 * C))
            st = self.fit_h(self.real("rparen", tall=False), 0.62)
            return self.compose([(st, 0.2, 0), (roof, 0, 0.55)], label)
        if label == "eta":
            n = self.real("n")
            tail = self.fit_h(self.real("rparen", tall=False), 0.75)
            w, h = self.wh(n)
            return self.compose([(n, 0, 0), (tail, w * 0.62, -0.55)], label)
        if label == "gamma":
            v = self.real("v")
            tail = self.keep(self.real("y"), 0, 0.5, 1, 1)
            w, h = self.wh(v)
            return self.compose([(v, 0.1, 0), (tail, 0, -0.75)], label)
        if label == "beta":
            b = self.real("B")
            st = self.fit_h(self.real("rparen", tall=False), 0.75)
            return self.compose([(self.fit_h(b, 1.15), 0.1, 0), (st, 0, -0.6)], label)
        if label == "alpha":
            return self.one(self.real("a") if self.lib.has("a", 0) else self.letter("а"), label, 0.0)
        if label == "kappa":
            return self.one(self.fit_h(self.build("k"), 0.7), label, 0.0)
        if label == "xi":
            e = self.fit_h(self.mirror(self.real("3")), 0.95)
            hook = self.real("minus", pick=lambda g: abs(g.w - 0.35 * C))
            tail = self.fit_h(self.real("comma"), 0.4)
            w, h = self.wh(e)
            return self.compose([(e, 0, 0.0), (hook, 0.05, h - 0.05), (tail, w * 0.3, -0.2)], label)
        if label == "zeta":
            c = self.fit_h(self.real("c"), 0.95)
            hook = self.real("minus", pick=lambda g: abs(g.w - 0.35 * C))
            tail = self.fit_h(self.real("comma"), 0.4)
            w, h = self.wh(c)
            return self.compose([(c, 0, 0.0), (hook, 0.05, h - 0.05), (tail, w * 0.35, -0.2)], label)
        # ---- Latin small ------------------------------------------------------------------
        if label == "a":
            return self.one(self.letter("а"), label, 0.0)
        if label == "e":
            return self.one(self.fit_h(self.mirror(self.real("9")), 0.74), label, 0.0)
        if label == "b":
            st = self.stem(1.2)
            bowl = self.fit_h(self.mirror(self.real("c")), 0.6)
            return self.compose([(st, 0.0, 0.0), (bowl, self.x_at(st, 0.25) + 0.03, 0.0)], label)
        if label == "g":
            nine = self.fit_h(self.real("9"), 1.2)
            return self.one(nine, label, -0.55)
        if label == "q":
            bowl = self.real("c")
            st = self.fit_h(self.real("rparen", tall=False), 1.15)
            w, h = self.wh(bowl)
            return self.compose([(bowl, 0.0, 0.0), (st, w - 0.1 - self.x_at(st, 0.75), -0.55)], label)
        if label == "p":
            st = self.fit_h(self.real("rparen", tall=False), 1.15)
            bowl = self.mirror(self.real("c"))
            return self.compose([(st, 0.0, -0.55), (bowl, self.x_at(st, 0.75) + 0.02, 0.0)], label)
        if label == "f":
            i = self.real("int", tall=False)
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.45 * C))
            w, h = self.wh(i)
            return self.compose([(i, 0, -0.45), (bar, w * 0.2, 0.45)], label)
        if label == "h":
            n = self.real("n")
            st = self.stem(1.2)
            return self.compose([(st, 0, 0), (n, 0.1, 0)], label)
        if label == "k":
            return self.k_shape(1.2, 0.62, label)
        if label == "l":
            return self.one(self.stem(1.2), label, 0.0)
        if label == "j":
            tail = self.keep(self.real("y"), 0, 0.42, 1, 1)
            dot = self.real("period")
            w, h = self.wh(tail)
            return self.compose([(tail, 0, -0.75), (dot, w * 0.8, 0.85)], label)
        if label == "w":
            a, b = self.real("v"), self.real("v")
            w, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, w * 0.72, j(0.02))], label)
        if label == "t" and not self.lib.has("t", 0):
            st = self.fit_h(self.real("rparen", tall=False), 1.0)
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.45 * C))
            return self.compose([(st, 0.08, 0), (bar, 0, 0.55)], label)
        if label == "m" and not self.lib.has("m", 0):
            a, b = self.real("n"), self.real("n")
            w, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, w * 0.6, 0)], label)
        # ---- Latin capitals ---------------------------------------------------------------
        if label == "P":
            return self.one(self.letter_P(), label, 0.0)
        if label == "R":
            p = self.letter_P()
            leg = self.mirror(self.fit_h(self.real("rparen", tall=False), 0.7), True)
            w, h = self.wh(p)
            return self.compose([(p, 0, 0), (leg, w * 0.35, 0)], label)
        if label == "H":
            a, b = self.stem(1.3), self.stem(1.3)
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.55 * C))
            return self.compose([(a, 0, 0), (b, 0.55, 0), (bar, 0.25, 0.6)], label)
        if label == "N":
            a, b = self.stem(1.3), self.stem(1.3)
            d = self.mirror(self.fit_h(self.real("rparen", tall=False), 1.3), True)
            return self.compose([(a, 0, 0), (d, 0.25, 0), (b, 0.62, 0)], label)
        if label == "E":
            br = self.fit_h(self.real("lbrack"), 1.3)
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.4 * C))
            w, h = self.wh(br)
            return self.compose([(br, 0, 0), (bar, 0.22, h * 0.48)], label)
        if label == "L":
            st = self.stem(1.3)
            foot = self.real("minus", pick=lambda g: abs(g.w - 0.6 * C))
            return self.compose([(st, 0, 0), (foot, 0.05, 0)], label)
        if label == "T":
            st = self.stem(1.25)
            roof = self.stroke(0.85)
            return self.compose([(st, 0.2, 0), (roof, 0.1, 1.2)], label)
        if label == "K":
            return self.k_shape(1.3, 1.25, label)
        if label == "X":
            a = self.fit_h(self.real("rparen", tall=False), 1.25)
            b = self.mirror(self.fit_h(self.real("rparen", tall=False), 1.25), True)
            wa, _ = self.wh(a)
            wb, _ = self.wh(b)
            return self.compose([(a, 0, 0), (b, (wa - wb) / 2 + 0.05, 0)], label)
        if label == "Y":
            v = self.fit_h(self.real("V") if self.lib.has("V", 0) else self.real("v"), 0.75)
            st = self.stem(0.7)
            w, h = self.wh(v)
            return self.compose([(v, 0.05, 0.6), (st, w * 0.3, 0)], label)
        if label == "Z":
            return self.one(self.fit_h(self.real("z"), 1.2), label, 0.0)
        if label == "W":
            a, b = self.real("V"), self.real("V")
            w, _ = self.wh(a)
            return self.compose([(a, 0, 0), (b, w * 0.6, j(0.02))], label)
        if label == "U":
            return self.one(self.half_of("0", 1.15, upper=False), label, 0.0)
        if label == "G":
            c = self.real("C")
            bar = self.real("minus", pick=lambda g: abs(g.w - 0.35 * C))
            w, h = self.wh(c)
            return self.compose([(c, 0, 0), (bar, w * 0.5, h * 0.35)], label)
        if label == "J":
            tail = self.real("rbrack")
            return self.one(self.keep(tail, 0, 0.08, 1, 1), label, 0.0)
        if label in "ABCDFIMOQSV" and len(label) == 1:
            return self.one(self.real(label), label, 0.0)
        # ---- strokes ----------------------------------------------------------------------
        if label == "tablerule" or label == "underline" or label == "overline" or label == "fracbar":
            return self.one(self.stroke(2.0), label, 0.0)
        if label == "evalbar":
            return self.one(self.real("vert", tall=True), label, -0.3)
        raise NoSource(label)

    def lt(self) -> Glyph:
        """A '<': the real one, or the upper part of a '≤'."""
        if self.lib.has("lt", 0) and self.rng.random() < 0.2:
            return self.real("lt")
        for _ in range(8):
            le = self.real("le")
            parts = self.parts_of(le)
            if len(parts) < 2:
                continue
            big = max(parts, key=lambda g: g.w * (g.asc + g.desc))
            h, whole = big.asc + big.desc, le.asc + le.desc
            if 0.38 * C < h < 0.82 * whole and 0.55 < big.w / max(h, 1) < 1.7:
                return ops.trim(big)
        if self.lib.has("lt", 0):
            return self.real("lt")
        return ops.trim(self.keep(self.real("le"), 0, 0, 1, 0.7))

    def gt(self) -> Glyph:
        """A '>': the upper stroke of the writer's own '≥', or his '<' turned round."""
        if self.lib.has("ge", 0):
            for _ in range(8):
                ge = self.real("ge")
                parts = self.parts_of(ge)
                if len(parts) < 2:
                    continue
                big = max(parts, key=lambda g: g.w * (g.asc + g.desc))
                h, whole = big.asc + big.desc, ge.asc + ge.desc
                if 0.38 * C < h < 0.82 * whole and 0.55 < big.w / max(h, 1) < 1.7:
                    return ops.trim(big)
        return self.half_turn(self.real("lt") if self.lib.has("lt", 0) else self.lt())

    @staticmethod
    def x_at(g: Glyph, y: float) -> float:
        """Where the (leftmost) stroke of a glyph is at height ``y`` cells above the bottom of its
        ink, in cells from the left end of the ink."""
        x0, y0, x1, y1 = ops.ink_box(g.a)
        row = int(np.clip(y1 - 1 - y * C, y0, y1 - 1))
        band = g.a[max(y0, row - 3): row + 4]
        cols = np.where((band > 0.25).any(0))[0]
        if not len(cols):
            return 0.0
        return float(cols.min() - x0) / C

    def tilde(self) -> Glyph:
        """A wave: the writer's 's' laid on its side."""
        s = self.real("s")
        g = self.turn(s, 90 + float(self.rng.normal(0, 4)))
        return ops.trim(self.squash(g, 0.86))

    def k_shape(self, stem_h: float, arms_h: float, label: str) -> Glyph:
        """A stem with two arms meeting at it: each arm is one of the writer's short slashes, turned."""
        st = self.stem(stem_h)
        half = arms_h / 2
        up = self.turn(self.fit_h(self.real("rparen", tall=False), half * 1.25), -28 + float(self.rng.normal(0, 4)))
        dn = self.turn(self.mirror(self.fit_h(self.real("rparen", tall=False), half * 1.25), True),
                       28 + float(self.rng.normal(0, 4)))
        x_mid = self.x_at(st, half) + 0.05
        return self.compose([(st, 0.0, 0.0), (up, x_mid, half - 0.04), (dn, x_mid, 0.0)], label)

    def letter_P(self) -> Glyph:
        """A stem with a bowl at its top: the bowl is a mirrored 'c'."""
        st = self.stem(1.3)
        bowl = self.fit_h(self.mirror(self.real("c")), 0.68)
        return self.compose([(st, 0.0, 0.0), (bowl, self.x_at(st, 0.75) + 0.02, 0.62)], "P")

    def sigma(self, height: float, label: str) -> Glyph:
        """Capital sigma: a '>' between two bars."""
        kink = self.fit_h(self.half_turn(self.lt()), height * 0.8)
        w, h = self.wh(kink)
        top = self.stroke(max(w, 0.7) + 0.2)
        bot = self.stroke(max(w, 0.7) + 0.25)
        return self.compose([(kink, 0.08, height * 0.1), (bot, 0.0, 0.0), (top, K * height * 0.6, height * 0.93)], label)

    RECIPES = ("infty excl slash setminus gt lt sim approx ne equiv pm mp times div to Leftrightarrow nearrow "
               "searrow percent degree partial emptyset notin subset supset subseteq cup cap bigcup bigcap forall "
               "exists nabla angle ldots cdots ll gg propto perp parallel dvert dash hyphen apostrophe laquo raquo "
               "lbrace rbrace casesbrace hat tilde vec Sigma sum Pi prod iiint oint sigma lambda Lambda Delta Gamma "
               "theta Theta Phi Psi psi Omega omega epsilon delta rho chi nu tau eta gamma beta alpha kappa xi zeta "
               "a e b g q p f h k l j w t m P R H N E L T K X Y Z W U G J").split()

    # ---- interface used by the layout ----------------------------------------------------
    def variants(self, label: str, level: int = 0) -> list[Glyph]:
        key = (label, level)
        if key in self.cache:
            return self.cache[key]
        out: list[Glyph] = []
        if label in self.failed:
            return out
        for _ in range(self.n_variants):
            try:
                g = self.build(label)
            except NoSource as e:
                self.failed[label] = f"needs {e}"
                break
            g.label = label
            g.source = "synth"
            if level >= 1:
                g = ops.scale_keep_pen(g, 0.64)
                g.level = 1
            g.origin = f"recipe:{label}"
            out.append(ops.trim(g))
        self.cache[key] = out
        return out

    def __call__(self, label: str, level: int, rng) -> Glyph | None:
        if label.startswith("fn:") or label == "word":
            return None
        vs = self.variants(label, min(level, 1))
        if not vs:
            return None
        if rng is None:
            return vs[0]
        return vs[int(rng.integers(len(vs)))]
