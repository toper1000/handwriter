"""Layout: how this hand places symbols relative to each other.

Not TeX's box-and-glue model.  Every box is made of real glyph instances that keep the
vertical position they had relative to their own baseline, and every distance (gap between
neighbours, raise of an exponent, overshoot of a fraction bar, place of an integral
limit) is drawn from what was measured on the real pages: a random real configuration is
copied rather than an average, so two writings of the same formula differ the way two
real writings do.

Units are pixels of the page raster (``PPC`` per 5 mm cell); y grows downwards; a box has
its origin at (left edge, baseline).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import glyphops as ops
from . import mathparse as mp
from .ink import PPC
from .library import Glyph, Library
from .symbols import BY_LABEL

C = float(PPC)


# symbols whose size follows their content, not the writer's letter size
STRETCHED = {"fracbar", "minus", "radical", "int", "iint", "lparen", "rparen", "lbrack", "rbrack", "vert",
             "overline", "underline", "casesbrace", "lbrace", "rbrace"}


class MissingGlyph(Exception):
    def __init__(self, label: str, level: int = 0):
        super().__init__(f"no glyph for {label!r}")
        self.label = label
        self.level = level


def cls_of(label: str) -> str:
    """Spacing class of a symbol."""
    if label == "word":
        return "word"
    if label.startswith("fn:"):
        return "op"
    s = BY_LABEL.get(label)
    if s is None:
        return "ord"
    if s.cat == "digit":
        return "dig"
    if s.cat in ("latin_lower", "latin_upper", "greek_lower", "greek_upper"):
        return "let"
    return s.cls


# gaps in cells, used only where the pages gave no measurement
DEFAULT_GAP = {
    ("dig", "dig"): 0.08, ("dig", "let"): 0.08, ("let", "let"): 0.12, ("let", "dig"): 0.10,
    ("un", "*"): 0.08, ("*", "bin"): 0.24, ("bin", "*"): 0.24, ("*", "rel"): 0.30, ("rel", "*"): 0.30,
    ("open", "*"): 0.06, ("*", "close"): 0.06, ("close", "*"): 0.14, ("*", "open"): 0.08,
    ("*", "punct"): 0.03, ("punct", "*"): 0.42, ("*", "pin"): 0.02, ("pin", "*"): 0.16, ("op", "*"): 0.16, ("*", "op"): 0.22, ("dec", "*"): 0.06,
    ("*", "dec"): 0.02, ("*", "*"): 0.14,
}

# The room between two words for a library that holds none of its own.  Word spaces are
# measured on pages of running text only (``build.natural_spacing``: on the word lists of the
# template the writer was asked to leave about a cell), and the template has no such page - a
# library made from the template alone knows nothing about them.  The guess above (0.14 cell)
# was then caught by the lower limit of a line of text, and EVERY space came out exactly 0.45
# cell wide (a stranger, 2026-12-11: "the spaces between words are too narrow").  The user's
# values: 0.5 cell the smallest, 0.95 the middle, 1.30 the largest; in between, the shape of
# measured writing - most spaces near the middle, few at the ends (his own twenty stand at
# 0.52 / 0.73 / 0.94 / 1.05 / 1.31 at these five points).  Read like a measured gap: at the
# point of the distribution the line stands at (``Hand.tight``), so a line is written a
# little closer or a little wider as a whole.
WORD_SPACE = ((0.12, 0.50), (0.25, 0.72), (0.50, 0.95), (0.75, 1.06), (0.88, 1.30))  # (point of the distribution, cells)
# "Word spacing" (the slider of the window, ``--word-space``): how much wider or narrower than
# the library gives them a render may ask the typed spaces to be
WORD_SPACE_RANGE = (0.5, 2.0)


@dataclass
class Ink:
    """One placed piece of ink: the glyph's reference point goes to (x, y)."""

    g: Glyph
    x: float
    y: float
    gain: float = 1.0
    sx: float = 1.0
    sy: float = 1.0
    shear: float = 0.0
    rot: float = 0.0
    hard: bool = False  # part of a tall structure (fraction, limits, system): lines keep clear of it
    soft: bool = False  # an underline: never "hard", whatever its length
    fixed: bool = False  # a drawing: stands exactly where it is put (its strokes have their own unrest)
    block: bool = False  # a row of a system or of a table: no line is written beside the rows (compose.stands_beside)


@dataclass
class Box:
    w: float = 0.0
    asc: float = 0.0
    desc: float = 0.0
    inks: list[Ink] = field(default_factory=list)
    first: tuple[str, str] = ("", "ord")  # (label, class) of the leftmost symbol
    last: tuple[str, str] = ("", "ord")
    tight_after: bool = False  # the right edge is a raised/lowered script: the next symbol may tuck in
    tall: bool = False  # contains a fraction, a big operator, a system: brackets around it grow

    def add(self, other: "Box", dx: float, dy: float = 0.0) -> None:
        self.tall = self.tall or other.tall
        for k in other.inks:
            self.inks.append(Ink(k.g, k.x + dx, k.y + dy, k.gain, k.sx, k.sy, k.shear, k.rot, k.hard, k.soft, k.fixed,
                                 k.block))
        self.w = max(self.w, dx + other.w)
        self.asc = max(self.asc, other.asc - dy)
        self.desc = max(self.desc, other.desc + dy)

    def shifted(self, dx: float, dy: float = 0.0) -> "Box":
        b = Box(first=self.first, last=self.last, tight_after=self.tight_after, tall=self.tall)
        b.add(self, dx, dy)
        b.w = self.w + dx
        return b


def glyph_box(g: Glyph, label: str, cls: str | None = None) -> Box:
    c = cls or cls_of(label)
    return Box(float(g.w), float(g.asc), float(g.desc), [Ink(g, 0.0, 0.0)], (label, c), (label, c))


# --------------------------------------------------------------------------------------
# the writer: library access, measured habits, slow drift
# --------------------------------------------------------------------------------------

GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "kappa", "lambda", "mu", "nu", "xi",
         "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega"}
OPERATOR_LETTER = {"sum": "Sigma", "prod": "Pi"}  # the letter that an operator is, where only the letter was written
OPERATOR_SCALE = 1.15  # an operator is written a little larger than the letter (synth builds it 1.5 against 1.25)


class Hand:
    def __init__(self, lib: Library, rng: np.random.Generator, synth=None, prose=None):
        self.lib = lib
        self.rng = rng
        self.synth = synth  # callable(label, level, rng) -> Glyph | None
        self.prose = prose  # object with .word(text, hand) -> Box
        self.recent: deque[int] = deque(maxlen=60)
        self.st = lib.stats or {}
        self.tight = 0.5  # where in the measured gap distribution this line currently sits
        self.word_space = 1.0  # "Word spacing": every typed space so many times as wide (1.0: as it is - nothing of it runs)
        self.usual_spaces = 0  # typed spaces that got a usual width, the library holding no measured one
        self.report: dict[str, dict] = {"synthesized": {}, "resized": {}, "stretched": {}, "assembled": {},
                                        "missing": {}}
        self.exclude: set[str] = set()  # origins (prefix match) that must not be used
        self._script_ratio = self._measure_script_ratio()
        # a page is written in one sitting: symbols keep their size along a line, and the hand has
        # the character of one day.  Typical height per symbol, a size factor that drifts slowly,
        # and a "home" source page whose glyphs are preferred.
        self.med_h: dict[tuple[str, int], float] = {}
        self.med_desc: dict[tuple[str, int], float] = {}  # how far below the line the symbol usually ends
        self.med_asc: dict[tuple[str, int], float] = {}  # ... and how far above it it begins
        self.on_line = False  # writing inside running text: symbols that stand where they usually stand
        pages: dict[str, int] = {}
        for key, gs in lib.by_label.items():
            real = [g for g in gs if g.source != "synth"]
            if len(real) >= 4 and key[0] not in STRETCHED:
                self.med_h[key] = float(np.median([g.h for g in real]))
                self.med_desc[key] = float(np.median([g.desc for g in real]))
                self.med_asc[key] = float(np.median([g.asc for g in real]))
            for g in real:
                pg = g.meta.get("page")
                if pg and g.quality > 0.7:
                    pages[pg] = pages.get(pg, 0) + 1
        self.size_f = float(np.clip(rng.normal(1.0, 0.03), 0.94, 1.06))
        # numbers inside running text are written larger than in formulas (measured on the digits
        # of his text lines against the usual height of the same digits: about a sixth)
        ratios = [g.h / self.med_h[(g.label, 0)] for g in lib.glyphs
                  if g.label.isdigit() and g.level == 0 and g.meta.get("text") and g.source == "template"
                  and (g.label, 0) in self.med_h]
        self.text_digit_scale = float(np.clip(np.median(ratios), 1.0, 1.25)) if len(ratios) >= 3 else 1.0
        names = sorted(pages)
        self.home = names[int(rng.choice(len(names), p=np.array([pages[n] for n in names]) / sum(pages.values())))] \
            if names else None

    # ---- bookkeeping -------------------------------------------------------------------
    def note(self, kind: str, what: str) -> None:
        self.report[kind][what] = self.report[kind].get(what, 0) + 1

    def _measure_script_ratio(self) -> float:
        r = []
        for (label, level), gs in self.lib.by_label.items():
            if level == 1 and label in "0123456789" and (label, 0) in self.lib.by_label:
                big = np.median([g.h for g in self.lib.by_label[(label, 0)]])
                small = np.median([g.h for g in gs])
                if big > 0:
                    r.append(small / big)
        return float(np.clip(np.median(r), 0.5, 0.8)) if r else 0.62

    # ---- glyph choice ------------------------------------------------------------------
    def _allowed(self, gs: list[Glyph]) -> list[Glyph]:
        if not self.exclude:
            return gs
        ok = [g for g in gs if not any(g.origin.startswith(p) for p in self.exclude)]
        return ok or gs

    def choose(self, gs: list[Glyph], want_h: float | None = None, want_w: float | None = None) -> Glyph:
        """Pick an instance: good quality, not used recently, near the wanted size if one is given."""
        gs = self._allowed(gs)
        if self.on_line and gs and (gs[0].label, gs[0].level) in self.med_desc:
            # Between words a symbol stands where the writer usually puts it: that is a condition, not
            # a preference.  (A comma of his that begins a quarter of a cell higher than most - written
            # after a tall formula - was "unlikely" only, and when the usual ones had just been used
            # it was taken: «читати,» with the comma up in the letters.)
            key = (gs[0].label, gs[0].level)
            tall = self.med_h.get(key, 0.0)  # (a tall mark - «;», «?» - varies more than a small one)
            # (where a size is asked for - digits in text are written larger than in formulas - how
            # high the symbol reaches is decided by that, not by where it usually ends)
            usual = [g for g in gs if abs(g.desc - self.med_desc[key]) <= max(0.12 * C, 0.15 * tall)
                     and (want_h is not None or abs(g.asc - self.med_asc[key]) <= max(0.15 * C, 0.2 * tall))]
            if len(usual) >= 3:
                gs = usual
        # (The size of a digit or letter is a PREFERENCE, below - not a condition.  For a day it
        # was one: instances outside 0.82 .. 1.3 of the usual height were no candidates, after
        # readers took a «0,4» for «0⁴».  That 4 turned out to be of full height, and the user:
        # glyphs he wrote a bit unusual belong to his writing and make a page look natural.
        # Decision 152.)
        w = np.array([max(g.quality, 0.05) ** 2 for g in gs], float)  # how well an instance fits here
        fresh = np.ones(len(gs))  # ... and how long ago it was used (no two alike next to each other)
        for i, g in enumerate(gs):
            if g.id in self.recent:
                age = len(self.recent) - 1 - list(self.recent).index(g.id)
                fresh[i] = 0.03 + 0.27 * age / 14 if age < 14 else 0.3
            if want_h is not None and g.h > 0:
                w[i] *= np.exp(-((g.h - want_h) / (0.18 * max(want_h, 1.0))) ** 2)
            if want_w is not None and g.w > 0:
                w[i] *= np.exp(-((np.log(g.w / max(want_w, 1.0))) / 0.35) ** 2)
            typical = self.med_h.get((g.label, g.level))
            if typical and want_h is None:
                w[i] *= 0.05 + np.exp(-((g.h - typical * self.size_f) / (0.15 * typical)) ** 2)
            if self.on_line and (g.label, g.level) in self.med_desc:
                # in a formula a symbol rides up and down with its neighbours; alone between words
                # that stand on the line it would float (an «x» like an exponent)
                w[i] *= 0.02 + np.exp(-((g.desc - self.med_desc[(g.label, g.level)]) / (0.07 * C)) ** 2)
            if self.home is not None and g.meta.get("page") == self.home:
                w[i] *= 2.0
        if w.max() > 0:
            # "Not used recently" chooses AMONG the instances that fit; it never makes one that
            # fits badly the best choice.  It did: of a symbol with a dozen instances all the
            # usual ones have "just been used" in a row of numbers (x 0.03), and one written half
            # as large - in a denominator, where he writes small - was taken on the main line with
            # its weight of 0.05: more often than he ever writes it there.  That, not the glyphs,
            # was what readers saw (decisions 141, 147, 152).  The freshest of the well-fitting
            # instances counts as fresh.
            fresh = np.minimum(1.0, fresh / fresh[w >= 0.5 * w.max()].max())
        w = w * fresh
        if w.sum() <= 0:
            w[:] = 1.0
        g = gs[int(self.rng.choice(len(gs), p=w / w.sum()))]
        self.recent.append(g.id)
        return g

    def stands_usual(self, gs: list[Glyph], g: Glyph) -> bool:
        """Does this instance begin and end where most of his instances of the symbol do?  (The
        measure ``choose`` has for a symbol between words.)"""
        real = [x for x in gs if x.source != "synth"] or gs
        tall = float(np.median([x.h for x in real]))
        return (abs(g.desc - float(np.median([x.desc for x in real]))) <= max(0.12 * C, 0.15 * tall)
                and abs(g.asc - float(np.median([x.asc for x in real]))) <= max(0.15 * C, 0.2 * tall))

    def of_a_pair(self, gs: list[Glyph], got: Glyph, mate: Glyph | None = None, usual: bool = False) -> Glyph:
        """``got`` - the instance just chosen for one of two brackets or bars that belong together -
        if it can stand there: like ``mate``, the one that opens the pair (``alike``), and, where
        ``usual`` is asked for, standing where he usually puts the symbol.  Else the instance
        that can and was used longest ago.

        No random number is drawn here, and an instance that can stand is never exchanged: a
        document without such a pair is written exactly as it was without this rule.  (After an
        exchange the line is as much wider or narrower as the two instances differ, and what
        follows may be broken into lines differently.)"""
        def fits(g: Glyph) -> bool:
            return (mate is None or alike(mate, g)) and (not usual or self.stands_usual(gs, g))

        if fits(got):
            return got
        ok = [g for g in self._allowed(gs) if g.source != "synth" and fits(g)]
        if not ok:
            return got
        seen = {gid: i for i, gid in enumerate(self.recent)}  # (the place of its last use)

        def off(g: Glyph) -> float:
            return max(abs(g.asc - mate.asc), abs(g.desc - mate.desc)) if mate is not None else 0.0

        best = min(ok, key=lambda g: (g.quality < 0.7, seen.get(g.id, -1), off(g), g.id))
        if self.recent and self.recent[-1] == got.id:
            self.recent.pop()  # (it was not written after all)
        self.recent.append(best.id)
        return best

    def pick(self, label: str, level: int = 0, want_h: float | None = None, want_w: float | None = None) -> Glyph:
        level = min(level, 1)
        gs = self.lib.variants(label, level)
        if gs:
            g = self.choose(gs, want_h, want_w)
            if g.source == "synth":
                self.note("synthesized", label if level == 0 else f"{label} (index size)")
            return g
        other = [g for g in self.lib.variants(label, 1 - level)]
        if other:
            # written at the other size only: redraw it smaller/larger with the same pen
            g = self.choose(other)
            s = self._script_ratio if level == 1 else 1.0 / self._script_ratio
            self.note("resized", f"{label} ({'index' if level == 1 else 'main'} size made from the "
                                 f"{'main' if level == 1 else 'index'} size)")
            out = ops.scale_keep_pen(g, s)
            out.level = level
            return out
        letter = OPERATOR_LETTER.get(label)
        if letter is not None:
            # A sum or product sign he has not written as an operator yet: his own letter Σ / Π,
            # written larger with the same pen, before anything is built from strokes.
            src = [g for g in self.lib.variants(letter, 0) if g.source != "synth"]
            if src:
                g = self.choose(src)
                out = ops.scale_keep_pen(g, OPERATOR_SCALE if level == 0 else OPERATOR_SCALE * self._script_ratio)
                out.label, out.level = label, level
                self.note("resized", f"{label} (his letter {letter}, written larger)")
                return out
        if self.synth is not None:
            made = self.synth(label, level, self.rng)
            if made is not None:
                self.note("synthesized", label if level == 0 else f"{label} (index size)")
                return made
        self.note("missing", label)
        raise MissingGlyph(label, level)

    def text_digit(self, label: str) -> Glyph:
        """A digit for running text: one that stands on the line, of the size he gives numbers in
        text.  (In his formulas digits ride up and down with what is around them and are
        smaller: «20» taken from there floated above the line like an exponent.)"""
        gs = [g for g in self._allowed(self.lib.variants(label, 0)) if g.source != "synth"]
        if not gs:
            return self.pick(label, 0)
        level = [g for g in gs if abs(g.desc) <= 0.10 * C]
        pool = level if len(level) >= 4 else gs
        typical = self.med_h.get((label, 0))
        if not typical:
            return self.choose(pool)
        want = self.text_digit_scale * typical * self.size_f
        # the size is a condition, not a preference: when the instances of the right size have just
        # been used, a much smaller one must not win instead (a tiny «3.» in front of a problem)
        sized = [g for g in pool if 0.82 * want <= g.h <= 1.25 * want]
        return self.choose(sized if len(sized) >= 3 else pool, want_h=want)

    def text_bracket(self, label: str, prev: "Box | None" = None) -> "Box":
        """A round bracket for running text: of the size and the roundness the writer gives it there,
        standing where his brackets stand in text.  (His formula pages hold brackets of every size up
        to two and a half cells, many of them nearly straight strokes: between words those read as
        a slash or a bar - «в)» came out as «в|».)  A closing bracket is fitted to the room after
        what it follows: next to a letter with a flag goes one that can stand close to it."""
        gs = [g for g in self._allowed(self.lib.variants(label, 0)) if g.source != "synth"]
        own = [g for g in gs if g.meta.get("text")]
        if not own:
            return glyph_box(self.pick(label, 0), label)
        # at least as round as his usual bracket in text (the flattest one he wrote there is nearly a
        # straight stroke: fine once inside a sentence, but as «б)», «в)» down a page it reads as a bar)
        lo = float(np.median([float(g.meta.get("bulge", 0.0)) for g in own]))
        h0, h1 = 0.85 * min(g.h for g in own), 1.12 * max(g.h for g in own)
        cands = [g for g in gs if float(g.meta.get("bulge", 0.0)) >= lo and h0 <= g.h <= h1] or own
        middle = float(np.median([(g.asc - g.desc) / 2.0 for g in own]))  # of his text brackets, above the line

        def box_of(g: Glyph) -> Box:
            box = glyph_box(g, label)
            if g.meta.get("text"):
                return box
            # a bracket taken from a formula stood where that formula needed it
            dy = float(np.clip((g.asc - g.desc) / 2.0 - middle, -0.35 * C, 0.35 * C))
            return box.shifted(0.0, dy) if abs(dy) > 1.0 else box

        boxes = {id(g): box_of(g) for g in cands}
        if prev is not None and prev.inks and label == "rparen" and len(cands) > 1:
            at = [clear_offset(prev, boxes[id(g)], clear=0.0) for g in cands]
            at = [prev.w if x is None else x for x in at]
            near = min(at) + 0.12 * C
            cands = [g for g, x in zip(cands, at) if x <= near]
        g = self.choose(cands, want_h=float(np.median([g.h for g in own])) * self.size_f)
        return boxes[id(g)]

    def available(self, label: str) -> bool:
        return self.lib.has(label) or (self.synth is not None and self.synth(label, 0, None) is not None)

    # ---- measured habits ---------------------------------------------------------------
    def _draw(self, values: list[float], q: float | None = None, default: float = 0.0) -> float:
        if not values:
            return default
        v = np.sort(np.asarray(values, float))
        if q is None:
            q = float(self.rng.uniform(0.2, 0.8))
        return float(np.quantile(v, float(np.clip(q, 0.12, 0.88))))

    def gap(self, a: tuple[str, str], b: tuple[str, str], level: int = 0) -> float:
        """Gap in pixels between the ink of two neighbours in a row."""
        gaps = self.st.get("gaps", {})
        # (a decimal comma has its own measurements: see build.collect_stats)
        a = ("decimal", a[1]) if a[1] == "dec" else a
        b = ("decimal", b[1]) if b[1] == "dec" else b
        q = float(np.clip(self.tight + self.rng.normal(0, 0.16), 0.1, 0.9))
        for lvl in (("s", "m") if level else ("m", "s")):
            v = gaps.get(f"{lvl}:={a[0]}>{b[0]}")
            if v and len(v) >= 5:
                return self._draw(v, q) * C * (1.0 if lvl == ("s" if level else "m") else (0.7 if level else 1.4))
            v = gaps.get(f"{lvl}:{a[1]}>{b[1]}")
            if v and len(v) >= 5:
                # a class mixes many pairs of shapes: its extremes belong to particular pairs
                qc = float(np.clip(q, 0.22, 0.62))
                return self._draw(v, qc) * C * (1.0 if lvl == ("s" if level else "m") else (0.7 if level else 1.4))
        for key in ((a[1], b[1]), (a[1], "*"), ("*", b[1]), ("*", "*")):
            if key in DEFAULT_GAP:
                base = DEFAULT_GAP[key]
                break
        base *= float(np.exp(self.rng.normal(0, 0.18)))
        # A pair the writer wrote only once or a few times: what he did there counts for more than
        # a guess by class (he tucks a closing bracket under the mark before it: «!)» at -0.35
        # cell, a word and «)» at -0.2, where the guess says +0.06).  One instance is not yet a
        # habit, so it is taken part of the way and never far from the guess; the ink profiles
        # keep the two symbols from running into each other whatever the gap.
        few = gaps.get(f"{'s' if level else 'm'}:={a[0]}>{b[0]}")
        if few:
            own = float(np.clip(np.median(few), base - 0.35, base + 0.35))
            w = (0.6, 0.75, 0.85, 0.9)[min(len(few), 4) - 1]
            base = (1.0 - w) * base + w * own
            return base * C
        return base * C * (0.7 if level else 1.0)

    def measured(self, a: tuple[str, str], b: tuple[str, str]) -> bool:
        """Does the library hold enough gaps of this pair, or of its two classes, for ``gap`` to
        draw from them (and not to guess)?"""
        gaps = self.st.get("gaps", {})
        return any(len(gaps.get(key) or ()) >= 5
                   for lvl in ("m", "s") for key in (f"{lvl}:={a[0]}>{b[0]}", f"{lvl}:{a[1]}>{b[1]}"))

    def space(self, a: tuple[str, str], b: tuple[str, str]) -> float:
        """The room in pixels that a typed space leaves between two things in a line of text
        (before the limits of the line).  The writer's own habit where the library holds it; a
        library without measured word spaces gets the usual ones (``WORD_SPACE``)."""
        word = ("word", "word")
        if self.measured(word, word) or self.measured(a, b):
            return self.gap(a, b, 0)  # (a library with measured word spaces: the call of before, nothing else)
        self.usual_spaces += 1
        q = float(np.clip(self.tight + self.rng.normal(0, 0.16), 0.1, 0.9))
        return float(np.interp(q, [p for p, _ in WORD_SPACE], [v for _, v in WORD_SPACE])) * C

    def wide(self, gap: float) -> float:
        """A typed space as wide as this render was asked for ("Word spacing"): its limits grow
        and shrink with it.  Ink that stands closer than touching (a negative gap) is left alone."""
        if self.word_space == 1.0 or gap <= 0:
            return gap
        return gap * self.word_space

    def _records(self, name: str, **match) -> list[dict]:
        return [r for r in self.st.get(name, []) if all(r.get(k) == v for k, v in match.items())]

    def _robust(self, recs: list[dict], key: str, default: float) -> float:
        vals = [r[key] for r in recs if r.get(key) is not None]
        if len(vals) < 4:
            return default * float(np.exp(self.rng.normal(0, 0.1))) if default > 0 else default + float(self.rng.normal(0, 0.03))
        med = float(np.median(vals))
        mad = float(np.median(np.abs(np.asarray(vals) - med))) + 1e-6
        v = vals[int(self.rng.integers(len(vals)))]
        return float(np.clip(v, med - 1.3 * mad, med + 1.3 * mad))

    def script_geom(self, kind: str, base_label: str = "", top: float | None = None) -> tuple[float, float]:
        """(gap after the base, raise of the script baseline above the base baseline) in pixels.

        Indices of letters hang just below the line; limits at an evaluation bar or a closing
        bracket sit at its foot and head: the two are measured separately.

        ``top``: how far what the script belongs to reaches above the line.  An exponent after a
        closing bracket or a bar is placed by it: he writes its foot a quarter of a cell to a
        cell under the top of the bracket, half a cell as a rule - after a low bracket low, after
        a tall one high (his 20 exponents after a «)»: the foot 0.4 to 1.4 cells above the line,
        but 0.2 to 1.0 under the top).  Taken as a height above the line alone, an exponent after
        an ordinary bracket could get the height he gives one after a tall bracket, and stood a
        row up, its foot at the top of the bracket («(1 - p)ⁿ»)."""
        bars = ("vert", "rbrack", "rparen", "rbrace", "evalbar")
        at_bar = base_label in bars
        recs = [r for r in self._records("scripts", kind=kind) if (r.get("base") in bars) == at_bar]
        same = [r for r in recs if r.get("base") == base_label]
        if len(same) >= 6:
            recs = same
        dx = self._robust(recs, "dx", 0.03) * C
        if kind == "sup" and at_bar and top is not None:
            under = [dict(v=r["base_h"] - r["raise_"]) for r in recs
                     if r.get("base_h") is not None and r.get("raise_") is not None]
            if len(under) >= 4:
                return dx, top - self._robust(under, "v", 0.5) * C
        rise = self._robust(recs, "raise_", (0.9 if at_bar else 0.6) if kind == "sup" else (-0.7 if at_bar else -0.22)) * C
        return dx, rise

    def frac_geom(self) -> dict:
        recs = self._records("fracs")
        return dict(left=max(0.02, self._robust(recs, "left", 0.15)) * C, right=max(0.02, self._robust(recs, "right", 0.2)) * C,
                    num_gap=max(0.05, self._robust(recs, "num_gap", 0.13)) * C,
                    den_gap=max(0.06, self._robust(recs, "den_gap", 0.16)) * C,
                    axis=self._robust([r for r in recs if r.get("main")], "axis", 0.42) * C,
                    num_off=self._robust(recs, "num_off", 0.0) * C, den_off=self._robust(recs, "den_off", 0.0) * C)

    def limit_geom(self, op: str, part: str) -> dict:
        recs = self._records("limits", op=op, part=part) or self._records("limits", part=part)
        if part == "lo":
            # (``centre``: the middle of the limit right of the middle of the sign.  His integral
            # signs lean - 0.5 to 1.0 cell wide - and the lower limit stands beside the FOOT: measured
            # from the right edge of the sign it slid under the foot of a narrow one.)
            # (``rel``: the top of the limit above the FOOT of the sign - his signs are 1.4 to 2 cells
            # tall, and a limit placed by its height over the line hung under a short sign)
            rel = [dict(v=r["top"] - r["op_bottom"]) for r in recs if r.get("op_bottom") is not None]
            return dict(dx=self._robust(recs, "dx", -0.25) * C, edge=self._robust(recs, "top", -0.25) * C,
                        centre=self._robust([r for r in recs if r.get("dxc") is not None], "dxc", 0.15) * C,
                        rel=self._robust(rel, "v", 0.2) * C if len(rel) >= 4 else None)
        # (... and the bottom of the upper limit below the TOP of the sign: beside its head, not over it)
        rel = [dict(v=r["bottom"] - r["op_top"]) for r in recs if r.get("op_top") is not None]
        return dict(dx=self._robust(recs, "dx", 0.0) * C, edge=self._robust(recs, "bottom", 1.05) * C,
                    rel=self._robust(rel, "v", -0.6) * C if len(rel) >= 4 else None)

    def radical_geom(self) -> dict:
        recs = self._records("radicals")
        return dict(lead=max(0.25, self._robust(recs, "lead", 0.45)) * C, over=self._robust(recs, "over", 0.1) * C,
                    above=float(np.clip(self._robust(recs, "above", 0.18), 0.06, 0.24)) * C,
                    below=self._robust(recs, "below", 0.05) * C)

    def new_line(self) -> None:
        """Slow drift between lines: how tightly and how large things are written."""
        self.tight = float(np.clip(0.5 + 0.6 * (self.tight - 0.5) + self.rng.normal(0, 0.1), 0.25, 0.75))
        self.size_f = float(np.clip(1.0 + 0.7 * (self.size_f - 1.0) + self.rng.normal(0, 0.02), 0.93, 1.07))


# --------------------------------------------------------------------------------------
# formulas
# --------------------------------------------------------------------------------------

def _is_unary(prev_cls: str | None) -> bool:
    return prev_cls is None or prev_cls in ("bin", "un", "rel", "open", "punct", "pin", "op")


@dataclass
class Atom:
    """One unbreakable piece of a row, with the space in front of it already decided."""

    box: Box | None  # None while a bracket waits for the height of what it encloses
    gap: float = 0.0  # space before this atom (ignored at the start of a line)
    brk: str | None = None  # a line may be broken AFTER this atom: "space" | "op" (operator is repeated)
    deferred: tuple | None = None  # (label, "open" | "close", group id)
    first: tuple[str, str] = ("", "ord")
    last: tuple[str, str] = ("", "ord")
    tight_after: bool = False
    level: int = 0
    shrink: float = 1.0  # on the first atom of a line: write the whole line this much smaller
    rep: bool = False  # an operator written again at the start of a continuation line
    under: int | None = None  # part of an underlined stretch (its number): the stroke is drawn per line

    @property
    def w(self) -> float:
        return self.box.w if self.box is not None else 0.3 * C


def _breakable(row: mp.Row) -> bool:
    return bool(top_level_breaks(row))


def row_atoms(hand: Hand, nodes: list, level: int, flatten: bool = False, mark_breaks: bool = False,
              _gid: list | None = None, inside: bool = False) -> list[Atom]:
    """Lay out the nodes of a row as atoms.  With ``flatten`` plain brackets whose content can be
    broken are opened up (so that a long formula may be broken inside them)."""
    gid = _gid if _gid is not None else [0]
    atoms: list[Atom] = []
    pending = 0.0
    prev: Atom | None = None
    prev_cls: str | None = None

    def push(atom: Atom) -> None:
        nonlocal prev, pending, prev_cls
        if prev is not None:
            g = hand.gap(prev.last, atom.first, level)
            if prev.tight_after:
                g *= 0.55
            atom.gap = g + pending
        else:
            atom.gap = pending
        pending = 0.0
        atoms.append(atom)
        prev = atom
        prev_cls = atom.last[1]

    count = len([n for n in nodes if not isinstance(n, mp.Space)])
    seen = 0
    moduli = bar_pairs(nodes) if hand.lib.variants("vert", min(level, 1)) else {}
    bars: dict[int, Glyph] = {}
    for idx, n in enumerate(nodes):
        if isinstance(n, mp.Space):
            pending += {"thin": 0.12, "med": 0.25, "quad": 0.9, "qquad": 1.6, "neg": -0.05}[n.kind] * C
            continue
        seen += 1
        if flatten and isinstance(n, mp.Delim) and n.left and n.right and _breakable(n.body):
            gid[0] += 1
            k = gid[0]
            push(Atom(None, deferred=(n.left, "open", k), first=(n.left, "open"), last=(n.left, "open"), level=level))
            inner = row_atoms(hand, n.body.items, level, False, mark_breaks, gid, inside=True)
            for j, at in enumerate(inner):
                if j == 0:
                    at.gap = hand.gap((n.left, "open"), at.first, level)
                    atoms.append(at)
                    prev, prev_cls = at, at.last[1]
                else:
                    atoms.append(at)
                    prev, prev_cls = at, at.last[1]
            push(Atom(None, deferred=(n.right, "close", k), first=(n.right, "close"), last=(n.right, "close"),
                      level=level))
            continue
        if isinstance(n, mp.Sym) and n.tall and n.label in ("lparen", "rparen", "lbrack", "rbrack", "lbrace",
                                                            "rbrace", "vert"):
            gid[0] += 1
            side = "open" if n.label in ("lparen", "lbrack", "lbrace") else "close"
            cls = "open" if side == "open" else "close"
            push(Atom(None, deferred=(n.label, side, -gid[0]), first=(n.label, cls), last=(n.label, cls), level=level))
            continue
        if idx in moduli:
            b, bars[idx] = modulus_bar(hand, n, level, bars.get(moduli[idx]))
        else:
            b = node_box(hand, n, level)
        if b is None:
            continue
        if b.tall:
            for k in b.inks:
                k.hard = True
        first, last = b.first, b.last
        if first[1] == "bin" and first == last and _is_unary(prev_cls):
            first = last = (first[0], "un")
        if inside and first == last and first[1] == "punct":
            first = last = (first[0], "pin")  # a comma or semicolon between the items of a bracket
        at = Atom(b, first=first, last=last, tight_after=b.tight_after, level=level)
        if mark_breaks and isinstance(n, mp.Sym) and seen < count:
            if last[1] == "rel" or (last[1] == "bin" and n.label in ("plus", "minus")):
                at.brk = "op"
            elif n.label in ("comma", "semicolon") and not n.decimal:
                at.brk = "space"
        push(at)
    return atoms


def resolve_brackets(hand: Hand, atoms: list[Atom]) -> None:
    """Give every waiting bracket a glyph sized to what it encloses among the given atoms."""
    for i, at in enumerate(atoms):
        if at.box is not None or at.deferred is None:
            continue
        label, side, k = at.deferred
        def partner(rng, want: str):
            if k <= 0:  # a lone tall bracket (\Big| ...): sized by everything on its side of the line
                return None
            return next((j for j in rng if atoms[j].deferred is not None and atoms[j].deferred[1] == want
                         and atoms[j].deferred[2] == k), None)

        if side == "open":
            j = partner(range(i + 1, len(atoms)), "close")
            span = atoms[i + 1: j if j is not None else len(atoms)]
        else:
            j = partner(range(i - 1, -1, -1), "open")
            span = atoms[(j + 1) if j is not None else 0: i]
        boxes = [a.box for a in span if a.box is not None]
        asc = max([b.asc for b in boxes], default=0.0)
        desc = max([b.desc for b in boxes], default=0.0)
        plain = not any(b.tall for b in boxes)
        # (the bracket that opened this pair, if it is among these atoms: it was given its glyph
        # a moment ago, and the one that closes is to be like it)
        opened = atoms[j].box.inks[0].g if side == "close" and j is not None and atoms[j].box is not None \
            and len(atoms[j].box.inks) == 1 else None
        g, dy = bracket_glyph(hand, label, at.level, 0.0 if plain else asc + 0.03 * C, 0.0 if plain else desc,
                              mate=opened, paired=plain and j is not None)
        box = glyph_box(g, label)
        if dy:
            box = box.shifted(0.0, dy)
        at.box = box


ROW = 4  # px: vertical resolution of ink profiles
_Y0, _Y1 = -4.0, 3.5  # cells above/below the baseline covered by a profile
_NROW = int((_Y1 - _Y0) * PPC / ROW)
_PROFILES: dict[int, tuple] = {}


def _glyph_profile(g: Glyph):
    """Per raster row of a glyph: (rows with ink, leftmost ink column, rightmost ink column)."""
    key = id(g.a)
    hit = _PROFILES.get(key)
    if hit is not None and hit[0] is g.a:
        return hit[1]
    ink = g.a > 0.3
    rows = np.where(ink.any(1))[0]
    if len(rows):
        left = ink[rows].argmax(1)
        right = ink.shape[1] - 1 - ink[rows][:, ::-1].argmax(1)
    else:
        left = right = np.zeros(0, int)
    prof = (rows, left, right)
    if len(_PROFILES) > 6000:
        _PROFILES.clear()
    _PROFILES[key] = (g.a, prof)
    return prof


def box_profiles(box: Box) -> tuple[np.ndarray, np.ndarray]:
    """(leftmost, rightmost) ink x of a box per row bin, in box coordinates (inf / -inf where empty)."""
    left = np.full(_NROW, np.inf)
    right = np.full(_NROW, -np.inf)
    for k in box.inks:
        rows, lc, rc = _glyph_profile(k.g)
        if not len(rows):
            continue
        b = ((k.y + (rows - k.g.oy) - _Y0 * PPC) / ROW).astype(int)
        ok = (b >= 0) & (b < _NROW)
        np.minimum.at(left, b[ok], k.x + (lc[ok] - k.g.ox))
        np.maximum.at(right, b[ok], k.x + (rc[ok] - k.g.ox))
    return left, right


def _dilate(a: np.ndarray, fn, n: int = 2) -> np.ndarray:
    out = a.copy()
    for d in range(1, n + 1):
        out[d:] = fn(out[d:], a[:-d])
        out[:-d] = fn(out[:-d], a[d:])
    return out


def clear_offset(a: Box, b: Box, dy: float = 0.0, clear: float = 0.04 * C) -> float | None:
    """Smallest x at which box ``b`` (shifted down by ``dy``) stays clear of the ink of ``a``.
    None if the two never share a row (then any x is free of collisions)."""
    _, a_right = box_profiles(a)
    b_left, _ = box_profiles(b)
    shift = int(round(dy / ROW))
    moved = np.full(_NROW, np.inf)
    if shift >= 0:
        moved[shift:] = b_left[: _NROW - shift]
    else:
        moved[:shift] = b_left[-shift:]
    moved = _dilate(moved, np.minimum, 1)
    both = np.isfinite(a_right) & np.isfinite(moved)
    if not both.any():
        return None
    return float(np.max(a_right[both] - moved[both])) + clear


SEATED = {"minus", "plus", "cdot", "times", "eq", "ne", "approx", "le", "ge", "lt", "gt", "pm"}
SIGN_HIGH = 0.66  # of the height of the lower symbol beside it: no higher stands the middle of a sign
DOT_LOW = 0.25  # ... and no lower the middle of a multiplication dot


def seat_signs(atoms: list[Atom]) -> None:
    """A sign of an operation stands within the height of what it stands between.

    His signs do not all stand at one height: a minus may be written 0.2 cell higher than most
    (page A6, «(n - k)!»), and such instances are his writing and stay in the library (decision
    152).  But where a sign stands is read against its neighbours.  That minus between a small
    «x» and a small «1» lay at their top edge: «y = x⁻1» for «y = x - 1» - another expression.
    A multiplication dot at the foot of two digits is a decimal point («4.5» for «4 · 5»).  So the
    glyph is kept and its HEIGHT follows its place: the middle of the sign no higher than
    SIGN_HIGH of the lower of the two symbols beside it, a dot no lower than DOT_LOW of it.
    Signs beside a fraction (they stand at its bar) are not touched."""
    for i, at in enumerate(atoms):
        b = at.box
        if b is None or b.tall or len(b.inks) != 1 or at.first != at.last or at.first[0] not in SEATED:
            continue
        tops = [atoms[j].box.asc for j in (i - 1, i + 1)
                if 0 <= j < len(atoms) and atoms[j].box is not None and not atoms[j].box.tall
                and atoms[j].box.inks and atoms[j].first[0] not in SEATED and atoms[j].box.asc > 0.3 * C]
        if not tops:
            continue
        k = b.inks[0]
        rows = _glyph_profile(k.g)[0]
        if not len(rows):
            continue
        mid = -(k.y + 0.5 * (float(rows.min()) + float(rows.max()) + 1.0) - k.g.oy)  # above the baseline
        low = min(tops)
        dy = 0.0
        if mid > SIGN_HIGH * low:
            dy = mid - SIGN_HIGH * low  # down
        elif at.first[0] == "cdot" and mid < DOT_LOW * low:
            dy = mid - DOT_LOW * low  # up
        if abs(dy) >= 1.0:
            at.box = b.shifted(0.0, dy)


def assemble(hand: Hand, atoms: list[Atom]) -> Box:
    """Atoms of one line -> a box.  The gap of the first atom is ignored.

    Gaps are sampled from the writer's measured spacing; on top of that the ink of a symbol is
    never allowed to run into the ink before it (the measured gaps are between bounding boxes and
    belong to particular pairs of shapes)."""
    resolve_brackets(hand, atoms)
    seat_signs(atoms)
    out = Box()
    x = 0.0
    line_right = np.full(_NROW, -np.inf)
    runs: list[list] = []  # underlined stretches of this line: [number, x from, x to, depth, last atom]
    for i, at in enumerate(atoms):
        left, right = box_profiles(at.box)
        if i:
            x += at.gap
            both = np.isfinite(line_right) & np.isfinite(_dilate(left, np.minimum))
            if both.any():
                clear = (0.05 if at.level == 0 else 0.035) * C * float(np.exp(hand.rng.normal(0, 0.25)))
                touch = hand.rng.random() < 0.12  # now and then two symbols just touch ...
                pa, pb = atoms[i - 1].last, at.first
                if _is_letter(pa) and _is_letter(pb):
                    # ... but not two letters: «Mξ» with the «ξ» run into the «M» is one odd letter;
                    # he leaves a little room there (as in the «Dξ» beside it)
                    clear = max(clear, 0.07 * C)
                elif pb[1] in ("punct", "pin", "dec") or pa[1] in ("punct", "pin", "dec"):
                    # ... nor a comma, a full stop, a colon and what stands beside it: a comma that
                    # touches the tail of the «у» before it IS that tail to the reader («на першому
                    # третьому» - the comma was there and could not be seen)
                    clear = max(clear, 0.06 * C)
                elif (pa[0].isdigit() or pa[1] == "word") and (pb[0].isdigit() or pb[1] == "word"):
                    # ... nor two digits («0492» for «0,492» is another number; with 0.05 cell the
                    # unrest of the pen still wrote a 4 over the end of a 2: «0,224» read «0,24»)
                    clear = max(clear, 0.08 * C)
                elif touch:
                    clear = float(hand.rng.uniform(-0.012, 0.01)) * C
                if atoms[i - 1].box is not None and atoms[i - 1].box.tall and not at.box.tall and pb[1] in ("ord", "let"):
                    # a letter after a fraction stands beside it, clear of the end of its bar - under
                    # the end of the bar it reads as part of the denominator («1/4 π» as «1/(4π)»)
                    x = max(x, float(np.max(line_right[np.isfinite(line_right)])) + 0.12 * C)
                need = float(np.max(line_right[both] - _dilate(left, np.minimum)[both])) + clear
                x = max(x, need)
        line_right = np.maximum(line_right, _dilate(right, np.maximum) + x)
        out.add(at.box, x)
        if at.under is not None:
            # how deep the stroke lies: under the fractions of the stretch, but THROUGH the tails of
            # its letters, as he draws it (page A8: the «д» of «Відповідь» crosses the stroke).
            # Under the tails it lay 1.3 cells deep - in the digits of the next row, which then
            # read as crossed out.
            depth = at.box.desc if at.box.tall else min(at.box.desc, 0.2 * C)
            if runs and runs[-1][0] == at.under and runs[-1][4] == i - 1:
                runs[-1][2], runs[-1][3], runs[-1][4] = x + at.box.w, max(runs[-1][3], depth), i
            else:
                runs.append([at.under, x, x + at.box.w, depth, i])
        x += at.box.w
    for _, xa, xb, desc, _ in runs:
        # the stroke under an underlined stretch of this line, drawn in one go
        bar = bar_glyph(hand, (xb - xa) + 0.15 * C, 0)
        centre = (bar.desc - bar.asc) / 2.0
        out.add(glyph_box(bar, "underline"), xa - 0.06 * C, max(desc, 0.2 * C) + 0.16 * C - centre)
        out.inks[-1].soft = True
    if atoms:
        out.first, out.last = atoms[0].first, atoms[-1].last
        out.tight_after = atoms[-1].tight_after
    out.w = max(out.w, x)
    return out


def _is_letter(end: tuple[str, str]) -> bool:
    """Is this end of an atom a Latin or Greek letter (not a digit, a sign or a bracket)?"""
    label, cls = end
    return cls == "ord" and bool(label) and not label.isdigit() and (len(label) == 1 or label.lower() in GREEK)


def shrink_box(box: Box, s: float) -> Box:
    """The same line written a little smaller (what a writer does to get a line onto the page)."""
    if abs(s - 1.0) < 1e-3:
        return box
    for k in box.inks:
        k.x *= s
        k.y *= s
        k.sx *= s
        k.sy *= s
    box.w *= s
    box.asc *= s
    box.desc *= s
    return box


def atoms_width(atoms: list[Atom]) -> float:
    return sum(at.w for at in atoms) + sum(at.gap for at in atoms[1:])


def row_box(hand: Hand, nodes: list, level: int, inside: bool = False) -> Box:
    """A horizontal run of nodes (``inside``: the content of a pair of brackets)."""
    return assemble(hand, row_atoms(hand, nodes, level, inside=inside))


def symbol_box(hand: Hand, label: str, level: int, decimal: bool = False) -> Box:
    g = hand.pick(label, level)
    return glyph_box(g, label, "dec" if decimal else None)


def fn_box(hand: Hand, name: str, level: int) -> Box:
    label = "fn:" + name
    if hand.lib.variants(label, min(level, 1)):
        return glyph_box(hand.pick(label, level), label, "op")
    out = Box()
    x = 0.0
    for i, ch in enumerate(name):
        g = hand.pick(ch, level)
        if i:
            x += 0.6 * hand.gap((name[i - 1], "let"), (ch, "let"), level)
        out.add(glyph_box(g, ch), x)
        x += g.w
    out.first = out.last = (label, "op")
    hand.note("assembled", f"function name {name}")
    return out


def modulus_bar(hand: Hand, n, level: int, mate: Glyph | None) -> tuple[Box, Glyph]:
    """One of the two bars of a modulus written with plain bars (``mate``: the bar that opened it,
    for the one that closes): chosen as any symbol is, then held to what a pair of his is
    (``Hand.of_a_pair``).  The closing bar may carry an exponent."""
    g = hand.pick("vert", level)
    g = hand.of_a_pair(hand.lib.variants("vert", min(level, 1)), g, mate, usual=True)
    box = glyph_box(g, "vert")
    if isinstance(n, mp.Script):
        box = script_box(hand, n, level, base=box)
    return box, g


def script_box(hand: Hand, n: mp.Script, level: int, base: Box | None = None) -> Box:
    """A symbol with its exponent, index and primes (``base``: its box, when it is made already)."""
    if base is None:
        base = node_box(hand, n.base, level) if n.base is not None else Box()
    out = Box(first=base.first, last=base.last)
    out.add(base, 0.0)
    x = base.w
    for _ in range(n.primes):
        g = hand.pick("prime", 0)
        # the foot of a prime is a little below the top of its letter, whatever the letter's height
        foot = max(0.42 * C, base.asc - (0.22 + float(hand.rng.normal(0, 0.05))) * C)
        out.add(glyph_box(g, "prime"), x + 0.02 * C, -foot - g.desc)
        x += 0.02 * C + g.w
    right = x
    for kind, part in (("sup", n.sup), ("sub", n.sub)):
        if part is None:
            continue
        sb = row_box(hand, part.items, level + 1)
        # (at full size an exponent after a bracket is placed by the top of the bracket; inside an
        # index or an exponent everything is small-scale and its rise is halved below, as it was)
        dx, rise = hand.script_geom(kind, base.last[0], top=base.asc if level == 0 else None)
        bars = [k for k in sb.inks if k.g.label == "fracbar"] if kind == "sup" else []
        if bars:
            # A fraction as an exponent: he writes its BAR level with the top of the letter, the
            # denominator ending just above the line (page F2: `e^{-(x-a)^2 / 2 sigma^2}`).  Set like
            # an ordinary exponent - its lowest ink a third of a cell above the line - it stood
            # half a cell higher, up in the line above.
            bar = max(bars, key=lambda k: k.g.w * k.sx)
            bar_y = bar.y + 0.5 * (bar.g.desc - bar.g.asc) * bar.sy  # (below the exponent's baseline: positive)
            rise = max(base.asc + bar_y, 0.1 * C + sb.desc)
        elif kind == "sup":
            if level >= 1:
                # an exponent inside an index, a limit or a small fraction is written small-scale:
                # three quarters as large and rising about half as far (the «2» of the sigma squared
                # in the denominator of an exponent, page F2: a third of a cell tall, its foot a
                # quarter of a cell above the sigma's).  At full size and rise such a denominator
                # was half a cell taller, and the whole exponent stood up in the line above.
                sb = shrink_box(sb, 0.75)
                rise *= 0.55
            # the top of an exponent is never far below the top of what it belongs to
            rise = max(rise, base.asc - 0.12 * C - sb.asc)
            rise = max(rise, (0.3 if level == 0 else 0.15) * C + sb.desc)
        else:
            rise = min(rise, -(base.desc - 0.25 * C) - 0.3 * sb.asc)
            rise = min(rise, -0.12 * C)
        xs = x + dx
        need = clear_offset(out, sb, -rise, 0.035 * C)
        if need is not None:
            xs = max(xs, need)
        out.add(sb, xs, -rise)
        right = max(right, xs + sb.w)
    out.w = right
    out.tall = base.tall
    out.tight_after = (n.sup is not None or n.sub is not None)
    return out


def bigop_box(hand: Hand, n: mp.BigOp, level: int) -> Box:
    label = n.label
    if label.startswith("fn:"):
        op = fn_box(hand, label[3:], level)
        out = Box(first=op.first, last=op.last)
        w = op.w
        lo = row_box(hand, n.sub.items, level + 1) if n.sub is not None else None
        if lo is not None:
            w = max(w, lo.w)
            out.add(lo, (w - lo.w) / 2, 0.22 * C + lo.asc)
        out.add(op, (w - op.w) / 2)
        if n.sup is not None:
            hi = row_box(hand, n.sup.items, level + 1)
            out.add(hi, (w - hi.w) / 2, -(op.asc + 0.1 * C + hi.desc))
        out.w = w
        out.tall = lo is not None or n.sup is not None
        return out
    op = symbol_box(hand, label, level)
    out = Box(first=(label, "op"), last=(label, "op"))
    out.add(op, 0.0)
    right = op.w
    integral = label in ("int", "iint", "iiint", "oint")
    for part, rowp in (("lo", n.sub), ("hi", n.sup)):
        if rowp is None:
            continue
        lim = row_box(hand, rowp.items, level + 1)
        if integral:
            geo = hand.limit_geom(label, part)
            x = op.w + geo["dx"]
            # where the INK of the limit begins and ends (a symbol that was written as a limit keeps
            # its place above or below its own line: the box of the row says less than its ink)
            ink_top = min((k.y - k.g.asc * k.sy for k in lim.inks), default=-lim.asc)
            ink_bot = max((k.y + k.g.desc * k.sy for k in lim.inks), default=lim.desc)
            if part == "lo":
                x = 0.5 * op.w + geo["centre"] - 0.5 * lim.w
                y = -geo["edge"] - ink_top  # geo.edge: top of the limit above the baseline (negative = below)
                if geo.get("rel") is not None:
                    y = op.desc - geo["rel"] - ink_top
                y = max(y, op.desc - 0.15 * C)
            else:
                y = -geo["edge"] - ink_bot
                if geo.get("rel") is not None:
                    y = -(op.asc + geo["rel"]) - ink_bot
                y = min(y, -(op.asc - 0.35 * C))
            need = clear_offset(op, lim, y, 0.035 * C)
            if need is not None:
                x = max(x, need)
            out.add(lim, x, y)
            right = max(right, x + lim.w)
        else:
            x = (op.w - lim.w) / 2
            y = (op.desc + 0.12 * C + lim.asc) if part == "lo" else -(op.asc + 0.1 * C + lim.desc)
            if x < 0:
                out = out.shifted(-x)
                right -= x
                x = 0.0
            out.add(lim, x, y)
            right = max(right, x + lim.w)
    # what follows an integral is written right after the sign, between its limits: the limits
    # do not push it away (the ink profiles keep it from running into them)
    out.w = (op.w + min(0.4 * C, right - op.w)) if integral else right
    out.first = out.last = (label, "op")
    out.tall = True
    out.tight_after = integral and (n.sub is not None or n.sup is not None)
    return out


def bar_glyph(hand: Hand, length: float, level: int = 0) -> Glyph:
    """A real fraction bar (or, failing that, a minus) brought to the wanted length along itself."""
    for label in ("fracbar", "minus"):
        gs = hand.lib.variants(label, min(level, 1)) or hand.lib.variants(label, 0)
        if gs:
            g = hand.choose(gs, want_w=length)
            if abs(g.w - length) > 2:
                if abs(np.log(length / max(g.w, 1))) > 0.2:
                    hand.note("stretched", "fraction bar")
                g = ops.stretch_along_x(g, length, 0.08, 0.08)
            return g
    return hand.pick("fracbar", level)


def frac_box(hand: Hand, n: mp.Frac, level: int) -> Box:
    num = row_box(hand, n.num.items, level)
    den = row_box(hand, n.den.items, level)
    geo = hand.frac_geom()
    content = max(num.w, den.w, 0.3 * C)
    length = content + geo["left"] + geo["right"]
    bar = bar_glyph(hand, length, level)
    axis = geo["axis"] if level == 0 else 0.7 * geo["axis"]
    centre = (bar.desc - bar.asc) / 2.0  # ink centre of the bar relative to its own baseline
    out = Box(first=("fracbar", "ord"), last=("fracbar", "ord"))
    out.add(glyph_box(bar, "fracbar"), 0.0, -axis - centre)
    slack_n, slack_d = content - num.w, content - den.w
    xn = geo["left"] + np.clip(slack_n / 2 + geo["num_off"], 0, max(slack_n, 0))
    xd = geo["left"] + np.clip(slack_d / 2 + geo["den_off"], 0, max(slack_d, 0))
    # (by where the ink of the numerator really ends: the comma of a decimal number hangs under the
    # line of its digits, and counted by the digits it was written through the bar - «1,460» over 4
    # read as 1460 over «,4»)
    num_bot = max([num.desc] + [k.y + k.g.desc * k.sy + (0.14 * C if k.g.label == "comma" else 0.0) for k in num.inks])
    den_top = max([den.asc] + [-(k.y - k.g.asc * k.sy) for k in den.inks])
    out.add(num, float(xn), -axis - geo["num_gap"] - num_bot)
    out.add(den, float(xd), -axis + geo["den_gap"] + den_top)
    out.w = float(bar.w)
    out.tall = True
    return out


def sqrt_box(hand: Hand, n: mp.Sqrt, level: int) -> Box:
    body = row_box(hand, n.body.items, level)
    geo = hand.radical_geom()
    want_w = geo["lead"] + body.w + max(geo["over"], 0.05 * C)
    want_h = max(body.asc, 0.8 * C) + geo["above"] + max(body.desc, 0.0) + max(geo["below"], 0.0)
    gs = hand.lib.variants("radical", 0)
    if not gs:
        g = hand.pick("radical", level)
    else:
        g = hand.choose(gs, want_h=want_h, want_w=want_w)
    lead_frac = float(np.clip(geo["lead"] / max(g.w, 1), 0.1, 0.6))
    if abs(g.h - want_h) > 0.12 * want_h:
        g = ops.stretch_along_y(g, want_h, keep=0.2)
        hand.note("stretched", "root sign")
    if abs(g.w - want_w) > 3:
        g = ops.stretch_along_x(g, want_w, keep_left=lead_frac * g.w / max(g.w, 1), keep_right=0.03)
    out = Box(first=("radical", "ord"), last=body.last)
    # the sign's top goes just above the content, its foot near the baseline
    top = max(body.asc, 0.8 * C) + geo["above"]
    out.add(glyph_box(g, "radical"), 0.0, -(top - g.asc))
    out.add(body, geo["lead"], 0.0)
    if n.index is not None:
        idx = row_box(hand, n.index.items, level + 1)
        out2 = Box(first=out.first, last=out.last)
        shift = max(0.0, idx.w - 0.25 * C)
        out2.add(out, shift)
        out2.add(idx, 0.0, -(0.55 * top))
        out = out2
    out.w = max(out.w, float(g.w))
    return out


# The two brackets of a pair are written one after the other and come out alike.  Of his own pairs
# - an opening bracket and the closing one after it in the same row, 138 of them on the pages of
# symbols and the sample pages - nine in ten differ by less than a third of a cell in how far they
# reach up, and in how far down; so do the two bars of his moduli.  Chosen each for itself, an
# opening bracket of 1.2 cells that stood on the line got a closing one he had written around a
# raised term, reaching 1.6 cells up, and the exponent after it stood a cell above the line
# («(1 - p)ⁿ»); a modulus began with the short bar of a «P(A|H)» in a numerator and ended with
# the long one of an "evaluated at": «|0,17 - 0,18|» read «10,17 - 0,18|».
PAIR = 0.35 * C


def alike(a: Glyph, b: Glyph) -> bool:
    """Can these two be the two brackets (or bars) of one pair?"""
    return abs(a.asc - b.asc) <= PAIR and abs(a.desc - b.desc) <= PAIR


def bar_pairs(nodes: list) -> dict[int, int | None]:
    """The bars of moduli among the nodes of a row: index of a bar -> None for one that opens,
    the index of its opening bar for one that closes.  Two bars in a row are a modulus, four are
    two; a single one («P(A|H)») or any odd number is left alone."""
    at = [i for i, n in enumerate(nodes) if _plain_bar(n) is not None]
    if not at or len(at) % 2:
        return {}
    return {i: (None if k % 2 == 0 else at[k - 1]) for k, i in enumerate(at)}


def _plain_bar(n) -> "mp.Sym | None":
    if isinstance(n, mp.Script) and n.base is not None:
        n = n.base
    return n if isinstance(n, mp.Sym) and n.label == "vert" and not n.tall else None


def bracket_glyph(hand: Hand, label: str, level: int, up: float, down: float, mate: Glyph | None = None,
                  paired: bool = False) -> tuple[Glyph, float]:
    """A bracket for content reaching ``up`` above and ``down`` below the baseline: (glyph, y shift).
    ``paired``: it is one of two around ordinary content; ``mate``: the one that opened the pair."""
    need = up + down
    gs = hand.lib.variants(label, min(level, 1))
    if not gs:
        g = hand.pick(label, level)
        return g, 0.0
    want = max(need, float(np.median([x.h for x in gs])))
    # of the size that is wanted - as a condition: he writes brackets from 0.8 cell (inside a
    # numerator) to 2.3 cells (around a fraction), and when the ones of the right size had just
    # been used a numerator's bracket was taken for «M(X)»: half as tall as the letters
    fit = [x for x in gs if abs(x.h - want) <= 0.22 * want]
    g = hand.choose(fit if len(fit) >= 3 else gs, want_h=want)
    if paired and need <= 0:
        # (a bar that stands on the line like a digit is a «1» to the reader: the bars of a
        # modulus are two of his usual bars)
        g = hand.of_a_pair(fit if len(fit) >= 3 else gs, g, mate, usual=label == "vert")
    if need > g.h * 1.12:
        g = ops.stretch_along_y(g, need + 0.08 * C)
        hand.note("stretched", BY_LABEL[label].name if label in BY_LABEL else label)
        return g, (down + 0.04 * C) - g.desc  # move so the bracket's foot is just below the content
    return g, 0.0


def delim_box(hand: Hand, n: mp.Delim, level: int) -> Box:
    body = row_box(hand, n.body.items, level, inside=bool(n.left and n.right))
    plain = not body.tall
    up, down = (0.0, 0.0) if plain else (body.asc + 0.03 * C, body.desc)
    out = Box()
    x = 0.0
    pair = plain and bool(n.left and n.right)
    opened: Glyph | None = None
    if n.left:
        g, dy = bracket_glyph(hand, n.left, level, up, down, paired=pair)
        opened = g if pair else None
        out.add(glyph_box(g, n.left), 0.0, dy)
        x = g.w + (hand.gap((n.left, "open"), body.first, level) if body.inks else 0.02 * C)
        out.first = (n.left, "open")
    else:
        out.first = body.first
    out.add(body, x)
    x += body.w
    if n.right:
        label = n.right
        g, dy = bracket_glyph(hand, label, level, up if not plain else 0.0, down if not plain else 0.0,
                              mate=opened, paired=pair)
        if n.left is None and label == "vert":
            # an "evaluated at" bar is always drawn tall
            want = max(body.asc + body.desc, 1.5 * C) + 0.25 * C
            if g.h < want * 0.9:
                g = ops.stretch_along_y(g, want)
                dy = (max(body.desc, 0.25 * C) + 0.1 * C) - g.desc
        x += hand.gap(body.last, (label, "close"), level) if body.inks else 0.02 * C
        if n.left is None and label == "vert" and body.inks:
            # ... and apart from what it follows: it leans, and its foot ran into the last letter
            # («cos x|» read as one knot); on his pages there is a third of a cell between them
            need = clear_offset(body, glyph_box(g, label), dy, 0.22 * C)
            x = max(x, body.w + 0.12 * C, need if need is not None else 0.0)
        out.add(glyph_box(g, label), x, dy)
        x += g.w
        out.last = (label, "close")
    else:
        out.last = body.last
    out.w = x
    out.tall = body.tall
    return out


def accent_box(hand: Hand, n: mp.Accent, level: int) -> Box:
    body = row_box(hand, n.body.items, level)
    out = Box(first=body.first, last=body.last)
    out.add(body, 0.0)
    if n.kind in ("overline", "underline"):
        length = body.w + 0.12 * C
        bar = bar_glyph(hand, length, level)
        centre = (bar.desc - bar.asc) / 2.0
        y = -(body.asc + 0.13 * C) if n.kind == "overline" else (body.desc + 0.14 * C)
        out.add(glyph_box(bar, n.kind), -0.06 * C + (0.04 * C if n.kind == "overline" else 0.0), y - centre)
    else:
        g = hand.pick(n.kind, level)
        # the mark stands with its LOWER edge a little above the letter, wherever the baseline of its
        # glyph lies (a hat of his own carries the height at which he wrote it over an «a»: with
        # the sign the wrong way round it flew two cells up, over the line above)
        out.add(glyph_box(g, n.kind), (body.w - g.w) / 2 + 0.05 * C, -(body.asc + 0.08 * C) - g.desc)
    out.w = max(out.w, body.w)
    return out


ROW_PITCH = 2.0 * C  # the rows of a system, of a piecewise definition stand two cells apart
ROW_CLEAR = 0.15 * C  # ... and where a row holds a fraction, this much paper is left between two rows


def rows_apart(above: Box, below: Box) -> float:
    """How far under the row ``above`` the row ``below`` of a system stands.  Two cells; a row with
    a fraction (a root, a sum ...) is as much lower - in half cells - as it needs to stand clear
    of the row above, looked at column by column: the tail of a letter beside a fraction is no
    reason.  (Seven rows of fractions two cells apart: every numerator stood in the denominator
    over it.)"""
    if not (above.tall or below.tall):
        return ROW_PITCH
    width = 0.25 * C
    bottom: dict[int, float] = {}
    for k in above.inks:
        for b in range(int(k.x // width), int((k.x + k.g.w * k.sx) // width) + 1):
            bottom[b] = max(bottom.get(b, -1e9), k.y + k.g.desc * k.sy)
    step = ROW_PITCH
    while step < 3.0 * ROW_PITCH:
        if all(step + k.y - k.g.asc * k.sy >= bottom.get(b, -1e9) + ROW_CLEAR
               for k in below.inks for b in range(int(k.x // width), int((k.x + k.g.w * k.sx) // width) + 1)):
            break
        step += 0.5 * C
    return step


def cases_box(hand: Hand, n: mp.Cases, level: int) -> Box:
    rows = []
    for r in n.rows:
        cells = [row_box(hand, c.items, level) for c in r]
        rb = Box()
        x = 0.0
        for i, cb in enumerate(cells):
            if i:
                x += 0.9 * C
            rb.add(cb, x)
            x += cb.w
        rows.append(rb)
    at = [0.0]  # where every row stands under the first
    for a, b in zip(rows, rows[1:]):
        at.append(at[-1] + rows_apart(a, b))
    total = at[-1]
    top = -total / 2 - 0.45 * C  # baseline of the first row relative to the outer baseline
    up = -top + rows[0].asc
    down = top + total + rows[-1].desc
    g = hand.pick("casesbrace", level)
    need = up + down + 0.1 * C
    if abs(g.h - need) > 0.06 * need:
        g = ops.stretch_along_y(g, need, keep=0.3)
    out = Box(first=("casesbrace", "open"))
    out.add(glyph_box(g, "casesbrace"), 0.0, (down + 0.05 * C) - g.desc)
    x = g.w + 0.12 * C
    for rb, y in zip(rows, at):
        out.add(rb, x, top + y)
    out.last = rows[-1].last
    out.tall = True
    if len(rows) >= 3:
        # (three rows and more reach further from their line than anything else in a formula:
        # they are one thing, and nothing is written beside them)
        for k in out.inks:
            k.block = True
    return out


def text_box(hand: Hand, text: str, level: int) -> Box:
    out = Box()
    x = 0.0
    for i, w in enumerate(text.split()):
        wb = hand.prose.word(w, hand) if hand.prose is not None else None
        if wb is None:
            raise MissingGlyph("word:" + w)
        if i:
            x += hand.wide(hand.rng.uniform(0.8, 1.2) * C)
        out.add(wb, x)
        x += wb.w
    out.first = out.last = ("word", "word")
    return out


def node_box(hand: Hand, n, level: int) -> Box | None:
    if isinstance(n, mp.Sym):
        return symbol_box(hand, n.label, level, n.decimal)
    if isinstance(n, mp.Fn):
        return fn_box(hand, n.name, level)
    if isinstance(n, mp.Row):
        return row_box(hand, n.items, level)
    if isinstance(n, mp.Script):
        return script_box(hand, n, level)
    if isinstance(n, mp.Frac):
        return frac_box(hand, n, level)
    if isinstance(n, mp.Sqrt):
        return sqrt_box(hand, n, level)
    if isinstance(n, mp.BigOp):
        return bigop_box(hand, n, level)
    if isinstance(n, mp.Delim):
        return delim_box(hand, n, level)
    if isinstance(n, mp.Accent):
        return accent_box(hand, n, level)
    if isinstance(n, mp.Cases):
        return cases_box(hand, n, level)
    if isinstance(n, mp.Text):
        return text_box(hand, n.text, level)
    if isinstance(n, mp.Binom):
        inner = mp.Delim("lparen", "rparen", mp.Row([_Stack(n.top, n.bottom)]))
        return delim_box(hand, inner, level)
    if isinstance(n, _Stack):
        top = row_box(hand, n.top.items, level)
        bot = row_box(hand, n.bottom.items, level)
        out = Box(first=top.first, last=top.last)
        w = max(top.w, bot.w)
        out.add(top, (w - top.w) / 2, -0.95 * C)
        out.add(bot, (w - bot.w) / 2, 0.55 * C)
        out.w = w
        out.tall = True
        return out
    if isinstance(n, mp.Space):
        return None
    raise TypeError(type(n))


@dataclass
class _Stack(mp.Node):
    top: mp.Row = None
    bottom: mp.Row = None


def top_level_breaks(row: mp.Row) -> list[int]:
    """Indices of top-level items after which a long formula may be broken (relations, + and -)."""
    out = []
    prev_cls: str | None = None
    for i, n in enumerate(row.items):
        if isinstance(n, mp.Sym):
            c = cls_of(n.label)
            if c == "rel" or (c == "bin" and not _is_unary(prev_cls) and n.label in ("plus", "minus", "cdot")):
                if 0 < i < len(row.items) - 1:
                    out.append(i)
            prev_cls = "un" if (c == "bin" and _is_unary(prev_cls)) else c
        elif isinstance(n, mp.Space):
            continue
        else:
            prev_cls = "ord"
    return out
