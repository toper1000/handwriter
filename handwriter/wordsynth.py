"""Writing a word the writer never wrote, from pieces of words he did write.

Unit selection, as in concatenative speech synthesis.  Every harvested word is cut into letters
in an upright frame (``wordcut``).  A new word is covered with runs of consecutive letters taken
from harvested words.  What decides which runs are taken is how they meet:

* inside a word the pen either runs on from one letter to the next (a *join*: a single thin
  stroke) or is lifted (a *lift*).  Every boundary between two letters of a harvested word is
  one or the other, and the geometry of the joining stroke is measured;
* two runs are joined inside their joining strokes, at a height where both strokes pass, so the
  line of ink is continuous without any stretching; a run that ends with a lift is followed by a
  run that starts after one, at the distance the writer left;
* longer runs, runs whose neighbours in the source are the letters they get in the new word,
  and well-lit, well-cut sources are preferred.

Which ink belongs to which letter is not decided by a vertical line: a boundary is a path that
passes through the joining stroke and otherwise goes around ink, so the loop of a ``у`` that
swings under the previous letter stays with the ``у``.  Everything is real ink; only the order is new.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import cv2
import numpy as np

from .glyphops import ink_box
from .ink import PPC
from .library import Glyph, Library
from .wordcut import (APOSTROPHES, SLANT, XH, column_profile, cuts_from, find_marks, footprint, ink_span, load_bad_letters,
                      load_tied_letters, solid, upright)

C = float(PPC)
ZONE_UP = 1.25 * XH  # the band in which letters join: this far above the baseline ...
ZONE_DOWN = 0.25 * XH  # ... and below it
DESCENDERS = set("рудзфцщРУДЗФЦЩ")
LOOPED = set("удзУДЗ")  # ... of which these come back up from under the line in a loop and run on
TAILED = set("цщЦЩ")  # ... and these end in a small tail at their right
TALL = set("бвф")  # small letters that reach above the others (capitals do as well)
# Small letters that end in a bowl on the line.  Before a letter that begins at the top he leaves
# the bowl with a stroke up to that top - a bar, or a tall upstroke (в - н, ь - к).  His own words
# end with the bowl («думав», «Харків», «успіхів»), and before a hook from the line he sets the
# hook at the foot of the bowl («виявляться»): there the bar is not written at all.
BOWL = set("вьбъ")
BAR_HIGH = 0.45 * XH  # a stroke that ends lower over the line than this is no bar
BAR_END = 0.3 * XH  # ... where the letter ends a word or stands before a hook (the stroke was cut on its way up)
BAR_OVER = 0.25 * XH  # a bar that ends this far above the top of the next letter leads nowhere
BREVE_FIRM = 0.6  # the breve of an «й» paler than this share of its letter's strokes is made firmer ...
BREVE_GAIN = 1.6  # ... by this much at most
# how the pen arrives at a letter and how it leaves it (this hand); a piece is best reused next to
# a letter of the same kind as the neighbour it was written for
ENTRY = {**dict.fromkeys("аодсфбє", "oval"), **dict.fromkeys("лмя", "hook"), **dict.fromkeys("ве", "rise")}
EXIT = {**dict.fromkeys("оюбвьф", "high"), **dict.fromkeys("удз", "loop")}


def entry_kind(ch: str) -> str:
    return ENTRY.get(ch.lower(), "top") if ch != "-" else "bar"


def exit_kind(ch: str) -> str:
    return EXIT.get(ch.lower(), "base") if ch != "-" else "bar"
DOTTED = set("іїйЇЙ")


def describe_pieces(g: Glyph) -> str:
    """What an assembled word was made of, for reports:
    ``в: вказує W3/L16/2 [0:1] + зя: ...`` (letters, written word, its name, letters used from 0)."""
    parts = []
    for text, origin, k0, k1 in g.meta.get("units", []):
        chars = [text[i] for i in footprint(text)]
        parts.append(f"{''.join(chars[k0:k1])}: {text} {origin} [{k0}:{k1}]")
    return " + ".join(parts)
FADE = 3  # raster pixels on each side of a seam over which the two strokes are cross-faded
HOOKLESS = 1.2  # cost of an л, м, я that lost its hook to a loop and now follows another kind of letter
CONFUSABLE = 1.6  # cost of a seam whose two halves together can be read as another letter (к + oval, о + к); more than a mid-word piece at the start of a word costs (1.2)
KIND_COST = {"join": 0.0, "lift": 0.0, "fused": 1.5}


_BAD: dict[str, set[int]] | None = None


def _bad_letters() -> dict[str, set[int]]:
    global _BAD
    if _BAD is None:
        _BAD = load_bad_letters()
    return _BAD


_TIED: dict[str, set[int]] | None = None


def _tied_letters() -> dict[str, set[int]]:
    global _TIED
    if _TIED is None:
        _TIED = load_tied_letters()
    return _TIED


def _forget() -> None:
    """Another library: its own letters are struck off."""
    global _BAD, _TIED
    _BAD = _TIED = None


def _hook() -> None:
    from . import places
    places.when_changed(_forget)


_hook()


def _runs(col: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in a boolean column: (first row, one past the last row)."""
    d = np.diff(np.r_[0, col.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def as_seen(g: Glyph) -> Glyph | None:
    """The written word ``g`` as it was cut before a cut of it was moved in the window - or None
    for a word nobody moved a cut of (every word, until somebody does).

    A CUT MOVED IN THE WINDOW CHANGES THE INK, NEVER THE CHOICE.  Which pieces a word is put
    together from is the cheapest way to cover its letters, and what a piece and a seam cost is
    measured on the written word as it is cut: the kind of every boundary, the stroke that
    crosses it, how well a letter matches its kind, how dark it is, which letters have ink of
    their own.  So a user who mended the cut of a piece he saw in a rendered word, and rendered
    the page again with the same seed, often got that word from OTHER pieces - and other words
    of the page with it (of 25 cuts moved 6 to 14 px: the mended piece was gone in 10, other
    words changed in 9): he could not see what he had done.  A library therefore keeps, with
    such a word, the cuts it had until then (``meta["seen"]``: cuts, fit, letters without ink
    - ``wordcut.cut_words``, ``fixing.apply_cuts``).  The planner reads the word through them
    (``Source.seen``), ``assemble`` takes the ink by the cuts as they are.

    THE SAME FOR INK EDITED IN THE WINDOW (``fixing.put_ink``: erased, drawn): the boundaries
    of a word, how dark its letters are, which of them have ink of their own are read off its
    ink.  The library keeps the ink as it was written (``Glyph.was``) and the box it had
    (``meta["as_written"]``); the planner reads those, ``assemble`` takes the ink as it is."""
    seen = (g.meta or {}).get("seen")
    cut = bool(seen) and seen.get("cuts") is not None
    if not cut and g.was is None:
        return None
    was = copy.copy(g)
    if cut:
        was.cuts = [int(c) for c in seen["cuts"]]
        was.meta = {k: v for k, v in g.meta.items() if k not in ("seen", "fit", "starved", "cuts")}
        was.meta["cuts"] = "hand"
        if seen.get("fit") is not None:
            was.meta["fit"] = list(seen["fit"])
        was.meta["starved"] = [int(k) for k in seen.get("starved") or []]
    else:
        was.meta = dict(g.meta)
    if g.was is not None:
        was.a, was.was = g.was, None
        box = was.meta.pop("as_written", None)
        if box:
            was.ox, was.oy, was.w, was.asc, was.desc = (int(v) for v in box)
        was.meta.pop("cut_from", None)
    return was


@dataclass
class Boundary:
    """The place between two neighbouring letters of a harvested word."""

    kind: str  # "join": one thin stroke runs across | "lift": no ink joins the letters | "fused"
    cut: int  # nominal cut column
    row: int  # row at which the boundary path crosses the cut column
    xa: int = 0  # join: first column of the joining stroke; lift: one past the last ink of the left letter
    xb: int = 0  # join: one past its last column; lift: first ink column of the right letter
    top: np.ndarray | None = None  # join: first / one-past-last row of the stroke for columns xa..xb-1
    bot: np.ndarray | None = None
    ys: np.ndarray | None = None  # join: height of the stroke centre above the baseline per column
    ymin: float = 0.0
    ymax: float = 0.0
    slope: float = 0.0  # mean rise of the stroke (rows per column)
    under: bool = False  # lift on the line, but the left letter's loop below the line runs on into the right letter
    open: str = ""  # "left" / "right": the stroke a word begins / runs out with (its other end is in the air)
    loop: bool = False  # the joining stroke is the one that comes back up from the loop of у, д, з
    loose: bool = False  # join: the stroke begins in the air (the pen hardly touched the paper where it left its letter)
    # lift: the left letter runs out in a hairline (first column, first row, one past its last row)
    tail: tuple[int, int, int] | None = None

    @property
    def high_start(self) -> bool:
        """Does the joining stroke leave the left letter high (as after о, в, б, ю)?"""
        return self.kind == "join" and self.ys is not None and float(self.ys[0]) > 0.5 * XH

    @property
    def high_end(self) -> bool:
        """Does it arrive at the right letter high?"""
        return self.kind == "join" and self.ys is not None and float(self.ys[-1]) > 0.5 * XH


class Source:
    """A harvested word prepared for taking pieces out of it."""

    def __init__(self, g: Glyph, index: int):
        self.g = g
        self.index = index
        self.text = g.text
        idx = footprint(g.text)
        self.chars = [g.text[i] for i in idx]
        self.n = len(self.chars)
        self.apos = {k for k in range(1, self.n) if idx[k] - idx[k - 1] > 1}  # apostrophe before character k
        self.fit = list(g.meta.get("fit") or [1.0] * self.n)
        self.ok = len(g.cuts) == self.n - 1 and g.meta.get("cuts") != "bad"
        self.seen: Source = self  # the word as the planner reads it: itself, or as it was cut before (``as_seen``)
        self.up = None
        self._labels = None
        self._hang = None
        self._starved: list[int] | None = None

    # ---- cheap preparation: baseline and boundaries ---------------------------------------
    def load(self) -> None:
        if self.up is not None:
            return
        g = self.g
        self.up, _ = upright(g)
        self.marks, self.mark_list = find_marks(self.up, g.oy, ticks=bool(self.apos))
        x0 = cuts_from(g, self.up)
        if self.apos and len(g.cuts) == self.n - 1:
            # of the low ticks only the one nearest to each apostrophe of the word is a mark; any
            # other is a part of a letter and stays in the body
            keep: set[int] = set()
            for k in sorted(self.apos):
                near = [m for m in self.mark_list if m["id"] not in keep and abs(m["cx"] - (x0 + g.cuts[k - 1])) < 0.9 * XH]
                if near:
                    keep.add(min(near, key=lambda m: abs(m["cx"] - (x0 + g.cuts[k - 1])))["id"])
            for m in [m for m in self.mark_list if not m["high"] and m["id"] not in keep]:
                self.marks[self.marks == m["id"]] = 0
                self.mark_list.remove(m)
        self.body = np.where(self.marks > 0, 0, self.up).astype(np.float32)
        self.ink = self.body > 0.3
        b0, b1 = ink_span(self.body)
        self.edges = [b0] + [x0 + c for c in g.cuts] + [b1]
        if any(b <= a for a, b in zip(self.edges, self.edges[1:])):
            self.ok = False
        mass, runs = column_profile(self.body)
        on = self.ink.sum(0) > 0
        self.pen = float(np.median(self.ink.sum(0)[on] / np.maximum(runs[on], 1))) if on.any() else 9.0
        self.base_a, self.base_b = float(g.oy), 0.0
        # how dark the strokes of every letter are: soft focus and smearing spread the ink, so a
        # letter photographed or written badly has pale, wide strokes
        self.dark = []
        if self.ok:
            for k in range(self.n):
                seg = self.body[:, self.edges[k]: self.edges[k + 1]]
                vals = seg[seg > 0.3]
                self.dark.append(float(np.percentile(vals, 85)) if len(vals) > 30 else 0.0)
        # letters that must not be used in another word: struck off by hand, or found without ink of their own
        self.bad: set[int] = set(_bad_letters().get(g.origin, ())) | set(g.meta.get("starved") or ())
        # boundaries at which this word must not be taken apart (said by hand, or found below)
        self.tied: set[int] = {k for k in _tied_letters().get(g.origin, ()) if 0 < k < self.n}
        if self.ok:
            self._fit_baseline()
            self.bounds: list[Boundary | None] = [None] + [self._boundary(k) for k in range(1, self.n)] + [None]
            self.bounds[0] = self._open_end("left")
            self.bounds[self.n] = self._open_end("right")
            self._edge_h: dict[tuple[int, str], float] = {}
            for blob in self._hanging()[2]:
                if len(blob["seeds"]) > 1:
                    # the loops of two letters have run together under the line: nobody can say
                    # exactly which ink is whose, so the word is not taken apart between them
                    ks = sorted(blob["seeds"])
                    self.tied.update(range(ks[0] + 1, ks[-1] + 1))
            self._assign_marks()
            self._check_marks()

    def _open_end(self, side: str) -> Boundary | None:
        """The thin stroke with which the word begins ("left") or runs out ("right"), described like
        a joining stroke whose other end is in the air; None if the word begins / ends with the body
        of a letter.  Inside another word such a stroke joins like any other."""
        ink = self.ink
        H, W = ink.shape
        thin = 2.4 * self.pen
        k = 0 if side == "left" else self.n - 1
        a, b = self.edges[k], self.edges[k + 1]
        base = self.base_at(a if side == "left" else b)
        z0, z1 = int(max(0, base - ZONE_UP)), int(min(H, base + ZONE_DOWN + 1))
        cols = np.where(ink[z0:z1, a:b].any(0))[0]
        if len(cols) < 16:
            return None
        x_end = a + (int(cols.min()) if side == "left" else int(cols.max()))  # outermost ink of the letter in the band
        c = int(np.clip(x_end + (3 if side == "left" else -3), 1, W - 2))
        runs = [(q0, q1) for q0, q1 in _runs(ink[:, c]) if q0 < z1 and q1 > z0]
        if len(runs) != 1 or runs[0][1] - runs[0][0] > thin:
            return None
        reach = int(max(12, 0.45 * (b - a)))
        left, right = (x_end, min(b - 2, c + reach)) if side == "left" else (max(a + 2, c - reach), x_end)
        xa, xb, top, bot, sm = self._trace(c, runs[0][0], runs[0][1], left, right, thin)
        i0, i1 = _connection(sm, c - xa)
        xa, xb, top, bot, sm = xa + i0, xa + i1, top[i0:i1], bot[i0:i1], sm[i0:i1]
        if xb - xa < 12 or abs(float(sm[-1] - sm[0])) > 1.6 * (xb - xa):
            return None  # too short to join anything, or steep: the stem of a letter
        if float(sm.max()) > 1.15 * XH or float(sm.min()) < -0.15 * XH:
            return None  # not where letters join
        mid = len(sm) // 2
        slope = float((sm[-1] - sm[0]) / max(len(sm) - 1, 1))
        return Boundary("join", xa + mid, int((top[mid] + bot[mid]) // 2), xa, xb, top, bot, sm, float(sm.min()),
                        float(sm.max()), slope, open=side)

    def edge_height(self, k: int, side: str) -> float | None:
        """Height above the baseline of the outermost ink of letter k on the given side, in the band
        where letters join (where a stroke arriving from / leaving to a neighbour would meet it)."""
        key = (k, side)
        if key not in self._edge_h:
            H, W = self.ink.shape
            a, b = self.edges[k], self.edges[k + 1]
            base = self.base_at(a if side == "left" else b)
            z0, z1 = int(max(0, base - ZONE_UP)), int(min(H, base + ZONE_DOWN + 1))
            cols = np.where(self.ink[z0:z1, a:b].any(0))[0]
            h = None
            if len(cols):
                x = a + (int(cols.min()) + 1 if side == "left" else int(cols.max()) - 1)
                x = int(np.clip(x, 0, W - 1))
                rows = np.where(self.ink[z0:z1, x])[0]
                if len(rows):
                    h = float(self.base_at(x) - (z0 + rows.mean()))
            self._edge_h[key] = h
        return self._edge_h[key]

    def _check_marks(self) -> None:
        """A dotted letter written without its dot must not be reused as that letter, and where
        an apostrophe cannot be told from the letters around it the word is not taken apart."""
        H = self.ink.shape[0]
        for k in sorted(self.apos):
            if k not in self.apos_mark:
                self.tied.add(k)
        owned = set(self.mark_owner.values())
        for k, ch in enumerate(self.chars):
            if ch not in DOTTED or k in owned:
                continue
            # no separate dot: it may have run into the letter, which then reaches far above the small
            # letters - with ink that counts (a few stray pixels of the flag of a «б» once passed
            # for the dot of the «і» after it)
            own = (self.labels() == k) & self.ink
            ceiling = int(max(0, self.base_at(0.5 * (self.edges[k] + self.edges[k + 1])) - 1.25 * XH))
            if int(own[:ceiling].sum()) < 25:
                self.bad.add(k)

    def base_at(self, x: float) -> float:
        return self.base_a + self.base_b * x

    def _fit_baseline(self) -> None:
        """The line the feet of the letters stand on (the row's baseline is only roughly this word's)."""
        pts = []
        H = self.ink.shape[0]
        lo, hi = int(max(0, self.g.oy - 0.8 * XH)), int(min(H, self.g.oy + 0.45 * XH))
        for k, ch in enumerate(self.chars):
            if ch in DESCENDERS or ch == "-":
                continue
            cols = self.ink[lo:hi, self.edges[k]: self.edges[k + 1]]
            has = cols.any(0)
            if has.sum() < 6:
                continue
            bottoms = lo + cols.shape[0] - 1 - np.argmax(cols[::-1], axis=0)[has]
            pts.append((0.5 * (self.edges[k] + self.edges[k + 1]), float(np.percentile(bottoms, 85)) + 1.0))
        if not pts:
            return
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        b = 0.0
        if len(pts) >= 4 and xs.max() - xs.min() > 2.0 * XH:
            sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))
                  if xs[j] - xs[i] > 1.2 * XH]
            if sl:
                b = float(np.clip(np.median(sl), -0.06, 0.06))
        # the tilt of the word comes from the feet of its letters; its height is the word's own
        # baseline as the library gives it (glyphops.feet_row: the same statistic the rows of real
        # writing are fitted through, so written and assembled words stand alike)
        a = float(np.median(ys - b * xs))
        if abs(a + b * xs.mean() - self.g.oy) < 0.3 * XH:  # a wild fit is not believed
            x_mid = 0.5 * (self.edges[0] + self.edges[-1])
            self.base_a, self.base_b = float(self.g.oy) - b * x_mid, b

    def _boundary(self, k: int) -> Boundary:
        ink = self.ink
        H, W = ink.shape
        c = int(np.clip(self.edges[k], 1, W - 2))
        base = self.base_at(c)
        # after a letter with a descender the stroke that crosses the cut just below the line may be
        # the descender itself on its way down: there only what happens on the line counts
        hangs = self.chars[k - 1] in LOOPED
        z0, z1 = int(max(0, base - ZONE_UP)), int(min(H, base + (0.06 * XH if hangs else ZONE_DOWN) + 1))
        thin = 2.4 * self.pen
        through = []
        for a, b in _runs(ink[z0:z1, c]):
            a, b = a + z0, b + z0
            lo, hi = max(0, a - 2), min(H, b + 2)
            if ink[lo:hi, max(c - 3, 0)].any() and ink[lo:hi, min(c + 3, W - 1)].any():
                through.append((a, b))
        if not through:
            free = np.where(~ink[z0:z1, c])[0]
            mid = (z1 - z0) // 2
            row = z0 + (int(free[np.argmin(np.abs(free - mid))]) if len(free) else mid)
            zone = ink[z0:z1].any(0)
            left = np.where(zone[:c])[0]
            right = np.where(zone[c:])[0]
            xa = int(left.max()) + 1 if len(left) and not zone[c] else c
            xb = c + int(right.min()) if len(right) and not zone[c] else c
            below = hangs and bool(ink[z1:min(H, z1 + int(0.5 * XH)), max(0, xa - 4):min(W, xb + 4)].any())
            up = self._upstroke(k, c, thin) if below else None
            return up or Boundary("lift", c, row, xa, xb, under=below, tail=self._hairline(k, xa))
        if len(through) > 1 or through[0][1] - through[0][0] > thin:
            a, b = min(through, key=lambda r: r[1] - r[0])
            return Boundary("fused", c, (a + b) // 2)
        a0, b0 = through[0]
        # (a letter may be a single thin stroke itself — г, і — so the connection is searched only
        # near the cut: at most 45 % into either letter)
        left = max(self.edges[k - 1] + 2, int(c - max(12, 0.45 * (c - self.edges[k - 1]))))
        right = min(self.edges[k + 1] - 2, int(c + max(12, 0.45 * (self.edges[k + 1] - c))))
        xa, xb, top, bot, sm = self._trace(c, a0, b0, left, right, thin)
        i0, i1 = _connection(sm, c - xa)
        if exit_kind(self.chars[k - 1]) == "base":
            # A letter that is left along the line ends in a stroke that comes DOWN to the line, and
            # the joining stroke begins at the bottom of that: what rises more than a fifth of a
            # letter's height on the left of the lowest point is the letter's own last stroke, not
            # the connection.  (Followed up the stem of an «а» the "connection" of «а» to «ш» began
            # 0.7 of a letter high; joined to a «п» that had been written after an «о» - a stroke
            # that passes high - the two were cut at that height: the «а» lost its stem and the «п»
            # stood in the «а», «написане».)
            ic = int(np.clip(c - xa, i0, i1 - 1))
            lowest = float(sm[i0:i1].min())
            if lowest < 0.35 * XH:
                j = ic
                while j > i0 and float(sm[j - 1]) <= lowest + 0.2 * XH:
                    j -= 1
                i0 = max(i0, j)
        xa, xb, top, bot, sm = xa + i0, xa + i1, top[i0:i1], bot[i0:i1], sm[i0:i1]
        # Does the stroke begin in the air?  (The pen had left the left letter and came down again
        # for a stroke that leads into the right one: what the cut leaves of it on the left letter's
        # side is a bit of ink on its own, not that letter's way out.)  It does if, without crossing
        # the cut, its ink is not joined to ink in the first half of the left letter.
        e0 = self.edges[k - 1]
        part = solid(self.body[:, e0:c + 1])
        n_, cl_ = cv2.connectedComponents(part.astype(np.uint8), connectivity=8)
        i_c = int(np.clip(c - xa, 0, len(top) - 1))
        here = cl_[int((top[i_c] + bot[i_c]) // 2), c - e0]
        loose = bool(here) and not (cl_[:, :max(1, (c - e0) // 2)] == here).any()
        slope = float((sm[-1] - sm[0]) / max(len(sm) - 1, 1))
        if float(sm[0]) > 1.15 * XH or float(sm[-1]) > 1.45 * XH:
            # no letter is left that high: the cut runs through a stroke of a letter (a flag, a tall loop)
            return Boundary("fused", c, (a0 + b0) // 2)
        if hangs and float(sm[-1]) < float(sm[0]) - 0.12 * XH and float(sm[-1]) < 0.2 * XH:
            # this stroke runs down to the line (and below): it is the stem of the left letter on its
            # way into the loop, not a join.  The two letters meet through the stroke that comes
            # back up from the loop, or not at all.  Either way the boundary stays at the cut that
            # was reviewed (it once wandered through the whole next letter from here).
            up = self._upstroke(k, c, thin)
            if up is not None:
                return up
            free = np.where(~ink[z0:int(base - 0.05 * XH), c])[0]
            row = z0 + int(free[len(free) // 2]) if len(free) else (a0 + b0) // 2
            return Boundary("lift", c, row, c, c, under=True)
        return Boundary("join", c, (a0 + b0) // 2, xa, xb, top, bot, sm, float(sm.min()), float(sm.max()), slope,
                        loose=loose)

    def _hairline(self, k: int, xa: int) -> tuple[int, int, int] | None:
        """The pen was lifted after letter k-1 - but did it leave the paper at once?  Often it runs
        on towards the next letter, hardly touching: a hairline, a third as wide and as dark as his
        strokes, with holes in it.  Before the letter it was written towards that is how he
        writes.  Before a letter from another word it is a pale broken thread between two dark
        letters («літері»: the «е» of «інтеграл» and a «р» - "not connected").  Returns where the
        hairline begins (first column) and its rows, or None if the letter ends in a real stroke
        or the hairline is shorter than a quarter of a letter."""
        level = self.dark[k - 1] if k - 1 < len(self.dark) and self.dark[k - 1] > 0 else 0.0
        if level <= 0 or xa < 2:
            return None
        soft = self.body > 0.08
        H = soft.shape[0]
        x = xa - 1
        base = self.base_at(x)
        z0, z1 = int(max(0, base - ZONE_UP)), int(min(H, base + ZONE_DOWN + 1))
        runs = _runs(soft[z0:z1, x])
        if len(runs) != 1:
            return None
        a, b = runs[0][0] + z0, runs[0][1] + z0
        r0, r1, first, holes = a, b, xa, 0
        limit = self.edges[k - 1] + 2
        while x > limit:
            hit = [(p, q) for p, q in _runs(soft[:, x]) if p < b + 3 and q > a - 3]
            if not hit:
                holes += 1
                if holes > 6:
                    break
                x -= 1
                continue
            if len(hit) != 1:
                break
            p, q = hit[0]
            if int(self.ink[p:q, x].sum()) > 0.5 * self.pen or float(self.body[p:q, x].max()) > 0.62 * level:
                break  # a stroke of the pen: the letter
            a, b = p, q
            r0, r1, first, holes = min(r0, a), max(r1, b), x, 0
            x -= 1
        if xa - first < 0.25 * XH:
            return None
        return first, r0, r1

    def _trace(self, c: int, a0: int, b0: int, left: int, right: int, thin: float):
        """Follow the single thin stroke that passes column ``c`` in rows a0..b0 to both sides for as
        long as it stays single and thin: (first column, one past the last, top rows, bottom rows,
        smoothed height of its centre above the baseline)."""
        ink = self.ink
        W = ink.shape[1]
        cols = {c: (a0, b0)}
        for step, limit in ((-1, left), (1, right)):
            a, b = a0, b0
            x = c + step
            while (x >= limit if step < 0 else x <= limit) and 0 <= x < W:
                hit = [(p, q) for p, q in _runs(ink[:, x]) if p < b + 1 and q > a - 1]
                if len(hit) != 1 or hit[0][1] - hit[0][0] > thin:
                    break
                a, b = hit[0]
                cols[x] = (a, b)
                x += step
        xa, xb = min(cols), max(cols) + 1
        top = np.array([cols[x][0] for x in range(xa, xb)], np.int32)
        bot = np.array([cols[x][1] for x in range(xa, xb)], np.int32)
        ys = np.array([self.base_at(x) for x in range(xa, xb)]) - 0.5 * (top + bot - 1)
        sm = np.convolve(np.pad(ys, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return xa, xb, top, bot, sm

    def _upstroke(self, k: int, c: int, thin: float) -> Boundary | None:
        """The stroke that comes back up from the loop of letter k-1 and runs on into letter k: where
        it crosses the line the two letters are joined, as by any other joining stroke.  It is looked
        for near the reviewed cut ``c`` only (at most 0.6 of an x-height away), nearest place first."""
        ink = self.ink
        H, W = ink.shape
        lo = int(max(self.edges[k - 1] + 2, c - 0.5 * XH))
        hi = int(min(W - 2, self.edges[k + 1] - 2, c + 0.6 * XH))
        for x in sorted(range(lo, hi), key=lambda x: abs(x - c)):
            y = int(round(self.base_at(x)))
            runs = [(p, q) for p, q in _runs(ink[:, x]) if p <= y + 2 and q >= y - 2]
            if len(runs) != 1 or runs[0][1] - runs[0][0] > thin:
                continue
            a0, b0 = runs[0]
            xa, xb, top, bot, sm = self._trace(x, a0, b0, lo, hi, thin)
            # only its part near the line: further down it is the loop itself
            keep = np.where(sm > -0.4 * XH)[0]
            if len(keep) < 8:
                continue
            i0 = int(keep.min())
            i1 = min(len(sm), _connection(sm, x - xa)[1])
            if i1 - i0 < 8 or not (i0 <= x - xa < i1):
                continue
            xa, xb, top, bot, sm = xa + i0, xa + i1, top[i0:i1], bot[i0:i1], sm[i0:i1]
            if float(sm[-1] - sm[0]) < 0.12 * XH or float(sm[0]) > 0.25 * XH:
                continue  # not a stroke rising from the line: the stem on its way down, or a letter
            slope = float((sm[-1] - sm[0]) / max(len(sm) - 1, 1))
            return Boundary("join", x, (a0 + b0) // 2, xa, xb, top, bot, sm, float(sm.min()), float(sm.max()), slope,
                            loop=True)
        return None

    def _hanging(self):
        """Ink below the line: (component image, its statistics, blobs, the line).  Every blob that
        reaches the line has ``seeds``: for each letter that hangs there, the runs of columns in
        which its stem (or the stroke coming back up from its loop) passes the line."""
        if self._hang is not None:
            return self._hang
        H, W = self.ink.shape
        rows = np.arange(H)[:, None]
        line = (self.base_a + self.base_b * np.arange(W))[None, :] + 0.10 * XH
        # Faint ink is ink: what hangs together is found on a mask in which pale stretches of a
        # stroke hold.  (At the threshold of full ink a loop whose bottom is pale falls into its two
        # strokes; the one coming back up lies under the NEXT letter and was given to it: a «д» with
        # half its loop - «додатний», «добутку» -, and an «о» with a tail.)
        firm = solid(self.body)
        below = firm & (rows > line)
        n, cl, stats, _ = cv2.connectedComponentsWithStats(below.astype(np.uint8), connectivity=8)
        blobs, runs_all = [], []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 30:
                continue
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            depth = by + bh - self.base_at(bx + bw / 2.0)
            if depth < 0.3 * XH:
                # A stroke that dips a little under the line on its way from one letter to the next
                # hangs from neither: it is divided where the two letters are.  (Given to the «д»
                # that followed, such a dip took the foot and the stem of the «а» before it along:
                # «випа де» with an «а» that read as «о».)
                continue
            if depth < 0.5 * XH and bw > 1.3 * depth:
                # wide and shallow under a letter that has no descender: the round bottom of an
                # «о», a «б», a «в» that sank under the line - its own.  (After a «щ» or a «з» it was
                # taken for their tail: an «о» open at the bottom, «Що».)
                col = int(np.clip(np.searchsorted(self.edges, bx + bw / 2.0, side="right") - 1, 0, self.n - 1))
                if self.chars[col] not in DESCENDERS:
                    continue
            ys_, xs_ = np.nonzero(cl == i)
            order = np.lexsort((ys_, xs_))
            first = np.r_[True, xs_[order][1:] != xs_[order][:-1]]
            ty, tx = ys_[order][first] - 1, xs_[order][first]  # the pixel above the top of every column of the blob
            touch = (ty >= 0) & firm[np.maximum(ty, 0), tx] & ~below[np.maximum(ty, 0), tx]
            if not touch.any():
                continue
            blob = dict(id=i, txs=tx[touch], tys=ty[touch], seeds={})
            blobs.append(blob)
            # (a stem and the stroke that comes back up beside it are one place)
            for run in np.split(np.arange(int(touch.sum())), np.where(np.diff(blob["txs"]) > 0.9 * self.pen)[0] + 1):
                runs_all.append((int(blob["txs"][run[0]]), int(blob["txs"][run[-1]]), len(blobs) - 1, run))
        claimed: set[int] = set()
        for x1, x2, bi, run in sorted(runs_all, key=lambda t: t[:3]):  # left to right through the word
            xm = 0.5 * (x1 + x2)
            owner = None
            for k in range(1, self.n):  # where the stroke of a loop comes back up, its letter hangs
                bd = self.bounds[k]
                if bd.loop and x1 <= bd.cut + self.pen and x2 >= bd.xa - self.pen:
                    owner = k - 1
                    break
            if owner is None:
                col = int(np.clip(np.searchsorted(self.edges, xm, side="right") - 1, 0, self.n - 1))
                prev = self.chars[col - 1] if col > 0 else ""
                # A loop reaches back under its own letter.  Ink that dips under the line only inside
                # the next letter is that letter's own: its foot, the bottom of its bowl, its stem
                # (the foot of an «і» after a «д» was once given to the «д» and left a dark dash
                # under every word the «д» was used in; the stem of a «р» went to the «У» before it).
                under_prev = (col - 1) in blobs[bi]["seeds"] or \
                    int(stats[blobs[bi]["id"], cv2.CC_STAT_LEFT]) < self.edges[col] - 0.12 * XH
                if prev in LOOPED and under_prev and xm - self.edges[col] < 0.4 * XH \
                        and not (self.chars[col] in "рРфФ" and (col - 1) in claimed):
                    # the loop of у, д, з often hangs just past the end of its letter (and only
                    # р and ф have their own stem that near their left edge)
                    owner = col - 1
                elif self.chars[col] in DESCENDERS:
                    owner = col
                elif (prev in TAILED or (prev in LOOPED and under_prev)) and x1 - self.edges[col] < 0.3 * XH:
                    # the tail of a ц or щ hangs from the right end of its letter (the stem of a р
                    # or ф never does: what dips under the line after one of those is the next letter)
                    owner = col - 1
            if owner is not None:
                blobs[bi]["seeds"].setdefault(owner, []).append(run)
                claimed.add(owner)
        self._hang = (cl, stats, [b for b in blobs if b["seeds"]], line)
        return self._hang

    # ---- expensive preparation: which ink belongs to which letter ---------------------------
    def labels(self) -> np.ndarray:
        """Letter index of every pixel (marks go with their letters; apostrophes are -2 - boundary)."""
        if self._labels is not None:
            return self._labels
        if self.up is None:
            self.load()
        H, W = self.body.shape
        cost = (4.0 * np.clip(self.body, 0.0, 2.0)).astype(np.float32)
        lab = np.zeros((H, W), np.int16)
        xs = np.arange(W)[None, :]
        paths = []
        for k in range(1, self.n):
            b = self.bounds[k]
            # the path stays near the cut: it must not walk around a whole letter (loops under the
            # line and flags above the letters are given to their letters afterwards)
            lo = int(max(0, b.cut - max(0.35 * XH, 0.5 * (b.cut - self.edges[k - 1]))))
            hi = int(min(W, b.cut + max(0.35 * XH, 0.5 * (self.edges[k + 1] - b.cut)) + 1))
            # Where the path has to pass through ink it does so at the cut that was reviewed: ink
            # further from it costs more to cross (twice as much a third of a letter's height
            # away).  Around ink it still goes freely.  (Left to cross a stroke wherever it was
            # palest, it gave the hook of an «л» - the down-and-up at the line - to the «с» before
            # it, which then read «сv».)
            near = cost * (1.0 + np.abs(np.arange(W, dtype=np.float32) - b.cut) / (0.33 * XH))[None, :]
            # Two letters that are joined are divided ACROSS their joining stroke by a straight cut
            # down the column of the reviewed cut; the path is free only above and below the
            # stroke.  (Started in the middle of the stroke, the path left a steep stroke sideways,
            # along a diagonal several columns wide - while the stroke is rewritten from a vertical
            # line on when a piece is used (``WordSynth._stroke``).  The wedge between the two lines
            # was missing in the left piece - a white slit across the stroke - and stayed in the
            # right one: a speck in front of the letter, a sliver behind the end of a word.)
            r_up = r_down = b.row
            if b.kind == "join":
                run = _stroke_run(self.body[:, int(np.clip(b.cut, 0, W - 1))], int(b.row), self.pen)
                if run is not None and run[0] >= 1 and run[1] <= H - 2:
                    r_up, r_down = run[0] - 1, run[1] + 1
            up_part = _half_path(near, b.cut, r_up, -1, lo, hi)
            down_part = _half_path(near, b.cut, r_down, +1, lo, hi)
            right_edge = np.full(H, int(b.cut), np.int32)
            for y, (_, xr) in zip(range(r_up, -1, -1), up_part):
                right_edge[y] = xr
            for y, (_, xr) in zip(range(r_down, H), down_part):
                right_edge[y] = max(right_edge[y], xr) if y == r_up else xr
            lab += (xs > right_edge[:, None]).astype(np.int16)
            paths.append(right_edge)
        # The soft edge of a stroke goes with the stroke.  Where the path runs up beside a stem it
        # passes through the pale rim of that stem (it costs next to nothing), and the letter on
        # the other side got a hair of it: a faint line standing at the end of its last stroke,
        # with a white slit between it and whatever the letter was joined to next.  Along every
        # path, pale ink belongs to the letter whose firm ink is nearest.
        if paths and self.ink.any():
            _, idx = cv2.distanceTransformWithLabels((~self.ink).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
            dist = cv2.distanceTransform((~self.ink).astype(np.uint8), cv2.DIST_L2, 5)
            lut = np.zeros(int(idx.max()) + 1, np.int16)
            lut[idx[self.ink]] = lab[self.ink]
            owner = lut[idx]
            pale = (self.body > 0.02) & ~self.ink & (dist <= 5.0)
            for k, right_edge in enumerate(paths, start=1):
                near_path = pale & (np.abs(xs - right_edge[:, None]) <= 4) & ((owner == k - 1) | (owner == k))
                lab[near_path] = owner[near_path]
        rows = np.arange(H)[:, None]
        line = (self.base_a + self.base_b * np.arange(W))[None, :] + 0.10 * XH
        # A bit of a stroke that the boundary cut off its letter (the tip of an arm reaching over
        # the next letter) goes back to the letter it is attached to.  What "cut off" means depends
        # on how the two letters meet:
        #  * where the pen was lifted between them no stroke crosses the boundary, so ink of one
        #    letter that touches the other across it IS a stroke cut in two (a leaning stem whose
        #    top fell on the far side): judged on the ink at full strength, as written;
        #  * where they are joined, a part of a letter may hang on to the rest of it by a pale
        #    stretch only - the leg of a «к» written lightly where it leaves the stem (it went to
        #    the «у» after it: «залік» ended in «ir»), the closing curl inside an «о» (it went to
        #    the «б» before it): judged on a mask where pale ink holds, and touching the neighbour
        #    THROUGH THE JOINING STROKE says nothing - that is how every letter meets the next.
        kernel3 = np.ones((3, 3), np.uint8)
        firm = solid(self.body)
        for lifted, held in ((True, self.ink), (False, firm)):
            for k in range(self.n):
                sides = [j for j in (k - 1, k + 1) if 0 <= j < self.n
                         and ((self.bounds[k + 1] if j == k + 1 else self.bounds[k]).kind == "lift") == lifted]
                if not sides:
                    continue
                mask = (held & (lab == k)).astype(np.uint8)
                n, cl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                if n <= 2:
                    continue
                main = float(stats[1:, cv2.CC_STAT_AREA].max())
                for i in range(1, n):
                    x0, y0, w0, h0, area = (int(v) for v in stats[i])
                    if area >= 0.35 * main or y0 + h0 / 2.0 > float(line[0, min(W - 1, x0 + w0 // 2)]):
                        continue  # a part of the letter itself / below the line (loops are dealt with below)
                    ya, yb, xa, xb = max(0, y0 - 5), min(H, y0 + h0 + 5), max(0, x0 - 5), min(W, x0 + w0 + 5)
                    comp = cl[ya:yb, xa:xb] == i
                    ring = cv2.dilate(comp.astype(np.uint8), kernel3) > 0
                    inks, labs = held[ya:yb, xa:xb], lab[ya:yb, xa:xb]
                    best, contact = None, 2
                    for j in sides:
                        bd = self.bounds[k + 1] if j == k + 1 else self.bounds[k]
                        # ... a BIT: something that lies at the boundary.  A stroke that reaches far
                        # into its own letter's stretch is part of that letter, whatever it touches.
                        # Except above the small letters, where a small letter has no ink of its own:
                        # there it is a piece of the tall neighbour's loop that leans over.
                        reach = bd.cut - x0 if j == k + 1 else x0 + w0 - bd.cut
                        aloft = y0 + h0 < self.base_at(x0 + w0 / 2.0) - 0.9 * XH and \
                            not (self.chars[k] in TALL or self.chars[k].isupper())
                        if reach > 0.4 * XH and area > 150 and not aloft:
                            continue
                        # (it must really touch the neighbour: ink at full strength.  Two letters
                        # that merely come close - their pale rims meet - are not one stroke.)
                        touch = ring & self.ink[ya:yb, xa:xb] & (labs == j)
                        if bd.kind == "join":
                            ty, tx = np.nonzero(touch)
                            far = np.hypot(ty + ya - bd.row, tx + xa - bd.cut) > 1.5 * self.pen
                            c = int(far.sum())
                        else:
                            c = int(touch.sum())
                        if c > contact:
                            best, contact = j, c
                    if best is not None:
                        region = comp | ((cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~inks)
                        labs[region] = best
        # ink below the line belongs to the letter it hangs from, also where its loop swings under
        # the next letter and runs on into it
        cl, stats, blobs, _ = self._hanging()
        firm_all = firm
        for blob in blobs:
            i, txs, tys, seeds = blob["id"], blob["txs"], blob["tys"], blob["seeds"]
            x0, y0, w0, h0 = (int(v) for v in stats[i, :4])
            ya, yb, xa, xb = max(0, y0 - 5), min(H, y0 + h0 + 5), max(0, x0 - 5), min(W, x0 + w0 + 5)
            sub = cl[ya:yb, xa:xb] == i
            assign = np.full(sub.shape, -1, np.int16)
            if len(seeds) == 1:
                assign[sub] = next(iter(seeds))
            else:
                # the loops of two letters have run together: every bit of ink goes to the letter
                # whose stem it is nearest to along the ink (rough where the loops touch: such a
                # word is not taken apart between these letters, see ``tied``)
                for k, runs in seeds.items():
                    for run in runs:
                        assign[tys[run] + 1 - ya, txs[run] - xa] = k
                for _ in range(h0 + w0):
                    grew = False
                    for k in seeds:
                        new = (cv2.dilate((assign == k).astype(np.uint8), kernel3) > 0) & sub & (assign < 0)
                        if new.any():
                            assign[new] = k
                            grew = True
                    if not grew:
                        break
            soft = ~self.ink[ya:yb, xa:xb] & (rows[ya:yb] > line[:, xa:xb])  # the soft edge of the strokes goes with them
            labs = lab[ya:yb, xa:xb]
            # ... but not the round bottom of ANOTHER letter that sank a little under the line and met
            # the tail there: a shallow piece of the blob in the stretch of a letter without a
            # descender, held from above by that letter's ink at two places (the two sides of its
            # bowl).  (The «о» of «Що» was left open at the bottom: its bottom went to the «Щ».)
            for k in list(seeds):
                foreign = (sub & (labs != k) & (labs >= 0) & (assign == k)).astype(np.uint8)
                nf, cf, sf, _ = cv2.connectedComponentsWithStats(foreign, connectivity=8)
                for c in range(1, nf):
                    fx, fy, fw, fh, fa = (int(v) for v in sf[c])
                    if fa < 20:
                        continue
                    comp = cf == c
                    j = int(np.bincount(labs[comp]).argmax())
                    depth = (ya + fy + fh) - self.base_at(xa + fx + fw / 2.0)
                    if j >= self.n or self.chars[j] in DESCENDERS or depth >= 0.4 * XH:
                        continue
                    held = []
                    for x in range(fx, fx + fw):
                        col = np.nonzero(comp[:, x])[0]
                        if len(col) and col[0] > 0:
                            y_up = ya + int(col[0]) - 1
                            if firm[y_up, xa + x] and cl[y_up, xa + x] != i and lab[y_up, xa + x] == j:
                                held.append(x)
                    if held and max(held) - min(held) >= 0.25 * XH and                             np.diff(np.asarray(held)).max(initial=0) >= 0.12 * XH:
                        assign[comp] = -2
            for k in seeds:
                own = assign == k
                labs[own | ((cv2.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & soft & (assign < 0))] = k
            # a loop may cross itself above the line: its strokes between the line and that crossing
            # are part of it (each is followed upwards for as long as it is one thin stroke)
            for k, runs in seeds.items():
                # (never beyond the boundary to the next letter: the stroke that comes up from a
                # loop often IS the first stroke of the next letter)
                stop = self.bounds[k + 1].cut if k + 1 < self.n else W
                start = self.bounds[k].cut - 0.15 * XH if k > 0 else -1  # (... nor back into the letter before)
                for run in runs:
                    for part in np.split(run, np.where(np.diff(txs[run]) > 1)[0] + 1):
                        lo, hi, y = int(txs[part[0]]), int(txs[part[-1]]), int(tys[part[0]])
                        trail = []
                        for _ in range(int(0.6 * XH)):
                            if y < 0 or hi >= stop:
                                break
                            hits = [(q0, q1) for q0, q1 in _runs(self.ink[y]) if q0 <= hi + 1 and q1 > lo - 1]
                            if len(hits) != 1 or hits[0][1] - hits[0][0] > 1.8 * self.pen:
                                break
                            lo, hi = hits[0][0], hits[0][1] - 1
                            if hi >= stop or lo < start:
                                break
                            trail.append((y, lo, hi))
                            y -= 1
                        # ... if it is a stroke of the loop: one that leads on into this letter's ink.
                        # A stroke that only STANDS on the loop is the next letter's first stem (the
                        # lower half of the first stem of a «п» after a «з» was given to the «з»,
                        # cut straight across).
                        if trail and y >= 0:
                            r = int(1.5 * self.pen)
                            a0, a1 = max(0, lo - r), min(W, hi + r + 1)
                            above = lab[max(0, y - 2):y + 1, a0:a1][self.ink[max(0, y - 2):y + 1, a0:a1]]
                            above = above[(above >= 0) & (above < self.n)]
                            if len(above) and int(np.bincount(above).argmax()) == k:
                                for yy, a, b in trail:
                                    lab[yy, max(0, a - 3):b + 4] = k
            # The stem that came down from the letter into its loop is the letter's, also where it
            # leans past the cut.  (Left with the next letter there, a «д» fell into a round part
            # and a loop with nothing between them - and the «о» after it got a stroke through
            # its side.)  It is the shortest way through the ink from the top of the loop to the
            # body of the letter above the line; what lies on that way is given to the letter.
            for k in seeds:
                self._stem_home(lab, firm_all, k, txs, tys, seeds[k])
        # ink above the small letters belongs to the letter it grows from, also where it reaches
        # over the next letters (the flag of a «б», the roof of a «Т», a loop that leans)
        ceiling = (self.base_a + self.base_b * np.arange(W))[None, :] - 1.2 * XH
        above = self.ink & (rows < ceiling)
        # (What is one stroke is one piece here although a hairline of paper crosses it: a stem that
        # is pale is broken into bits.  Taken as two pieces, the flag of the «б» of «обмеженої»
        # hung a pixel over its own stem, "stood on" nothing and stayed with the letter under it:
        # the «б» was written without its hat («область», the user) and the «м» had a roof.)
        joined = cv2.morphologyEx(above.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        joined[np.broadcast_to(rows >= ceiling, above.shape)] = 0
        n, cl, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        cl = np.where(above, cl, 0)
        tall = lambda j: 0 <= j < self.n and (self.chars[j] in TALL or self.chars[j].isupper())

        def descend(x: int, y: int) -> tuple[list[tuple[int, int, int]], int]:
            """Follow the stroke that passes pixel (y, x) downwards for as long as it is one thin
            stroke (at most the height of a small letter): the rows it covers, and the letter whose ink it
            runs into (-1: it ends in the air, or goes on down as a stroke of its own)."""
            hit = [(q0, q1) for q0, q1 in _runs(self.ink[y]) if q0 <= x < q1]
            if not hit:
                return [], -1
            lo, hi = hit[0][0], hit[0][1] - 1
            trail = []
            for _ in range(int(1.1 * XH)):  # (the stem of a «б» from its flag down to its round)
                if y >= H:
                    break
                hits = [(q0, q1) for q0, q1 in _runs(self.ink[y]) if q0 <= hi + 1 and q1 > lo - 1]
                if not hits:
                    break
                if len(hits) != 1 or hits[0][1] - hits[0][0] > 1.8 * self.pen:
                    q0, q1 = min(h[0] for h in hits), max(h[1] for h in hits)
                    met = lab[y, q0:q1][self.ink[y, q0:q1]]
                    met = met[(met >= 0) & (met < self.n)]
                    return trail, (int(np.bincount(met).argmax()) if len(met) else -1)
                lo, hi = hits[0][0], hits[0][1] - 1
                trail.append((y, lo, hi))
                y += 1
            return trail, -1

        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 30:
                continue
            ys_, xs_ = np.nonzero(cl == i)
            order = np.lexsort((-ys_, xs_))
            first = np.r_[True, xs_[order][1:] != xs_[order][:-1]]
            by, bx = ys_[order][first] + 1, xs_[order][first]  # the pixel under the bottom of every column of the blob
            touch = (by < H) & self.ink[np.minimum(by, H - 1), bx] & ~above[np.minimum(by, H - 1), bx]
            if not touch.any():
                continue
            # where the blob stands: one place per stroke that carries it
            tx, ty = bx[touch], by[touch]
            feet = [part for part in np.split(np.arange(len(tx)), np.where(np.diff(tx) > 1)[0] + 1)]
            legs = [descend(int(tx[f[len(f) // 2]]), int(ty[f[len(f) // 2]])) for f in feet]
            # the letter(s) whose ink the blob stands on
            under = lab[ty, tx]
            cands = sorted({int(v) for v in under if 0 <= v < self.n})
            if len(cands) > 1:
                cands = [j for j in cands if tall(j)]  # ... a flag that touches the next letter stays a flag
            elif len(cands) == 1 and not tall(cands[0]):
                # It stands on a small letter.  A small letter written large reaches up here itself
                # (the humps of a «т», the arm of a «к» at the start of a word); but if the stroke
                # under the blob runs into the body of the TALL letter next to it, the blob is that
                # letter's head and the boundary has left its neck on the wrong side.  (Stem and
                # flag of a «б» went to the «е» after it: «без» with a «б» that was only its round.)
                met = {m for _, m in legs if m in (cands[0] - 1, cands[0] + 1) and tall(m)}
                cands = list(met) if len(met) == 1 else []
            if len(cands) != 1:
                continue  # two tall letters side by side: the boundary between them stands
            k = cands[0]
            blob = (cl == i).astype(np.uint8)
            if (lab[cl == i] != k).any():
                rim = (cv2.dilate(blob, np.ones((9, 9), np.uint8)) > 0) & ~self.ink & (rows < ceiling)
                lab[(blob > 0) | rim] = k
            # ... and the neck between the blob and the letter's body: only a stroke that does run
            # into that body.  (Painted down every stroke under the blob, the top quarter of the
            # first stem of an «н» after a capital became the capital's.)
            for trail, met in legs:
                if met == k:
                    for yy, a, b in trail:
                        lab[yy, max(0, a - 3):b + 4][self.ink[yy, max(0, a - 3):b + 4]] = k
        # dots, accents and apostrophes go with their letters wherever they lie
        for mid, owner in self.mark_owner.items():
            lab[self.marks == mid] = owner
        self._labels = lab
        return lab

    def _stem_home(self, lab: np.ndarray, firm: np.ndarray, k: int, txs: np.ndarray, tys: np.ndarray, runs: list) -> None:
        """Give letter k the ink that joins the top of its loop under the line to its body above it
        (see ``labels``): the shortest way through the ink, at most one letter's height long."""
        H, W = lab.shape
        e0, e1 = self.edges[k], self.edges[k + 1]
        x0, x1 = int(max(0, e0 - 0.3 * XH)), int(min(W, e1 + 0.9 * XH))
        base = self.base_at(0.5 * (e0 + e1))
        y0, y1 = int(max(0, base - 1.2 * XH)), int(min(H, base + 0.25 * XH))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        ink = firm[y0:y1, x0:x1]
        mine = ink & (lab[y0:y1, x0:x1] == k)
        mine[int(max(0, base - 0.12 * XH - y0)):] = False  # the body: what the letter owns above the line
        n, cl, st, _ = cv2.connectedComponentsWithStats(mine.astype(np.uint8), connectivity=8)
        if n < 2:
            return
        body = cl == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if int(body.sum()) < 150:
            return
        # breadth-first through the ink from the top of the loop
        dist = np.full(ink.shape, -1, np.int32)
        frontier = []
        for run in runs:
            for t in run:
                yy, xx = int(tys[t]) - y0, int(txs[t]) - x0
                if 0 <= yy < ink.shape[0] and 0 <= xx < ink.shape[1] and ink[yy, xx] and dist[yy, xx] < 0:
                    dist[yy, xx] = 0
                    frontier.append((yy, xx))
        prev: dict[tuple[int, int], tuple[int, int]] = {}
        goal, limit = None, int(1.1 * XH)
        d = 0
        while frontier and goal is None and d < limit:
            d += 1
            nxt = []
            for (yy, xx) in frontier:
                if body[yy, xx]:
                    goal = (yy, xx)
                    break
                for dy, dx in ((-1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, 0), (1, -1), (1, 1)):
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < ink.shape[0] and 0 <= nx < ink.shape[1] and ink[ny, nx] and dist[ny, nx] < 0:
                        dist[ny, nx] = d
                        prev[(ny, nx)] = (yy, xx)
                        nxt.append((ny, nx))
            frontier = nxt
        if goal is None:
            return
        path = np.zeros(ink.shape, np.uint8)
        node = goal
        while node in prev:
            path[node] = 1
            node = prev[node]
        path[node] = 1
        foreign = (path > 0) & (lab[y0:y1, x0:x1] != k)
        if int(foreign.sum()) < 6:
            return  # the stem is the letter's already
        # the stroke around the way: as wide as the pen, and only ink that is thin there (a stem, not
        # the side of the next letter's bowl that it touches)
        r = int(max(3, round(0.75 * self.pen)))
        near = cv2.dilate(foreign.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        take = near & (firm[y0:y1, x0:x1] | (self.body[y0:y1, x0:x1] > 0.02)) & (lab[y0:y1, x0:x1] != k)
        # never across a gap: only what hangs together with the way itself
        n2, cl2 = cv2.connectedComponents((take & ink).astype(np.uint8), connectivity=8)
        ids = np.unique(cl2[foreign & (cl2 > 0)])
        keep = np.isin(cl2, ids[ids > 0]) | (take & ~ink & near)
        lab[y0:y1, x0:x1][keep] = k

    def _assign_marks(self) -> None:
        """Which letter every detached mark belongs to: ``mark_owner[mark id]`` is a letter index,
        or ``-2 - k`` for the apostrophe at boundary k (``apos_mark[k]`` is then the mark)."""
        self.mark_owner: dict[int, int] = {}
        self.apos_mark: dict[int, int] = {}
        free = {m["id"]: m for m in self.mark_list}
        for k in sorted(self.apos):
            near = [m for m in free.values() if abs(m["cx"] - self.edges[k]) < 0.9 * XH]
            if near:
                m = min(near, key=lambda m: abs(m["cx"] - self.edges[k]))
                self.apos_mark[k] = m["id"]
                self.mark_owner[m["id"]] = -2 - k
                del free[m["id"]]
        mids = [0.5 * (self.edges[k] + self.edges[k + 1]) for k in range(self.n)]
        dotted = lambda k: self.chars[k] in DOTTED or self.chars[k] == "І"

        def flagged(k: int) -> bool:  # a letter whose top stroke is often written separately
            return self.chars[k] in "бБ" or (self.chars[k].isupper() and self.chars[k] not in DOTTED)

        def headed(k: int) -> bool:  # a small letter with a tall loop, whose head may stand apart from the rest
            return self.chars[k] in "вфВФ"

        def off(m: dict, k: int) -> float:
            """How far the mark lies from where letter k would have it."""
            if headed(k):  # the head of a tall loop stands over its letter
                return abs(m["cx"] - (mids[k] + 0.15 * XH))
            if flagged(k):  # a flag or roof starts over its letter and runs on to the right
                return abs(m["x0"] - (self.edges[k] + 0.55 * (self.edges[k + 1] - self.edges[k])))
            return abs(m["cx"] - (mids[k] + 0.25 * XH))  # dots sit a little to the right of their letters

        wants = [k for k in range(self.n) if dotted(k) or flagged(k) or headed(k)]
        have: dict[int, int] = {}
        last = 0
        for m in sorted(free.values(), key=lambda m: m["cx"]):
            # marks keep the order of their letters; a letter that has its dots (an «ї» two, an «і»
            # one) lets the next mark go to its neighbour («ії»: one dot, then two)
            full = lambda k: dotted(k) and have.get(k, 0) >= (2 if self.chars[k] in "їЇ" else 1)
            cands = [k for k in wants if k >= last and off(m, k) < 1.6 * XH]
            if cands:
                k = min(cands, key=lambda k: off(m, k) + (0.9 * XH if full(k) else 0.0))
                last = k
                have[k] = have.get(k, 0) + 1
            else:
                k = min(range(self.n), key=lambda k: abs(mids[k] - m["cx"]))
                small = max(m["x1"] - m["x0"], m["y1"] - m["y0"]) < 0.6 * XH
                if small and not (self.chars[k] in TALL or self.chars[k].isupper()):
                    # a dot far from every letter that has one (the writer put it in the wrong
                    # place): it belongs to no letter, and the letter it was meant for stays
                    # undotted.  (Over a tall letter it is a bit of that letter's head.)
                    k = -1
            self.mark_owner[m["id"]] = k

    def starved(self) -> list[int]:
        """Letters that must not be reused because their ink is not what the letter is.  Letters
        that own far less ink than lies in their stretch of the word: something went wrong with
        the boundaries around them, and using such a "letter" would drop it from the word that is
        being written.  (Checked for every word when the library is built.)"""
        if self._starved is not None:
            return self._starved
        lab = self.labels()
        H, W = self.ink.shape
        out = self._starved = []
        # ... and letters that own ink no such letter has: a letter that does not reach under the
        # line with a tail far under it (the loop of a neighbour that nobody could tell apart, a
        # stroke where the pen was dragged off the paper: «слово» came out with a line hanging
        # from its first «о»)
        deep = (self.body > 0.15) & (np.arange(H)[:, None] > (self.base_a + self.base_b * np.arange(W))[None, :] + 0.75 * XH)
        for k, ch in enumerate(self.chars):
            own = int(((lab == k) & self.ink).sum())
            base = self.base_at(0.5 * (self.edges[k] + self.edges[k + 1]))
            r0, r1 = int(max(0, base - 1.6 * XH)), int(min(H, base + 0.3 * XH))
            span = int(self.ink[r0:r1, self.edges[k]: self.edges[k + 1]].sum())
            if own < max(60 if ch == "-" else 120, 0.4 * span):
                out.append(k)
            elif ch not in DESCENDERS and int((deep & (lab == k)).sum()) >= 30:
                # (the soft rim of a neighbour's loop that lies in this letter's stretch is not such ink;
                # the round of a «б» or an «о» written large may sink half a letter's height: that is its own)
                other = (self.ink & (lab != k) & (lab >= 0)).astype(np.uint8)
                rim = cv2.dilate(other, np.ones((13, 13), np.uint8)) > 0
                if int((deep & (lab == k) & ~rim).sum()) >= 30:
                    out.append(k)
        return out

    def breve(self, k: int) -> tuple[float, np.ndarray | None]:
        """The mark over letter ``k`` (an «й»): how dark it is against the strokes of its letter,
        and where it is.  His breve is a stroke like any other (1.1 - 1.4 of the letter's level in
        «його», «ймовірність»); written in passing it is a pale smear (0.3 in «ймовірності» of
        page W4, "a bit blurry" - the user).  (1.0, None) if the letter has no mark of its own."""
        where = np.zeros(self.marks.shape, bool)
        for mid, owner in self.mark_owner.items():
            if owner == k:
                where |= self.marks == mid
        level = self.dark[k] if k < len(self.dark) else 0.0
        if int(where.sum()) < 12 or level <= 0:
            return 1.0, None
        return float(np.percentile(self.up[where], 90)) / level, where

    def piece(self, k0: int, k1: int) -> np.ndarray:
        """Ink of letters k0..k1-1 (with their dots, and with the apostrophes between them)."""
        lab = self.labels()
        sel = (lab >= k0) & (lab < k1)
        marks = np.zeros(lab.shape, bool)
        for k in self.apos_mark:
            if k0 < k < k1:
                marks |= lab == -2 - k
        sel |= marks
        img = np.where(sel, self.up, 0.0).astype(np.float32)
        for k in range(k0, k1):
            if self.chars[k] in "йЙ":
                # a pale breve is written a little more firmly (what is blurred stays soft: such a
                # letter also costs more, so that a clear one is taken where there is one)
                pale, where = self.breve(k)
                if where is not None and pale < BREVE_FIRM:
                    img[where] *= float(min(BREVE_GAIN, BREVE_FIRM / max(pale, 1e-3)))
        # what is left of a neighbour's stroke along the boundary (a bit of its soft edge) is not ink
        n, cl, stats, _ = cv2.connectedComponentsWithStats((img > 0.06).astype(np.uint8), connectivity=8)
        if n > 2:
            peak = np.zeros(n, np.float32)
            np.maximum.at(peak, cl.ravel(), img.ravel())
            drop = (peak < 0.45) | (stats[:, cv2.CC_STAT_AREA] < 14)
            drop[0] = False
            drop[np.unique(cl[marks])] = False  # (an apostrophe is small and may be faint: it is a symbol, not dirt)
            if drop.any():
                img[drop[cl]] = 0.0
        return img

    def zone_edge(self, img: np.ndarray, side: str, x_ref: float, down: float = ZONE_DOWN) -> int | None:
        """Leftmost / rightmost ink column of a piece inside the joining band (``down``: how far
        under the line the band reaches)."""
        base = self.base_at(x_ref)
        z0, z1 = int(max(0, base - ZONE_UP)), int(min(img.shape[0], base + down + 1))
        cols = np.where((img[z0:z1] > 0.3).any(0))[0]
        if not len(cols):
            cols = np.where((img > 0.3).any(0))[0]
            if not len(cols):
                return None
        return int(cols.min()) if side == "left" else int(cols.max()) + 1


def _connection(sm: np.ndarray, i: int, reach: float = 0.75 * XH, tol: float = 3.0) -> tuple[int, int]:
    """The part of a traced stroke around index ``i`` that is the connection between two letters:
    it ends where the stroke turns back (there a stroke of a letter begins) and is never longer
    than ``reach`` to either side.  Returns (first index, one past the last)."""
    n = len(sm)
    i = int(np.clip(i, 0, n - 1))
    out = []
    for step in (-1, 1):
        hi = lo = float(sm[i])
        j = i
        rising = falling = True
        while 0 <= j + step < n and abs(j + step - i) <= reach:
            v = float(sm[j + step])
            hi, lo = max(hi, v), min(lo, v)
            rising = rising and v >= hi - tol  # still going up (seen in the direction of walking)
            falling = falling and v <= lo + tol
            if not (rising or falling):
                break
            j += step
        out.append(j)
    return out[0], out[1] + 1


def _stroke_run(col: np.ndarray, row: int, pen: float) -> tuple[int, int] | None:
    """The rows (first, last) a joining stroke covers in one column of the ink image, with its soft
    edge: the run of ink through ``row`` (or the nearest one within a stroke's width).  None if
    there is no ink there, or more of it than one stroke (the cut passes through a letter)."""
    H = len(col)
    for thr in (0.06, 0.3):  # (with the soft edge if that is one stroke; else the firm ink alone)
        on = col > thr
        r = int(np.clip(row, 0, H - 1))
        if not on[r]:
            lo = max(0, r - int(pen))
            near = np.nonzero(on[lo:r + int(pen) + 1])[0]
            if not len(near):
                continue
            r = lo + int(near[np.argmin(np.abs(near + lo - r))])
        a = b = r
        while a > 0 and on[a - 1]:
            a -= 1
        while b < H - 1 and on[b + 1]:
            b += 1
        if b - a + 1 <= 2.5 * pen:
            return a, b
    return None


def _half_path(cost: np.ndarray, c: int, r: int, step: int, lo: int, hi: int) -> list[tuple[int, int]]:
    """Cheapest path from (r, c) to the top (step -1) or bottom (step +1) edge that never turns
    back vertically; it may run sideways inside a row.  Returns, for every row starting at r, the
    columns (first, last) the path occupies."""
    H = cost.shape[0]
    HSTEP = 0.06
    n = hi - lo
    idx = np.arange(n)
    pull = 0.004 * np.abs(idx - (c - lo))  # where nothing is in the way the path stays at the cut
    d = np.full(n, 1e9, np.float64)
    d[int(np.clip(c - lo, 0, n - 1))] = 0.0
    srcs = []
    rows = range(r, -1, -1) if step < 0 else range(r, H)
    first = True
    for y in rows:
        row = cost[y, lo:hi].astype(np.float64) + pull
        if not first:
            d = d + row
        first = False
        P = np.cumsum(row + HSTEP)
        q = d - P
        run = np.minimum.accumulate(q)
        s_right = np.maximum.accumulate(np.where(q <= run, idx, 0))
        right = run + P
        Pr = np.cumsum((row + HSTEP)[::-1])
        qr = d[::-1] - Pr
        runr = np.minimum.accumulate(qr)
        s_left = (n - 1) - np.maximum.accumulate(np.where(qr <= runr, idx, 0))[::-1]
        left = (runr + Pr)[::-1]
        take = left < right
        d = np.where(take, left, right)
        srcs.append(np.where(take, s_left, s_right))
    x = int(np.argmin(d))
    out = []
    for src in reversed(srcs):
        s = int(src[x])
        out.append((min(s, x) + lo, max(s, x) + lo))
        x = s
    return out[::-1]


@dataclass
class Unit:
    src: Source
    k0: int  # letters k0 .. k1-1 of the source word
    k1: int

    @property
    def seen(self) -> "Unit":
        """The piece as the planner reads it (``as_seen``): itself, unless a cut of its word was moved."""
        was = self.src.seen
        return self if was is self.src else Unit(was, self.k0, self.k1)

    @property
    def left(self) -> Boundary | None:
        """How the piece begins: a boundary inside the source word, the stroke the word begins with, or None."""
        return self.src.bounds[self.k0]

    @property
    def right(self) -> Boundary | None:
        return self.src.bounds[self.k1]

    def text(self) -> str:
        return "".join(self.src.chars[self.k0:self.k1])


STUB_TRACE = 0.2 * XH  # a traced joining stroke shorter than this is no stroke to speak of
WORD_END_HIGH = 0.35  # x-heights over the line: no higher does the last stroke of his words end
STUB_DEPTH = 0.25 * XH  # what hangs deeper than this under the line at the start of a piece is no foot
FOOT_DEPTH = 0.14 * XH  # ... and down to here under the line a letter's own feet may reach
APOS_CLEAR = 0.1 * XH  # air between an apostrophe and the letters beside it, at its height
APOS_ABOVE = 0.08 * XH  # ... and how far above and below the mark the letters are looked at


class MissingMark(Exception):
    """A mark of the word (an apostrophe) could not be written: the word is not written at all then."""


class LostLetter(Exception):
    """A piece turned out to hold (almost) no ink: writing the word with it would drop letters."""

    def __init__(self, unit: "Unit"):
        super().__init__(f"{unit.src.text} [{unit.k0}:{unit.k1}] has no ink")
        self.unit = unit


class Collision(Exception):
    """Two neighbouring pieces came to lie on top of each other: the word would not be readable there."""

    def __init__(self, left: "Unit", right: "Unit", pixels: int):
        super().__init__(f"{left.src.text} [{left.k0}:{left.k1}] and {right.src.text} [{right.k0}:{right.k1}] "
                         f"overlap by {pixels} px")
        self.pair = (left.src.index, left.k1, right.src.index, right.k0)


@dataclass
class Seam:
    mode: str  # join | gap | touch | lead | apos
    xp: int | None = None  # column of the left piece's source at which its ink ends
    xu: int | None = None  # column of the right piece's source at which its ink starts
    gap: float = 0.0
    dy: float = 0.0  # rows by which the left stroke is higher than the right one at the seam


class WordSynth:
    LEVEL = (0.72, 1.4)  # how far a piece may be darkened or paled to the level of its word (None: not at all)
    CLASH = 120  # px of ink of two neighbouring pieces on top of each other (away from their seam) that is too much:
    # over all words of the user's thirty problems the largest is 31, 568 of 575 seams have none; a «п» set
    # into the «а» before it (see ``Source._boundary``) had several hundred

    def __init__(self, lib: Library, rng: np.random.Generator, without: tuple[str, ...] = ()):
        """``without``: pages whose words must not be used (for tests of the assembly itself)."""
        self.lib = lib
        self.rng = rng
        self.sources: list[Source] = []
        for gs in lib.words.values():
            for g in gs:
                if g.source == "synth" or g.meta.get("assembled") or g.origin.split("/")[0] in without:
                    continue
                s = Source(g, 0)
                if s.ok:
                    s.load()
                if s.ok:
                    s.index = len(self.sources)
                    self.sources.append(s)
                    was = as_seen(g)
                    if was is not None:  # (a cut of this word was moved in the window)
                        t = Source(was, s.index)
                        if t.ok:
                            t.load()
                        if t.ok:
                            s.seen = t
        self.index: dict[str, list[tuple[int, int]]] = {}
        for s in self.sources:
            for k, ch in enumerate(s.chars):
                if k not in s.seen.bad:
                    self.index.setdefault(ch, []).append((s.index, k))
        self.letters = {ch: len(v) for ch, v in self.index.items()}
        self.symbols = None  # Synth (not used for words any more; kept for the pipeline)
        self._apos: list[tuple[np.ndarray, float]] | None = None
        self._apos_from: list[tuple[str, int]] = []  # ... and where each comes from: (written word, its boundary)
        self._taken: list | None = None  # while a word is put together: what chance decides, in order (``assemble``)
        self._again: list | None = None  # ... and what it decided when the word was put together before
        self._over_cache: dict[tuple[int, int, str], float] = {}
        self.used: dict[tuple[int, int], int] = {}  # how often every source letter has been written already
        self.banned: set[tuple[int, int, int, int]] = set()  # pairs of pieces that came out on top of each other
        self.made: list[Glyph] = []  # every word assembled so far, in the order of writing
        self.debug: list | None = None  # set to a list to collect, per assembled word, its pieces as placed
        # the writer's habits: after which letters the pen stays on the paper, before which
        # letters it arrives joined, and how far apart two letters stand when it was lifted
        after: dict[str, list[float]] = {}
        before: dict[str, list[float]] = {}
        self.pair_gaps: dict[tuple[str, str], list[float]] = {}
        self.lift_gaps: list[float] = []
        for s in (r.seen for r in self.sources):
            for k in range(1, s.n):
                a, b = s.chars[k - 1].lower(), s.chars[k].lower()
                if k in s.apos or "-" in (a, b):
                    continue
                bd = s.bounds[k]
                joined = bd.kind != "lift"
                for table, key in ((after, a), (before, b)):
                    v = table.setdefault(key, [1.0, 2.0])
                    v[0] += joined
                    v[1] += 1
                if bd.kind == "lift" and 0 <= bd.xb - bd.xa < 0.6 * XH:
                    self.pair_gaps.setdefault((a, b), []).append(float(bd.xb - bd.xa))
                    self.lift_gaps.append(float(bd.xb - bd.xa))
        darks = [d for s in self.sources for d in s.seen.dark if d > 0]
        self.dark_ref = float(np.median(darks)) if darks else 1.5
        self.p_after = {c: v[0] / v[1] for c, v in after.items()}
        self.p_before = {c: v[0] / v[1] for c, v in before.items()}
        if not self.lift_gaps:
            self.lift_gaps = [0.12 * XH]

    # ---- what can be written ---------------------------------------------------------------
    def can_write(self, word: str) -> tuple[bool, str]:
        missing = sorted({ch for ch in word if ch not in APOSTROPHES and ch not in self.letters})
        if missing:
            return False, "no handwriting for the letter(s) " + ", ".join(missing)
        if any(ch in APOSTROPHES for ch in word) and self._apostrophe() is None:
            return False, "no handwriting for the apostrophe"
        return True, ""

    # ---- search ----------------------------------------------------------------------------
    def _unit_cost(self, u: Unit, i: int, j: int, n: int) -> float:
        u = u.seen
        s = u.src
        c = 0.35 + 0.3 * (1.0 - min(s.g.quality, 1.0)) + (0.7 if s.g.source != "template" else 0.0)
        if s.g.meta.get("sharp", 1.0) < 0.19:
            c += 0.8  # a word that is blurred in its photo: its letters stand out as rough among sharp ones
        c += float(self.rng.uniform(0.0, 0.08))
        # no two words of a page are written alike: a piece that was used already costs more
        c += 0.3 * min(max(self.used.get((s.index, k), 0) for k in range(u.k0, u.k1)), 3)
        if s.n == 1:
            # a letter written on its own (half as large again, and made to stand alone) inside a word:
            # only where nothing else will do («хоча», «стрільці» read as if they began with capitals)
            c += 1.4
        for f in s.fit[u.k0:u.k1]:
            c += min(max(f - 0.55, 0.0) * 1.2, 1.5)  # a letter that looks unlike its other instances
        for d in s.dark[u.k0:u.k1]:
            c += 3.0 * float(np.clip((0.88 * self.dark_ref - d) / self.dark_ref, 0.0, 0.5))  # pale, smeared ink
        for k in range(u.k0, u.k1):
            if s.chars[k] in "йЙ":
                c += 2.0 * float(np.clip((0.75 - s.breve(k)[0]) / 0.75, 0.0, 1.0))  # an «й» whose breve is a pale smear
        # a word that was out of focus in its photo (near the fold) stays soft even when restored
        c += 3.0 * float(np.clip((0.25 - float(s.g.meta.get("sharp", 0.27))) / 0.25, 0.0, 0.3))
        if i == 0 and u.k0 > 0:  # a piece from the middle of a word starts the new word ...
            b = u.left
            c += {"lift": 0.15, "fused": 1.5}.get(b.kind, 1.2)
            if self._hookless(u):
                c += HOOKLESS
            if b.kind == "join" and not b.open and b.ys is not None and entry_kind(s.chars[u.k0]) == "top":
                # The stroke that reached it can be taken away as far as it was traced.  If that ends
                # low, the rest - the steep part up to the top of the first stem - stays in front of
                # the letter (the long stroke before the «т» of «третього»), or IS its first stem
                # (an «ш» that came out with two): the lower the trace ends, the worse.
                c += 1.5 * max(0.0, 0.8 - float(b.ys[-1]) / XH)
            elif b.kind == "join" and not b.open and entry_kind(s.chars[u.k0]) == "oval":
                c += 0.6  # ... and a round is left with a spur where the stroke ran into it
        if j == n and u.k1 < s.n:  # ... or ends it: a stroke that leaves high looks like the start of a letter
            b = u.right
            if self._left_low(s, u.k1):
                c += 1.6  # at the end of a word such an «о» reads as an «а» («слова» for «слово»)
            else:
                c += {"lift": 0.15, "fused": 1.5}.get(b.kind, 0.9 if b.high_start else 0.5)
                if b.kind == "join" and b.ys is not None and not b.high_start and s.chars[u.k1 - 1] not in LOOPED:
                    # a stroke that has already risen high where the letter is cut off ends the word
                    # with its tip in the air
                    h_cut = float(b.ys[int(np.clip(b.cut - b.xa, 0, len(b.ys) - 1))])
                    c += 1.2 * max(0.0, h_cut / XH - 0.3)
        if i > 0 and u.k0 == 0:
            c += 0.25  # a word-initial letter inside a word
        if j < n and u.k1 == s.n:
            c += 0.25  # a word-final letter inside a word
        return c

    @staticmethod
    def _left_low(s: Source, k: int) -> bool:
        """Is the letter before boundary k one that he normally leaves at the top (о, ю, б, в, ь, ф) but
        left along the line this time - closing the oval and running on down its right side, as he
        writes an «а»?  Next to the letter it was written for it is read from the context; at the end
        of a word or before another letter it is an «а»."""
        b = s.bounds[k]
        return b is not None and b.kind == "join" and not b.open and exit_kind(s.chars[k - 1]) == "high"             and float(b.ys[0]) < 0.25 * XH

    @staticmethod
    def _hookless(u: Unit) -> bool:
        """Does the piece begin with an л, м or я that was written after a у, д or з?  Such a letter
        has no hook of its own: its first stroke is the one coming up from the loop.  After any
        other letter it stands there as a single peak («гл» came out looking like an «и»)."""
        return u.k0 > 0 and entry_kind(u.src.chars[u.k0]) == "hook" and exit_kind(u.src.chars[u.k0 - 1]) == "loop"

    def _seam_cost(self, p: Unit, u: Unit, apos: bool, a: str, b: str) -> float:
        """How unnatural it is to let unit ``u`` follow unit ``p`` (``a``, ``b``: the two letters that meet)."""
        p, u = p.seen, u.seen
        A, B = p.right, u.left
        lk = A.kind if A is not None else "lift"
        rk = B.kind if B is not None else "lift"
        c = (1.5 if lk == "fused" else 0.0) + (1.5 if rk == "fused" else 0.0)
        if (p.src.index, p.k1, u.src.index, u.k0) in self.banned:
            c += 50.0
        if A is None and p.k1 == p.src.n and not apos:
            c += 0.5  # a letter that ended a word with no stroke leading on: whatever follows stands apart
        if apos:
            # the mark needs room at ITS height: a tall letter whose head leans over the gap (a «в»,
            # a «б») pushes it away - the letters then stand far apart; one that leaves room is better
            need = self._over(p.src, p.k1 - 1, "right") + self._over(u.src, u.k0, "left") \
                + self._apos_width() + 2 * APOS_CLEAR - max(self._gap(a, b), 0.28 * XH)
            c += 1.5 * max(0.0, min(need, 2.0 * XH)) / XH
            return c + 0.2 + (0.4 if lk == "join" else 0.0) + (0.4 if rk == "join" else 0.0)
        expected = self.p_after.get(a, 0.5) * self.p_before.get(b, 0.5)  # would the writer join these two?
        nxt = p.src.chars[p.k1] if p.k1 < p.src.n else ""
        prv = u.src.chars[u.k0 - 1] if u.k0 > 0 else ""
        same_next = nxt == u.src.chars[u.k0]
        same_prev = prv == p.src.chars[p.k1 - 1]
        # the left piece ends in a stroke written towards ``nxt``, the right one starts with a stroke
        # that came from ``prv``: are those the kinds of letters they now meet?
        if nxt and not same_next:
            c += 0.12 if entry_kind(nxt) == entry_kind(b) else 0.45
        if exit_kind(a) != "loop" and self._hookless(u):
            c += HOOKLESS
        if prv and not same_prev:
            c += 0.12 if exit_kind(prv) == exit_kind(a) else 0.45
        # Two joins of this hand make another letter when their halves come from different words:
        # the arm of a «к» run into a foreign oval is a «ю» («карточок» read «юрточок»), an «о»
        # run into a foreign «к» is a «ж» («окремих» read «жремих»).  Such a pair is taken as he
        # wrote it wherever he did.
        if (a == "к" and entry_kind(b) == "oval" and not same_next) or                 (b == "к" and exit_kind(a) == "high" and not same_prev):
            c += CONFUSABLE
        if p.k1 < p.src.n and not same_next and self._left_low(p.src, p.k1):
            c += 1.0  # an «о» left along the line, before a letter it was not written for: reads as an «а»
        if lk == "lift" and A is not None and A.tail is not None:
            c += 0.4  # the letter ran out in a hairline towards its old neighbour: cut short, it ends bluntly
        if lk == "join" and A.loose:
            # a stroke that hangs in the air behind its letter: before the letter it was written
            # towards that is how he writes, before another one it is a dash in the word, or (taken
            # out) the two letters stand apart
            c += 0.9
        if lk == "join" and rk == "join" and self._strokes_meet(A, B):
            overlap = min(A.ymax, B.ymax) - max(A.ymin, B.ymin)
            c += 0.2 + 0.5 * abs(A.slope - B.slope)
            if overlap < 0.12 * XH:
                c += 0.25 + 1.5 * (0.12 * XH - overlap) / XH
            # a stroke that was written towards (or came from) another height leaves a stray hook
            # (the end of a stroke that hangs in the air was written towards nothing)
            if not B.open:
                c += 0.7 * abs(float(A.ys[0] - B.ys[0])) / XH
            if not A.open:
                c += 0.7 * abs(float(A.ys[-1] - B.ys[-1])) / XH
            return c
        if lk == "lift" and rk == "lift":
            if A is not None and A.under:  # joined through the loop below the line: nothing unusual
                return c + 0.3
            return c + 0.15 + 1.0 * expected
        c += 0.55 + 0.6 * expected
        if lk == "join":  # the stroke of the left piece ends where its old neighbour began: is the new one there?
            # (a right piece that brings a stroke of its own loses it: its letter is met where that stroke ran into it)
            h = float(B.ys[-1]) if rk == "join" else u.src.edge_height(u.k0, "left")
            if h is not None:
                c += 0.8 * abs(float(A.ys[min(len(A.ys) - 1, int(0.4 * XH))]) - h) / XH
            if rk == "join":
                c += 0.3
        return c

    def _apos_band(self) -> tuple[float, float] | None:
        """Heights above the line between which the writer's apostrophes stand (with a margin)."""
        if self._apos is None:
            self._apostrophe()
        if not self._apos:
            return None
        return (min(h for _, h in self._apos) - APOS_ABOVE, max(h + c.shape[0] for c, h in self._apos) + APOS_ABOVE)

    def _apos_width(self) -> float:
        if self._apos is None:
            self._apostrophe()
        return float(np.median([c.shape[1] for c, _ in self._apos])) if self._apos else 0.0

    def _over(self, s: Source, k: int, side: str) -> float:
        """How far letter ``k`` of a written word reaches, at the height where an apostrophe stands,
        beyond its own body on that side (pixels; very negative: it has no ink up there)."""
        key = (s.index, k, side)
        v = self._over_cache.get(key)
        if v is None:
            v = -1e6
            band = self._apos_band()
            ys, xs = np.nonzero((s.labels() == k) & s.ink)
            if band is not None and len(xs):
                h = s.base_a + s.base_b * xs - ys
                high = (h >= band[0]) & (h <= band[1])
                body = (h > 0.1 * XH) & (h < 0.8 * XH)
                if high.any() and body.any():
                    v = float(xs[high].max() - xs[body].max()) if side == "right" else float(xs[body].min() - xs[high].min())
            self._over_cache[key] = v
        return v

    def plan(self, chars: list[str], apos: set[int], avoid=None) -> list[Unit] | None:
        """Cheapest way to cover the characters with runs of letters from harvested words.
        ``avoid``: a written word (or several) that must not be used as a source."""
        skip = () if avoid is None else (tuple(avoid) if isinstance(avoid, (list, tuple, set)) else (avoid,))
        n = len(chars)
        K = 10
        frontier: list[list[tuple]] = [[] for _ in range(n + 1)]  # (cost, unit, back pointer)
        frontier[0] = [(0.0, None, None)]
        for i in range(n):
            if not frontier[i]:
                continue
            prevs = sorted(frontier[i], key=lambda t: t[0])[:K]
            frontier[i] = prevs
            cands: list[tuple[int, Unit]] = []
            singles: list[Unit] = []
            for si, k in self.index.get(chars[i], ()):
                s = self.sources[si]
                was = s.seen  # (what may be taken of a word is what could be taken before a cut of it was moved)
                if any(s.g is a for a in skip) or k in was.tied:
                    continue
                L = 0
                while i + L < n and k + L < s.n and s.chars[k + L] == chars[i + L] and (k + L) not in was.bad \
                        and (L == 0 or ((k + L) in s.apos) == ((i + L) in apos)):
                    L += 1
                    if (k + L) in was.tied:
                        continue  # the word is not taken apart here: a longer piece or none
                    if L == 1:
                        singles.append(Unit(s, k, k + 1))
                    else:
                        cands.append((i + L, Unit(s, k, k + L)))
            if len(singles) > 60:
                scored = sorted(((self._unit_cost(u, i, i + 1, n), id(u), u) for u in singles), key=lambda t: t[:2])
                singles = [t[2] for t in scored[:60]]
            cands += [(i + 1, u) for u in singles]
            a = chars[i - 1].lower() if i else ""
            b = chars[i].lower()
            for j, u in cands:
                base = self._unit_cost(u, i, j, n)
                best = None
                for entry in prevs:
                    c = entry[0] + base
                    if entry[1] is not None:
                        c += self._seam_cost(entry[1], u, i in apos, a, b)
                    if best is None or c < best[0]:
                        best = (c, u, entry)
                frontier[j].append(best)
        if not frontier[n]:
            return None
        entry = min(frontier[n], key=lambda t: t[0])
        seq = []
        while entry is not None and entry[1] is not None:
            seq.append(entry[1])
            entry = entry[2]
        return seq[::-1]

    # ---- how two pieces meet ---------------------------------------------------------------
    @staticmethod
    def _strokes_meet(a: Boundary, b: Boundary) -> bool:
        """Do two joining strokes pass at a common height (so that they can be cut there and joined)?"""
        return min(a.ymax, b.ymax) - max(a.ymin, b.ymin) >= 0.1 * XH

    def _gap(self, a: str, b: str) -> float:
        """The distance the writer leaves between these two letters when he lifts the pen between them."""
        vals = self.pair_gaps.get((a, b), [])
        if self._again is not None:
            # a word put together AGAIN: the gap of the first time - or, where there was none then,
            # the usual one; the generator is not asked
            g = self._chance_again("gap", a, b)
            if g is None:
                g = next((float(d[3]) for d in self._again if d[0] == "usual" and list(d[1:3]) == [a, b]), None)
            if g is None:
                g = self._usual_gap(a, b)
        else:
            if len(vals) >= 2:
                g = float(np.median(vals)) + float(self.rng.normal(0, 1.5))
            else:
                g = float(np.quantile(np.sort(np.asarray(self.lift_gaps)), float(self.rng.uniform(0.35, 0.65))))
            g = float(np.clip(g, 1.0, 0.35 * XH))
        if self._taken is not None:
            self._taken.append(["gap", a, b, g])
        return g

    def _usual_gap(self, a: str, b: str) -> float:
        """``_gap`` without chance: the middle of what he leaves between these two letters."""
        vals = self.pair_gaps.get((a, b), [])
        g = float(np.median(vals)) if len(vals) >= 2 else float(np.quantile(np.sort(np.asarray(self.lift_gaps)), 0.5))
        return float(np.clip(g, 1.0, 0.35 * XH))

    def _chance_again(self, kind: str, *key):
        """What chance decided of this kind (for these two letters) when the word was put together
        before - each decision is handed out once -, or None."""
        for i, d in enumerate(self._again):
            if d[0] == kind and (kind != "gap" or list(d[1:3]) == list(key)):
                del self._again[i]
                return float(d[3]) if kind == "gap" else (str(d[1]), int(d[2]))
        return None

    def _apostrophe(self) -> tuple[np.ndarray, float] | None:
        """(ink of an apostrophe the writer wrote, height of its lowest ink above the baseline)."""
        if self._apos is None:
            self._apos = []
            self._apos_from = []
            for s in (r.seen for r in self.sources):
                if not s.apos_mark:
                    continue
                lab = s.labels()
                for k in s.apos_mark:
                    ys, xs = np.where((lab == -2 - k) & (s.up > 0.05))
                    if len(xs) < 20:
                        continue
                    crop = np.where(lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1] == -2 - k,
                                    s.up[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 0.0).astype(np.float32)
                    self._apos.append((crop, float(s.base_at(xs.mean()) - ys.max())))
                    self._apos_from.append((s.g.origin, int(k)))
        if not self._apos:
            return None
        if self._again is not None:  # (a word put together again: the mark of the first time; see ``_gap``)
            name = self._chance_again("apos")
            i = self._apos_from.index(name) if name in self._apos_from else len(self._apos) // 2
        else:
            i = int(self.rng.integers(len(self._apos)))
        if self._taken is not None:
            self._taken.append(["apos", *self._apos_from[i]])
        return self._apos[i]

    @staticmethod
    def _match(a: Boundary, b: Boundary, low: bool = False) -> tuple[int, int, float]:
        """Where to cut two joining strokes so that they meet: (column in the left piece's source,
        column in the right piece's source, how much higher the left stroke is there).
        ``low``: the right letter is an л, м or я - the stroke that runs along the line and rises
        into it IS its left leg, so all of it that lies on the letter's side of the reviewed cut
        is kept, and the letter before is cut where its own stroke is nearest to that height.
        (Matched half-way up, the leg was replaced by the exit stroke of the letter before, or
        began inside that letter's bowl: the «л» of «влучення» shrank to one stroke, «вучення».)"""
        lo, hi = max(a.ymin, b.ymin), min(a.ymax, b.ymax)
        if low and len(b.ys) >= 6:
            ib = int(np.clip(b.cut - b.xa, 2, len(b.ys) - 3))
            if float(b.ys[ib]) <= 0.3 * XH:  # (a stroke that passes the cut high up is no leg from the line)
                xs = np.arange(a.xa, a.xb)
                ia = int(np.argmin(np.abs(a.ys - b.ys[ib]) + 0.03 * np.abs(xs - a.cut)))
                ia = int(np.clip(ia, min(2, len(xs) - 1), max(len(xs) - 3, 0)))
                return int(xs[ia]), int(b.xa + ib), float(a.ys[ia] - b.ys[ib])
        xs_a = np.arange(a.xa, a.xb)
        xs_b = np.arange(b.xa, b.xb)
        da = np.gradient(a.ys) if len(a.ys) > 1 else np.zeros(1)
        db = np.gradient(b.ys) if len(b.ys) > 1 else np.zeros(1)
        if hi <= lo:
            levels = [0.5 * (lo + hi)]
        elif low:
            levels = [lo + f * (hi - lo) for f in (0.08, 0.16, 0.24)]
        else:
            levels = list(np.linspace(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), 7))
        usual = 0.5 * ((a.xb - a.xa) + (b.xb - b.xa))  # how long a connection normally is
        best = None
        for h in levels:
            ia = int(np.argmin(np.abs(a.ys - h) + 0.03 * np.abs(xs_a - a.cut)))
            ib = int(np.argmin(np.abs(b.ys - h) + 0.03 * np.abs(xs_b - b.cut)))
            dy = float(a.ys[ia] - b.ys[ib])
            # stay clear of the ends of the strokes, where they run into the letters
            edge = sum(max(0.0, 5 - m) for m in (ia, len(xs_a) - 1 - ia, ib, len(xs_b) - 1 - ib))
            length = (ia + 1) + (len(xs_b) - ib)
            score = 3.0 * abs(float(da[ia] - db[ib])) + abs(dy) / 6.0 + 0.15 * edge + 0.03 * abs(length - usual)
            if best is None or score < best[0]:
                best = (score, int(xs_a[ia]), int(xs_b[ib]), dy)
        return best[1], best[2], best[3]

    def _seam(self, p: Unit, u: Unit, apos: bool, a: str, b: str) -> Seam:
        lb, rb = p.right, u.left
        lk = lb.kind if lb is not None else "lift"
        rk = rb.kind if rb is not None else "lift"
        if apos:
            return Seam("apos", gap=max(self._gap(a, b), 0.28 * XH))
        if lk == "join" and rk == "join" and self._strokes_meet(lb, rb):
            xp, xu, dy = self._match(lb, rb, low=entry_kind(b) == "hook")
            return Seam("join", xp, xu, dy=dy)
        if lk == "join":
            # (also two strokes that never pass at one height - one runs along the line, the other
            # came over from the top of an «о»: the right letter is met without its old stroke)
            if u.src.chars[u.k0].isupper():  # a capital inside a word (a word in capitals) stands on its own
                return Seam("gap", gap=0.15 * XH)
            return Seam("touch", xp=lb.xb)
        if lk == "fused":
            # the left letter was cut out of ink it shares with its old neighbour (a «Д» whose loop
            # runs on into an «о»): the next letter stands right at that cut, not a gap away («Д ля»)
            return Seam("touch")
        if lb is not None and lb.under:
            # the loop of the left letter ends where the next letter stood: keep that distance
            gap = float(np.clip(lb.xb - lb.xa, 2.0, 0.9 * XH))
        else:
            gap = self._gap(a, b)
        return Seam("lead" if rk == "join" else "gap", gap=gap)

    # ---- assembly --------------------------------------------------------------------------
    @staticmethod
    def _drop_exit_bar(img: np.ndarray, s: Source, u: Unit) -> int | None:
        """The last letter of the piece shares ink with its old neighbour (a fused cut).  If it
        reaches towards that neighbour with a thin bar above half height, right of its own foot,
        the bar is taken out; returns the column where the foot ends (None: there is no such bar,
        nothing was changed).  Only a small thin piece counts - the half of a roof is not a bar."""
        k = u.k1 - 1
        x_l = int(max(0, s.edges[k]))
        base = float(s.base_at(0.5 * (s.edges[k] + s.edges[k + 1])))
        r0, r1 = int(max(0, base - 0.3 * XH)), int(min(img.shape[0], base + 0.1 * XH))
        low = np.where((img[r0:r1, x_l:] > 0.3).any(0))[0]
        if not len(low):
            return None
        foot = x_l + int(low.max()) + 1
        out = img > 0.15
        out[:, :foot + 2] = False
        out[int(max(0, base - 0.5 * XH)):] = False
        n, cl, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
        total = max(1, int((img[:, x_l:] > 0.15).sum()))
        gone = np.zeros(img.shape, bool)
        for i in range(1, n):
            _, _, w, h, area = (int(v) for v in stats[i])
            if h <= 2.6 * s.pen and 0.15 * XH <= w <= 0.6 * XH and area <= 0.08 * total:
                gone |= cl == i
        if not gone.any():
            return None
        WordSynth._wipe(img, gone)
        return foot

    @staticmethod
    def _entry_top(s: Source, k: int) -> float:
        """How high over the line letter ``k`` of a written word is where it begins: the highest ink
        of its first third of a small letter's width."""
        own = (s.labels() == k) & s.ink
        cols = np.flatnonzero(own.any(0))
        if not len(cols):
            return XH
        x0 = int(cols[0])
        rows = np.flatnonzero(own[:, x0:x0 + int(0.35 * XH) + 1].any(1))
        return float(s.base_at(x0) - rows.min()) if len(rows) else XH

    @staticmethod
    def _parts(img: np.ndarray, least: float = 0.03 * XH * XH) -> int:
        """In how many pieces the ink of a piece is, as the eye sees it (specks and dots apart): a
        stretch paler than a fifth of a stroke is paper, a gap of a pixel is none."""
        m = cv2.morphologyEx((img > 0.22).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        return int((stats[1:, cv2.CC_STAT_AREA] >= least).sum())

    @staticmethod
    def _holes(m: np.ndarray, least: float = 0.04 * XH * XH) -> int:
        """How many pieces of paper the ink of a mask closes in (bowls, loops; a gap of a pixel in
        the ink does not open one, a hole smaller than a pen's tip is none)."""
        closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        paper = cv2.copyMakeBorder(1 - closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
        n, cl, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
        outside = int(cl[0, 0])
        return sum(1 for i in range(1, n) if i != outside and stats[i, cv2.CC_STAT_AREA] >= least)

    @staticmethod
    def _cut_bar(img: np.ndarray, s: Source, u: Unit, over: float | None = None) -> int | None:
        """The last letter of the piece is a в, ь, б cut out of the middle of a word, where it ran
        on to the top of its old neighbour: take that stroke away, back to the bowl it leaves.

        The stroke is followed from its END - the ink of the piece at the cut - through the ink for
        as long as it is one stroke: a front that moves on a pixel at a time and stays as wide as
        a pen.  Where it grows (the bowl) or splits (a loop) the stroke has arrived at its letter.
        That works for a bar that rises slowly as for an upstroke that is nearly upright, and a
        stroke that is hollow (the two rails a ballpoint leaves) is one stroke.

        Nothing is done unless what is found is a bar: at least a third of a letter long, ending
        high over the line (``BAR_END``; with ``over``: higher than that many pixels), begun
        clearly lower, and no more than a third of the letter's ink.  Returns the column where
        the foot of the letter ends afterwards (None: nothing was taken away).

        (Until 2026-12-02 such a bar stayed wherever the letter went: over half of the «м» of
        «навмання», behind every «телевізорів», over the «о» of «трьох» - the user.  The traced
        joining stroke could not be used for it: the trace stops at the first hole in a hollow
        stroke - 3 px of a bar 30 px long - and a boundary where the pen was lifted at the top
        of an upstroke has no trace at all.)"""
        k = u.k1 - 1
        rb = u.right
        if rb is None or rb.open or s.chars[k] not in BOWL:
            return None
        H, W = img.shape
        x_l = int(max(0, s.edges[k]))
        base = float(s.base_at(0.5 * (s.edges[k] + s.edges[k + 1])))
        m = solid(img)  # (pale stretches of a stroke hold together)
        z0, z1 = int(max(0, base - 1.7 * XH)), int(min(H, base + 0.1 * XH))
        cut = int(np.clip(rb.cut, 0, W - 1))
        kernel = np.ones((3, 3), np.uint8)
        # the stroke at the cut (after a lifted pen: the highest ink before it) ...
        seed = None
        for x in range(cut, int(max(x_l, cut - 16)), -1):
            runs = [(a + z0, b + z0) for a, b in _runs(m[z0:z1, x])]
            if rb.kind == "join":
                runs = [r for r in runs if r[0] - 10 <= rb.row <= r[1] + 10]
                runs.sort(key=lambda r: abs(0.5 * (r[0] + r[1]) - rb.row))
            if runs:
                seed = (x, runs[0][0], runs[0][1])
                break
        if seed is None:
            return None
        x_s, a, b = seed
        # ... and its tip: the stroke runs on past the cut for as far as it is this letter's ink
        beyond = m.copy()
        beyond[:, :x_s] = False
        front = np.zeros(img.shape, bool)
        front[a:b, x_s] = True
        seen = front.copy()
        for _ in range(int(XH)):
            new = (cv2.dilate(front.astype(np.uint8), kernel) > 0) & beyond & ~seen
            if not new.any():
                break
            seen |= new
            front = new
        rows_t = np.flatnonzero(front.any(1))
        h_end = base - float(rows_t.mean())
        if h_end < (BAR_END if over is None else max(BAR_HIGH, over)):
            return None
        dist = np.full(img.shape, -1, np.int32)
        dist[front] = 0
        reached = front.copy()
        def across(f: np.ndarray) -> int:
            """How far the front reaches from side to side.  One stroke: its width, whether it is
            full or hollow (the two rails a ballpoint leaves, with paper between them).  Where the
            stroke meets its letter - runs into the side of the bowl, into a loop, a crossing -
            the front goes both ways along the other stroke and reaches further with every step."""
            ys, xs = np.nonzero(f)
            return int(max(xs.max() - xs.min(), ys.max() - ys.min())) + 1

        spans = [across(front)]
        d_stop = None
        ended = False
        wide = 0  # steps in a row on which the front reached further than one stroke does
        for d in range(1, int(2.2 * XH)):
            new = (cv2.dilate(front.astype(np.uint8), kernel) > 0) & m & ~reached
            if not new.any():
                d_stop, ended = d, True  # the stroke ends: a piece of ink on its own
                break
            sp = across(new)
            if d >= 6:
                # (a tip is pointed: the stroke is as wide as a pen at least)
                ref = max(float(np.median(spans[3:])), 0.9 * s.pen)
                # wider for good: the letter.  (For a step or two: a bump - the edge of the next
                # letter of the written word, hanging on the bar.)
                wide = wide + 1 if sp > 1.5 * ref + 2 else 0
                if wide >= 3:
                    # ... which began where the front began to grow: the outer edge of the bowl
                    e = d - 2
                    while e > 6 and d - 2 - e < s.pen and spans[e - 1] > 1.15 * ref + 1:
                        e -= 1
                    d_stop = e
                    break
            dist[new] = d
            reached |= new
            front = new
            spans.append(sp)
        if d_stop is not None and not ended:
            dist[dist >= d_stop] = -1  # (the steps into the bowl are not the bar)
            front = dist == d_stop - 1
        least = (0.3 if over is not None else 0.18) * XH  # (at a word end it was cut on its way up: a stub)
        if d_stop is None or d_stop < least:
            return None
        rows_f = np.flatnonzero(front.any(1))
        h_start = base - float(rows_f.mean()) if len(rows_f) else h_end
        if h_end - h_start < 0.12 * XH:
            return None  # a stroke that does not rise towards its end: no bar (a flag, the bowl itself)
        if h_start > 0.9 * XH:
            return None  # ... or does not come from the bowl: the head of the letter («вас»: its loop)
        ink = img > 0.15
        gone = (dist >= 0) & (dist < d_stop - 4) & ink
        letter = int(ink[:, x_l:].sum())
        if not gone.any() or int(gone.sum()) > 0.34 * max(letter, 1):
            return None
        # A bar leaves the bowl on its right; what comes down into its left is the stem of the
        # letter (an «ь» that leans far over: the top of its stem is the highest ink at the cut).
        r0, r1 = int(max(0, base - 0.8 * XH)), int(min(H, base + 0.1 * XH))
        body = np.flatnonzero((ink & ~gone)[r0:r1, x_l:].any(0))
        cols_f = np.flatnonzero(front.any(0))
        if len(body) and len(cols_f) and float(cols_f.mean()) < x_l + body[0] + 0.45 * (body[-1] - body[0]):
            return None
        # The letter stays whole: in one part, and its bowl closed.  Where the bar leaves the bowl
        # at the very place where the bowl closes (its top comes from the stem, turns down - and
        # the bar goes on up from the turn), the end of the cut would open it: then a little more
        # of the bar stays, a nub at the turn.  (Paper that only the far part of the bar closes
        # in - between bar and stem - is no bowl.)
        firm = 0.3 * float(np.percentile(img[ink], 90))
        parts0 = WordSynth._parts(img)
        holes0 = WordSynth._holes((img > firm) & ~((dist >= 0) & (dist < d_stop - 16)))
        kept = None
        for back in (0, 3, 6, 9, 12):
            end = d_stop - back
            if end - 4 < 0.66 * least:
                break
            trial = img.copy()
            WordSynth._wipe(trial, gone & (dist < end - 4))
            soft = (dist >= end - 4) & (dist < end + 2)
            if soft.any():  # the stroke ends softly where it left the bowl, as a pen stroke does
                ramp = np.clip((dist.astype(np.float32) - (end - 5)) / 6.0, 0.25, 1.0)
                trial[soft] = (trial * ramp)[soft]
            if WordSynth._parts(trial) <= parts0 and WordSynth._holes(trial > firm) >= holes0:
                kept = trial
                break
        if kept is None:
            return None
        img[:] = kept
        r0, r1 = int(max(0, base - 0.3 * XH)), int(min(H, base + 0.1 * XH))
        low = np.flatnonzero((img[r0:r1, x_l:] > 0.3).any(0))
        return x_l + int(low.max()) + 1 if len(low) else None

    @staticmethod
    def _drop_end_specks(img: np.ndarray, s: Source, u: Unit) -> None:
        """A word ends with its last letter: a bit of ink that stands apart low behind it - what the
        cut left of the stroke that began the next letter of the written word - is read as a full
        stop or a comma («перевищує.» with the start of the «м» of «Інтегруємо» behind the «є»:
        the user saw a sentence end there).  It goes, whatever rule should have taken it.

        A full stop stands at the line.  What reaches deep under it is no mark but the loop of a
        «у», «д», «з» (``DEEP``, the depth ``_specks`` counts a mark down to): where the stroke of
        such a letter is pale at the crossing of its loop, the loop is a piece of firm ink of its
        own, low behind the letter - and went as a speck, with it the letter («порядку»)."""
        DEEP = 0.45 * XH
        k = u.k1 - 1
        base = float(s.base_at(0.5 * (s.edges[k] + s.edges[k + 1])))
        small = 0.2 * XH * XH
        r0, r1 = int(max(0, base - 0.35 * XH)), int(min(img.shape[0], base + 0.3 * XH))
        n, cl, stats, cen = cv2.connectedComponentsWithStats((img > 0.1).astype(np.uint8), connectivity=8)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= small] or [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] if n > 1 else []
        low = np.flatnonzero(np.isin(cl[r0:r1], big).any(0))
        edge = int(low.max()) if len(low) else None  # where the letters end on the line
        for i in range(1, n):
            x0, y0, w0, h0, area = (int(v) for v in stats[i])
            if edge is None or i in big or area >= small:
                continue
            if cen[i][1] > base - 0.35 * XH and y0 > base - 0.6 * XH and x0 > edge - 3 and y0 + h0 < base + DEEP:
                blob = cv2.dilate((cl == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                img[blob & ~np.isin(cl, big)] = 0.0
        if u.k1 >= len(s.chars) or entry_kind(s.chars[u.k1].lower()) != "hook":
            return
        # The next letter of the written word was an л, м, я: its hook begins with a short stroke
        # down to the line, right behind this letter, and a pale trace of ink may join the two
        # («перевищує» with the «є» of «застосовуємо»: a knob behind it, a full stop again - found
        # by a proofreader).  What stands there in FIRM ink apart from the letter goes as well.
        ink = img > 0.1
        if not ink.any():
            return
        firm = img > 0.45 * float(np.percentile(img[ink], 90))
        n, cl, stats, cen = cv2.connectedComponentsWithStats(firm.astype(np.uint8), connectivity=8)
        if n <= 2:
            return
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= small] or [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        body = np.isin(cl, big)
        low = np.flatnonzero(body[r0:r1].any(0))
        if not len(low):
            return
        edge = int(low.max())
        near_body = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for i in range(1, n):
            x0, y0, w0, h0, area = (int(v) for v in stats[i])
            if i in big or not 24 <= area < small:
                continue
            if cen[i][1] > base - 0.35 * XH and y0 > base - 0.6 * XH and x0 > edge - 3 and y0 + h0 < base + DEEP:
                blob = cv2.dilate((cl == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                img[blob & ~near_body] = 0.0

    @staticmethod
    def _specks(a: np.ndarray, oy: float) -> int:
        """Bits of ink in a written word that stand apart from its letters down at the line: to a
        reader a full stop or a comma.  (Dots, breves and apostrophes stand high; a letter is no
        bit.)  Counted is what the eye takes for a mark: two dozen pixels of firm ink at least,
        with clear paper all around - not the pale rim a cut leaves, not the knob a stroke begins
        with a hair's breadth from the rest of it."""
        seen = (a > 0.12).astype(np.uint8)
        n, cl, stats, cen = cv2.connectedComponentsWithStats(seen, connectivity=8)
        count = 0
        for i in range(1, n):
            x0, y0, w0, h0, area = (int(v) for v in stats[i])
            low = cen[i][1] > oy - 0.35 * XH and y0 > oy - 0.6 * XH and y0 + h0 < oy + 0.45 * XH
            if not low or not 24 <= area < 0.2 * XH * XH:
                continue
            blob = cl == i
            if int((blob & (a > 0.5)).sum()) < 24:
                continue
            others = ((seen > 0) & ~blob).astype(np.uint8)
            if not others.any():
                continue
            if float(cv2.distanceTransform(1 - others, cv2.DIST_L2, 3)[blob].min()) >= 5.0:
                count += 1
        return count

    @staticmethod
    def _thin_end(b: Boundary) -> float:
        """The column up to which the traced stroke of a boundary is the stroke alone.  Towards its
        end the trace runs into the next letter and the ink in a column grows taller: that is the
        foot of the next letter's stem, not the stroke.  A stroke that ends a word, or is met by
        another letter, ends before that (kept up to the end of the trace, a piece carried a
        hair of the old neighbour's stem at the end of its stroke).  Never before the cut."""
        h = np.asarray(b.bot, float) - np.asarray(b.top, float)
        if len(h) < 2:
            return float(b.xb)
        grown = np.where(h > 1.35 * np.minimum.accumulate(h) + 2.0)[0]
        return float(max(b.cut, b.xa + (int(grown[0]) if len(grown) else len(h))))

    @staticmethod
    def _stroke(img: np.ndarray, s: Source, b: Boundary, weight) -> None:
        """Replace the joining stroke of a boundary in ``img`` by the source ink times weight(column)."""
        H = img.shape[0]
        for i, x in enumerate(range(b.xa, b.xb)):
            r0, r1 = max(0, int(b.top[i]) - 4), min(H, int(b.bot[i]) + 4)
            img[r0:r1, x] = s.up[r0:r1, x] * weight(x)

    @staticmethod
    def _lead_end(img: np.ndarray, s: Source, lb: Boundary) -> float:
        """The column up to which the stroke in front of a piece (the one that came from its old
        neighbour) is a stroke on its own: the end of its trace, or the first column in which the
        body of the letter stands beside it - a second run of ink, above or below.

        A second run is one that a pen made: at least a third of a pen wide, and there in the next
        column too.  The edge of a piece is ragged where it was cut out of its word - two or three
        pixels of the stroke's rim stand apart from it in the first columns after the cut - and
        counted as "the body" they ended the search at the cut: the whole stroke stayed in front
        of the letter («ці» from «точці» with the line that came up from the «ч»)."""
        cut0 = min(lb.xb, lb.cut)
        base_c = s.base_at(cut0)
        r0, r1 = int(max(0, base_c - 1.1 * XH)), int(min(img.shape[0], base_c + ZONE_DOWN + 1))
        need = max(4.0, 0.35 * s.pen)
        last = int(min(lb.xb, img.shape[1]))

        def body(x: int) -> bool:
            return sum(1 for a, b in _runs(img[r0:r1, x] > 0.3) if b - a >= need) >= 2

        for x in range(int(cut0), last):
            if body(x) and (x + 1 >= last or body(x + 1)):
                return float(x)
        return float(lb.xb)

    @staticmethod
    def _loose_stroke(img: np.ndarray, b: Boundary) -> np.ndarray | None:
        """The part of a piece's joining stroke (right side) that is not attached to the letter it
        comes from: a mask, or None if the stroke is attached (or there is none)."""
        ink = (img > 0.25).astype(np.uint8)
        n, cl, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n <= 2:
            return None
        body = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        H = img.shape[0]
        out = np.zeros(img.shape, bool)
        for i, x in enumerate(range(b.xa, b.xb)):
            r0, r1 = max(0, int(b.top[i]) - 4), min(H, int(b.bot[i]) + 4)
            ids = np.unique(cl[r0:r1, x])
            for j in ids:
                if j and j != body and stats[j, cv2.CC_STAT_AREA] < 0.3 * XH * XH:
                    out |= cl == j
        if not out.any():
            return None
        # (with its soft rim)
        rim = cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return rim & (cl == 0) | out

    @staticmethod
    def _drop_remnants(img: np.ndarray, side: str, x: float, b: Boundary) -> None:
        """A joining stroke has been cut off at column ``x``: what is left of it beyond the cut goes
        too (its soft rim, a bit the traced band did not cover), and so does a stub of it that
        hangs in the air because the ink was faint where the stroke left its letter.  A speck there
        is read as a comma after the word, a full stop before it."""
        lo, hi = float(b.top.min()) - 0.35 * XH, float(b.bot.max()) + 0.35 * XH
        n, cl, stats, _ = cv2.connectedComponentsWithStats((img > 0.05).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x0, y0, w0, h0, area = (int(v) for v in stats[i])
            # (the band of the stroke begins where the stroke leaves the body of its letter)
            beyond = x0 >= min(x - 6, b.xa - 3) if side == "right" else x0 + w0 <= max(x + 6, b.xb + 3)
            if beyond and y0 >= lo and y0 + h0 <= hi and area < 0.25 * XH * XH:
                img[cl == i] = 0.0

    @staticmethod
    def _wipe(img: np.ndarray, gone: np.ndarray) -> None:
        """Take ink out of a piece with its soft rim, but nothing of the ink that stays beside it."""
        rest = solid(img) & ~gone
        d_gone = cv2.distanceTransform((~gone).astype(np.uint8), cv2.DIST_L2, 3)
        d_rest = cv2.distanceTransform((~rest).astype(np.uint8), cv2.DIST_L2, 3) if rest.any() \
            else np.full(img.shape, 1e6, np.float32)
        img[gone | ((d_gone <= 4.5) & (d_gone < d_rest) & ~rest)] = 0.0

    def _mend(self, img: np.ndarray, before: np.ndarray) -> bool:
        """The joining stroke at the right end of a piece has been cut off or shortened (``before``:
        the piece as it was).  That must not take the letter apart.  Where the stroke that leaves
        a «у», «д», «з» comes back up through the stroke that went down into the loop, the band
        of its trace holds both, and with the stroke a bit of the stem went: the loop hung apart
        under the letter - and was then taken for a speck behind the word («порядку» with the
        «у» of «кулі»: "almost fully erased", the user).  What was taken is given back, column
        by column from the letter outwards, until the piece is in as many parts as it was.
        True if anything had to be given back."""
        n0 = self._parts(before)
        if self._parts(img) <= n0:
            return False
        for x in np.flatnonzero((before != img).any(0)):
            img[:, x] = before[:, x]
            if self._parts(img) <= n0:
                break
        return True

    @staticmethod
    def _cut_loop_stub(img: np.ndarray, s: Source, u: Unit) -> None:
        """The first letter of the piece was written after a у, д or з: the stroke that reaches it
        comes up from the loop under the line, and what the cut leaves of it under the line is the
        loop's, not the letter's.  After a letter without a loop it stands under the word like a
        comma («оч,ок»).  Such a stub goes - the stub, and nothing else.  The feet of his letters
        stand under the line as well (the line is drawn a few pixels above them: a tenth of a
        letter's height is usual, a fifth happens), so a stub is only what reaches clearly deeper
        than any foot; it is followed from its deep end upwards, row by row, for as long as it
        is one thin stroke, and taken out down there only - never in the rows where feet are.
        (Everything under the line that hung together with it used to go, and "under the line"
        began at an eighth of a letter: the feet were sliced off along a ruler - «слово»,
        «влучити», «мішень».)"""
        H, W = img.shape
        edge = s.edges[u.k0]
        base = np.asarray(s.base_at(np.arange(W)), float)
        below = (img > 0.05) & (np.arange(H)[:, None] > base[None, :] + 1.0)
        below[:, int(min(W, edge + 0.6 * XH)):] = False
        n, cl, stats, _ = cv2.connectedComponentsWithStats(below.astype(np.uint8), connectivity=8)
        gone = np.zeros(img.shape, bool)
        for i in range(1, n):
            x0, y0, w0, h0, area = (int(v) for v in stats[i])
            if not (x0 <= edge + 1.2 * s.pen and w0 <= 0.6 * XH and h0 <= 0.45 * XH):
                continue
            if y0 + h0 - float(base[min(W - 1, x0 + w0 // 2)]) < STUB_DEPTH:
                continue  # no deeper than feet go: the underside of the letter
            comp = cl[:, x0:x0 + w0] == i
            y = y0 + h0 - 1
            runs = _runs(comp[y])
            if not runs:
                continue
            lo, hi = runs[0]  # (the stroke comes up from the lower left)
            while y >= y0:
                if hi - lo > 1.8 * s.pen or y <= float(base[min(W - 1, x0 + (lo + hi) // 2)]) + FOOT_DEPTH:
                    break  # it has run into the letter, or come up to where feet are
                gone[y, x0 + lo:x0 + hi] = True
                y -= 1
                if y < y0:
                    break
                hits = [(q0, q1) for q0, q1 in _runs(comp[y]) if q0 < hi + 1 and q1 > lo - 1]
                if not hits:
                    break
                lo, hi = max(hits, key=lambda r: min(r[1], hi) - max(r[0], lo))
        if gone.any():
            WordSynth._wipe(img, gone)

    def _cut_upstroke(self, img: np.ndarray, s: Source, rb: Boundary, above: float = 0.1) -> None:
        """A letter from the middle of a word ends the word.  The stroke that left it ran on up to
        the next letter («раз» from «разу» ended in a stroke up to where the «у» began, «хоча» from
        «Спочатку» in a line up to the top of the «т», a final «ь» with such a line read «б»); his
        own words end low.  What rises higher than ``above`` x-heights over the line is taken
        away: the stroke is followed column by column from the cut back down to that height, and
        only there - not into the body of the letter, not into a loop.  It ends softly, as a pen
        stroke does (a straight edge is read as a cut)."""
        ink = img > 0.15
        H, W = ink.shape
        x = int(np.clip(rb.cut, 0, W - 1))
        runs: list[tuple[int, int]] = []
        for _ in range(14):  # (the end of the stroke has been faded: the nearest column that still has it)
            runs = [(a, b) for a, b in _runs(ink[:, x]) if a - 8 <= rb.row <= b + 8]
            if runs or x == 0:
                break
            x -= 1
        if not runs:
            return
        a, b = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - rb.row))
        x_start, top0, bot0 = x, a, b
        gone = np.zeros(ink.shape, bool)
        ends: list[tuple[int, int]] = []  # (column, row) where the stroke goes on below the height
        for _ in range(int(0.8 * XH)):
            level = float(s.base_at(x)) - above * XH  # above this row the stroke is "too high"
            if a >= level:
                break  # the stroke has come down to where his words end
            top = min(b, int(np.ceil(level)))  # (what of this column's ink lies higher)
            if top - a > 1.3 * XH:
                break  # the body of the letter
            gone[a:top, x] = True
            if b > top:
                ends.append((x, top))
            if x == 0:
                break
            # A steep stroke passes the height in one column and is still above it in the next ones
            # to the left: it is followed on, for as long as it keeps coming down.  (Stopped at the
            # first column that reached the line, it left a wedge of the stroke standing on the
            # line beside the letter.)
            x -= 1
            hits = [(q0, q1) for q0, q1 in _runs(ink[:, x]) if q0 < top + 2 and q1 > a - 2]
            if not hits:
                break
            a2, b2 = max(hits, key=lambda r: r[1])  # the stroke comes from below
            if a2 < a - 3:
                break  # its upper edge jumps up: another stroke has joined - the letter itself
            if min(b2, level) - a2 > 2.5 * max(top - a, s.pen):
                break  # suddenly much more ink: another stroke has joined
            a, b = a2, b2
        # ... and what runs on beyond the cut: all of it that lies higher (the faded end of the
        # stroke with its second edge - left alone it stood behind the letter as a sliver)
        a, b = top0, bot0
        for xr in range(x_start + 1, min(W, x_start + int(0.6 * XH))):
            level = float(s.base_at(xr)) - above * XH
            hits = [(q0, q1) for q0, q1 in _runs(img[:, xr] > 0.05) if q0 < b + 3 and q1 > a - 3 and q0 < level]
            if not hits:
                break
            a2, b2 = min(h[0] for h in hits), max(h[1] for h in hits)
            if b2 - a2 > 2.5 * max(b - a, s.pen):
                break
            for q0, q1 in hits:
                gone[q0:int(min(q1, np.ceil(level))), xr] = True
            a, b = a2, b2
        if not gone.any():
            return
        # Never the letter in two parts.  The upstroke of a «д», «у», «з» crosses the stroke that
        # went down into the loop; followed back through that crossing - or faded out where it
        # ends, a few rows below the height it was cut at - a bit of the DOWN stroke went with it
        # and the head stood apart from its tail («від» from «відповідь»: "a tiny gap", the user).
        # What was taken on the far side is given back, column by column from the left, until the
        # letter holds together.
        def taken(gone_: np.ndarray, ends_: list[tuple[int, int]]) -> np.ndarray:
            out = img.copy()
            self._wipe(out, gone_)
            for x, top in ends_:  # the soft end
                n = int(min(6, H - top))
                out[top:top + n, x] *= (np.arange(n, dtype=np.float32) + 1.0) / (n + 1.0)
            return out

        n0 = self._parts(img)
        cols_g = np.flatnonzero(gone.any(0))
        res = taken(gone, ends)
        while self._parts(res) > n0 and len(cols_g):
            gone[:, cols_g[0]:cols_g[0] + 2] = False
            ends = [(x, top) for x, top in ends if x >= cols_g[0] + 2]
            cols_g = np.flatnonzero(gone.any(0))
            res = taken(gone, ends)
        if not gone.any():
            return
        img[:] = res
        self._drop_remnants(img, "right", float(x_start), rb)

    @staticmethod
    def _air(before: np.ndarray, p: dict, x_off: float, up_h: int, most: float = 0.45 * XH) -> float:
        """How far (pixels) the piece ``p`` has to move left for its ink to reach the ink placed
        before it (``before``, on the canvas) in the band of the small letters: 0 if they meet
        already, if they are further apart than ``most``, or if no row holds ink of both."""
        dx, dy = int(round(x_off)), int(round(up_h - p["base"]))
        img = p["img"][:, p["c0"]:p["c1"]] > 0.12
        r0, r1 = int(max(0, up_h - 1.2 * XH)), int(min(before.shape[0], up_h + 0.12 * XH))
        best = None
        for r in range(r0, r1):
            rs = r - dy
            if not 0 <= rs < img.shape[0]:
                continue
            mine = np.flatnonzero(img[rs])
            if not len(mine):
                continue
            first = dx + p["c0"] + int(mine[0])
            # (the row itself and its two neighbours: a stroke may arrive from just above or below)
            theirs = np.flatnonzero(before[max(r - 1, 0):r + 2, :max(first + 1, 0)].any(0))
            if not len(theirs):
                continue
            gap = first - int(theirs[-1]) - 1
            if best is None or gap < best:
                best = gap
        if best is None or best <= 0 or best > most:
            return 0.0
        return float(best + 2)  # ... and two pixels into it

    @staticmethod
    def _meet(before: np.ndarray, p: dict, x_off: float, up_h: int, pen: float) -> tuple | None:
        """The piece ``p`` begins with a stroke that should reach the ink placed before it
        (``before``, on the canvas) and ends beside it at ANOTHER HEIGHT.  Returns
        ("bend", down, left, length): how far the tip of that stroke has to move down (rows;
        negative: up) and the piece left (columns) for the two to touch, and over how many
        columns the stroke is a stroke alone (it is bent over that length); or
        ("drop", column, length, first row, one past the last row): the stroke points at the ink
        before it but ends too far above or below it to be bent there - it leads nowhere (where
        it is in the piece's raster); or None: they touch already, the piece does not begin with
        a thin stroke, or no ink is near.

        (Moving a piece sideways brings ink together only in rows that hold ink of both.  The
        stroke that leads into a «п» was written from the lip of a small «с»; after a capital
        «С», whose lip ends lower, it began in the air over the lip - "a tiny gap between the С
        and the connection line of the п", the user on «Сприятлива».)"""
        dx, dy = int(round(x_off)), int(round(up_h - p["base"]))
        img = p["img"][:, p["c0"]:p["c1"]] > 0.12
        r0, r1 = int(max(0, up_h - 1.2 * XH)), int(min(before.shape[0], up_h + 0.12 * XH))
        s0, s1 = max(0, r0 - dy), min(img.shape[0], r1 - dy)
        if s1 <= s0:
            return None
        band = img[s0:s1]
        cols = np.flatnonzero(band.any(0))
        if not len(cols):
            return None
        # the stroke the piece begins with: one thin run per column, from its first column on
        length, c_first = 0, int(cols[0])
        for c in range(c_first, min(band.shape[1], c_first + int(0.7 * XH))):
            runs = [r for r in _runs(band[:, c]) if r[1] - r[0] >= 4]  # (a speck beside the stroke is no second stroke)
            if len(runs) != 1 or runs[0][1] - runs[0][0] > 1.8 * pen:
                break
            length += 1
        if length < 6:
            return None
        tip = np.flatnonzero(band[:, c_first:c_first + 3].any(1))
        row = s0 + dy + float(tip.mean())  # on the canvas
        col = dx + p["c0"] + c_first
        # the ink before it that is nearest to the tip
        reach = int(0.4 * XH)
        y0, y1 = int(max(0, row - reach)), int(min(before.shape[0], row + reach + 1))
        x0, x1 = int(max(0, col - reach)), int(min(before.shape[1], col + 4))
        ys, xs = np.nonzero(before[y0:y1, x0:x1])
        if not len(xs):
            return None
        d2 = (ys + y0 - row) ** 2 + (xs + x0 - col) ** 2
        i = int(np.argmin(d2))
        if d2[i] <= 2.5 ** 2:
            return None  # they touch
        down = float(ys[i] + y0 - row)
        left = float(col - (xs[i] + x0) - 1)
        if abs(down) < 2.0 or left > 0.45 * XH:
            return None
        if abs(down) > min(0.3 * XH, 1.3 * length):
            return "drop", p["c0"] + c_first, length, s0, s1
        return "bend", down, float(max(left, -4.0)), length

    @staticmethod
    def _lying(before: np.ndarray, p: dict, x_off: float, up_h: int, most: float = 0.5 * XH) -> float:
        """How far (pixels) the piece ``p`` has to move right so that, in the band of the small
        letters, its firm ink no longer lies on the firm ink placed before it (``before``) -
        two pixels of touching are left.  0 if it does not, or if it would take more than ``most``
        (then the two are entangled in another way and moving one does not untangle them)."""
        dx, dy = int(round(x_off)), int(round(up_h - p["base"]))
        img = p["img"][:, p["c0"]:p["c1"]] > 0.3
        r0, r1 = int(max(0, up_h - 1.1 * XH)), int(min(before.shape[0], up_h + 0.1 * XH))
        deep = 0
        for r in range(r0, r1):
            rs = r - dy
            if not 0 <= rs < img.shape[0]:
                continue
            mine = np.flatnonzero(img[rs])
            theirs = np.flatnonzero(before[r])
            if len(mine) and len(theirs):
                deep = max(deep, int(theirs[-1]) - (dx + p["c0"] + int(mine[0])) + 1)
        if deep <= 4 or deep > most:
            return 0.0
        return float(deep - 2)

    @staticmethod
    def _shift_ramp(img: np.ndarray, dy_left: float, dy_right: float, x_left: int, x_right: int,
                    reach: int = 40) -> np.ndarray:
        """Move the ends of a piece up/down (rows), fading to nothing over ``reach`` columns
        counted from the given end columns."""
        if abs(dy_left) < 0.5 and abs(dy_right) < 0.5:
            return img
        h, w = img.shape
        xs = np.arange(w, dtype=np.float32)
        f = dy_left * np.clip(1 - (xs - x_left) / reach, 0, 1) + dy_right * np.clip(1 - (x_right - xs) / reach, 0, 1)
        mapx, mapy = np.meshgrid(xs, np.arange(h, dtype=np.float32))
        return cv2.remap(img, mapx, mapy - f[None, :], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def assemble(self, units: list[Unit], apos: set[int], chance: list | None = None) -> Glyph:
        """The word written with these pieces.  What chance decides on the way - how far apart two
        letters stand where the pen is lifted, which apostrophe is taken - is kept with the word
        (``meta["chance"]``).  ``chance``: the word is put together AGAIN: chance decides what it
        decided then, and the random generator is not touched.  Where two pieces now stand apart
        that were joined then (a cut was moved: a boundary is another kind) there is nothing it
        decided: the usual room between those two letters is taken, kept with the word as well
        (``["usual", a, b, room]``, one for every place where two pieces meet)."""
        self._taken, self._again = [], (None if chance is None else [list(d) for d in chance])
        try:
            g = self._assemble(units, apos)
            usual = [d for d in self._again if d[0] == "usual"] if chance is not None else []
            if not usual:
                meet = [(p.src.chars[p.k1 - 1].lower(), u.src.chars[u.k0].lower()) for p, u in zip(units, units[1:])]
                usual = [["usual", a, b, self._usual_gap(a, b)] for a, b in meet]
            g.meta["chance"] = self._taken + usual
            return g
        finally:
            self._taken = self._again = None

    def _write(self, units: list[Unit], apos: set[int]) -> Glyph:
        """``assemble`` for the word in hand.  With a piece of a written word whose cuts were
        moved in the window it is put together twice: first as it was before (``as_seen``) -
        the generator is used exactly as it was used then, and whatever happened then happens
        again (two pieces that came to lie on each other are still not put side by side) -, then
        with the ink as it is cut now and with the gaps of the first.  So the page around the
        word is the page of before."""
        if all(u.src.seen is u.src for u in units):
            return self.assemble(units, apos)
        before = self.assemble([u.seen for u in units], apos)
        return self.assemble(units, apos, chance=before.meta["chance"])

    def _assemble(self, units: list[Unit], apos: set[int]) -> Glyph:
        m = len(units)
        pos = np.cumsum([0] + [u.k1 - u.k0 for u in units])  # index of each unit's first character in the word
        seams = [self._seam(units[t - 1], units[t], int(pos[t]) in apos,
                            units[t - 1].src.chars[units[t - 1].k1 - 1].lower(), units[t].src.chars[units[t].k0].lower())
                 for t in range(1, m)]
        pieces = []
        end_bar = 0.0  # px of a stroke that leads on, high, behind the last letter's foot (в, ь, б)
        inside = 0  # apostrophes that come along inside the pieces (found as marks of their own)
        for t, u in enumerate(units):
            s = u.src
            img = s.piece(u.k0, u.k1)
            lb, rb = u.left, u.right
            sl = seams[t - 1] if t > 0 else None
            sr = seams[t] if t < m - 1 else None
            touch_x = None
            fresh = False  # is the piece's left end no longer where its boundary says?
            high_entry = False
            lead_at = None  # (column, row) at which the stroke in front of the piece begins, after a lift
            # ---- left side
            if lb is not None and lb.kind == "join":
                if sl is not None and sl.mode == "join":
                    xu = sl.xu
                    self._stroke(img, s, lb, lambda x: float(np.clip((x - (xu - FADE)) / (2.0 * FADE), 0, 1)))
                elif not lb.open:
                    # A letter cut out of the middle of a word starts here.  The stroke that came
                    # from its old neighbour is known: it was traced when the boundary was found -
                    # the single thin stroke through the cut, column by column, up to where it runs
                    # into a stem or a round (``lb.xb``).  Left of the cut it goes in any case.
                    cut0 = min(lb.xb, lb.cut)
                    x0 = cut0 - 0.08 * XH
                    # Right of the cut it is kept where the letter is joined or met by another
                    # stroke.  But where nothing meets it, it is a spur in front of the letter («ці»,
                    # «шести», «очок» with a line in front): his words begin with the body of the
                    # letter, so all of it goes, up to its end.  Not for л, м, я - their hook from
                    # the line is their own - and not for в, е, whose own first stroke it runs on
                    # into (nobody can say where the one ends).
                    own_start = entry_kind(s.chars[u.k0]) in ("hook", "rise")
                    whole = False
                    if sl is None or sl.mode == "apos":
                        whole = not own_start
                    elif sl.mode == "touch":
                        # met by the stroke of the letter before, which ends higher than this letter's
                        # own old stroke ran (that one came along the line): it would hang under the join
                        prev = units[t - 1].right
                        whole = not own_start and prev is not None and prev.kind == "join" and \
                            float(prev.ys[min(len(prev.ys) - 1, int(0.4 * XH))]) > lb.ymax + 0.1 * XH
                        x0 = max(x0, cut0)
                    else:
                        # The pen was lifted before this piece.  If its old stroke passes high (it came
                        # over from the top of an «о») while the letter before ends on the line, it
                        # bridges nothing: the letter is then set by its body (see ``zl`` below).
                        q_u = units[t - 1]
                        h_prev = q_u.src.edge_height(q_u.k1 - 1, "right")
                        h_here = float(lb.ys[int(np.clip(lb.cut - lb.xa, 0, len(lb.ys) - 1))])
                        high_entry = h_prev is not None and h_here > h_prev + 0.35 * XH
                        x0 = max(x0, cut0 - max(sl.gap - 3.0, 0.0))
                        i0 = int(np.clip(np.ceil(x0) + 2 - lb.xa, 0, len(lb.top) - 1))
                        if not high_entry and sl.mode == "lead" and lb.bot[i0] > lb.top[i0]:
                            lead_at = (float(x0), 0.5 * float(lb.top[i0] + lb.bot[i0]))
                    if whole:
                        # ... up to its end, but never into the letter: the trace follows a stroke
                        # that runs on tangentially into the round of an «о» along that round (one
                        # thin run per column all the way), and the «о» lost its left side («одна»
                        # read «зна»).  Where the letter's body begins there is more ink in a column
                        # than the one stroke: a second run, above or below it.
                        x_end = self._lead_end(img, s, lb)
                        x0 = max(x0, x_end - 3.0)
                        fresh = True
                    self._stroke(img, s, lb, lambda x: float(np.clip((x - x0) / 5.0, 0, 1)))
                    self._drop_remnants(img, "left", x0, lb)
                    if lead_at is not None:
                        # ... only if that stroke is where the piece begins.  Into a round (с, о, а,
                        # д) it comes over the top and arrives at its right: the bowl lies LEFT of
                        # the stroke's start, and set by the stroke the letter was written over the
                        # one before («прос» of «простих»: the «с» on the «о»).
                        base_l = s.base_at(cut0)
                        z0, z1 = int(max(0, base_l - 1.1 * XH)), int(min(img.shape[0], base_l + ZONE_DOWN + 1))
                        cols_l = np.flatnonzero((img[z0:z1] > 0.3).any(0))
                        if len(cols_l) and cols_l[0] < lead_at[0] - 4:
                            lead_at = None
            if u.k0 > 0 and s.chars[u.k0 - 1] in LOOPED and s.chars[u.k0] not in DESCENDERS and not (
                    sl is not None and sl.mode == "join" and units[t - 1].src.chars[units[t - 1].k1 - 1] in LOOPED):
                self._cut_loop_stub(img, s, u)
            # ---- right side
            bar = None  # the column where the last letter's foot ends, if the bar that left it was taken away
            if rb is not None and not rb.open and s.chars[u.k1 - 1] in BOWL and (sr is None or sr.mode != "join"):
                if sr is None or sr.mode == "apos":
                    bar = self._cut_bar(img, s, u)  # his words end with the bowl (see ``BOWL``)
                else:
                    nxt = units[t + 1]
                    hook = entry_kind(nxt.src.chars[nxt.k0].lower()) == "hook"
                    # before an л, м, я - they begin at the line, at the foot of the bowl - always;
                    # before any other letter only a bar that ends in the air above it
                    bar = self._cut_bar(img, s, u, over=None if hook else self._entry_top(nxt.src, nxt.k0) + BAR_OVER)
                    if bar is not None and sr.mode == "touch" and not hook:
                        # nothing leads to the next letter any more: the pen is lifted
                        seams[t] = sr = Seam("gap", gap=self._gap(s.chars[u.k1 - 1].lower(),
                                                                  nxt.src.chars[nxt.k0].lower()))
            # (with the bar its joining stroke is gone: the rules for that stroke do not apply)
            if bar is None and rb is not None and rb.kind == "lift" and rb.tail is not None and sr is not None:
                # the hairline the letter ran out in towards its old neighbour (see ``_hairline``):
                # another letter follows now, the pen is simply lifted
                x_t, r0t, r1t = rb.tail
                x_e = int(min(img.shape[1], rb.xa + 3))
                if x_e > x_t:
                    fade = np.clip((x_t + 6.0 - np.arange(x_t, x_e)) / 6.0, 0.0, 1.0).astype(np.float32)
                    img[max(0, r0t - 4):r1t + 5, x_t:x_e] *= fade[None, :]
            if bar is None and rb is not None and rb.kind == "join":
                if sr is not None and sr.mode == "join":
                    # (Where the letter after has next to no stroke of its own to be reached by -
                    # its trace begins at the cut - the two strokes meet in a point, and on the
                    # page a point is a gap: «д» and «е» of «студент».  This stroke then runs on
                    # three pixels further, into the side of that letter.)
                    nb = units[t + 1].left
                    xp = sr.xp + (3 if nb is not None and nb.kind == "join" and nb.xb - nb.xa < STUB_TRACE else 0)
                    self._stroke(img, s, rb, lambda x: float(np.clip(((xp + FADE) - x) / (2.0 * FADE), 0, 1)))
                elif sr is not None and sr.mode == "touch":
                    # the stroke was as long as the way to its old neighbour; the new one has no stroke
                    # of its own to meet it and stands at its end: no longer than his usual join
                    # (median 0.37 x-heights; a long flat one read as a dash, «пере-мішування»)
                    xe = touch_x = float(min(rb.xb, rb.xa + 0.4 * XH, self._thin_end(rb)))
                    whole = img.copy()
                    self._stroke(img, s, rb, lambda x: float(np.clip((xe - x) / 3.0, 0, 1)))
                    self._mend(img, whole)
                    loose = self._loose_stroke(img, rb)
                    if loose is not None and rb.loose:
                        # The stroke hangs in the air: where it left its letter the pen hardly touched
                        # the paper.  Next to the letter it was written towards that is how he
                        # writes; before another letter it is a dash in the middle of the word
                        # («кар-точку»).  It goes, and the next letter stands where it stands after
                        # a lift of the pen.  (Taking it away but still putting the next letter at
                        # its end left a hole: «кар точку».)
                        img[loose] = 0.0
                        nxt = units[t + 1]
                        seams[t] = sr = Seam("gap", gap=self._gap(s.chars[u.k1 - 1].lower(),
                                                                  nxt.src.chars[nxt.k0].lower()))
                    elif loose is not None:
                        # Only the bit beyond the reviewed cut did not hold on to the piece (it is
                        # the next letter's ink there); the letter's own way out is whole and ends at
                        # the cut: the next letter stands at ITS end.  (Taken for a stroke in the
                        # air, the «р» of «урні» - whose arch runs on up to the top of the next
                        # letter, just what a «т» needs - was set a gap away from the «т» and its
                        # stroke cut down like the end of a word: «кар точок».)
                        img[loose] = 0.0
                        touch_x = None
                elif rb.open:
                    pass  # the stroke the writer ended a word with: kept as it is
                else:  # the word (or the part before an apostrophe) ends here: the stroke runs out
                    if rb.high_start:
                        run = 0.12 * XH
                    else:  # ... before it has risen far towards the letter that is not there
                        far = np.where(rb.ys - rb.ys[0] > 0.25 * XH)[0]
                        run = float(min(int(far.min()) if len(far) else len(rb.ys), 0.4 * XH))
                    # it ends near the reviewed cut: never far past it (there the next letter began), and
                    # never before it (what lies left of the cut is the letter itself: trimming there
                    # once took a bite out of a «в»)
                    xe = float(np.clip(rb.xa + run, rb.cut - 0.05 * XH,
                                       min(max(rb.xa, rb.cut) + 0.1 * XH, self._thin_end(rb))))
                    if float(rb.ys[-1] - rb.ys[0]) <= 0.1 * XH and not rb.high_start:
                        # a stroke that does not rise towards the next letter but runs flat along
                        # the line into its foot (и before ґ, г, п, т ...): it ends where it has
                        # left its letter.  Kept up to the cut it ended in the knot the two letters
                        # make there - a ring behind the word, «тузи°».
                        xe = float(max(rb.xa, rb.cut - 0.3 * XH)) + 6.0
                    whole = img.copy()
                    self._stroke(img, s, rb, lambda x: float(np.clip((xe - x) / 6.0, 0, 1)))
                    self._drop_remnants(img, "right", xe, rb)
                    self._mend(img, whole)
                    if rb.loose:
                        # ... and a stroke that began in the air (the pen had left the letter and
                        # came down again for the next one) is no part of this letter at all
                        loose = self._loose_stroke(img, rb)
                        if loose is not None:
                            img[loose] = 0.0
                    if sr is not None and sr.mode != "apos":
                        pass  # (the pen is lifted inside the word: the stroke runs out as it is)
                    elif s.chars[u.k1 - 1] in LOOPED:
                        self._cut_upstroke(img, s, rb)
                    elif exit_kind(s.chars[u.k1 - 1].lower()) == "base":
                        # (a stroke that left the foot of a letter: his words end with it no higher
                        # than a third of a letter - the part of it that the trace does not cover,
                        # left of the cut, could not be taken back above)
                        self._cut_upstroke(img, s, rb, above=WORD_END_HIGH)
            if sr is None or sr.mode == "apos":
                self._drop_end_specks(img, s, u)
            # Never write a word with a letter mutilated: every letter of the piece must still hold
            # most of the ink it owns in its word.  (At the two ends of a piece the joining strokes
            # are faded or cut: a thin letter may lose a good part of its ink there.)  A rule that
            # tidies a stroke once ate the «м» at the end of «Протягом»; whatever the rule, a piece
            # that comes out like that is not used - another way to write the word is looked for.
            lab_s = s.labels()
            kept = []
            for k in range(u.k0, u.k1):
                own = (lab_s == k) & s.ink
                total = int(own.sum())
                kept.append(float((own & (img > 0.15)).sum()) / total if total >= 150 else 1.0)
                if kept[-1] < (0.45 if k in (u.k0, u.k1 - 1) else 0.8):
                    raise LostLetter(u)
            cols = np.where((img > 0.05).any(0))[0]
            if not len(cols) or any(u.k0 <= k < u.k1 for k in s.starved()):
                raise LostLetter(u)  # never write a word with a letter missing
            for k in s.apos:  # ... nor with an apostrophe missing that lies inside the piece
                if u.k0 < k < u.k1 and k in s.apos_mark:
                    inside += 1
                    if int(((s.labels() == -2 - k) & (img > 0.05)).sum()) < 8:
                        raise LostLetter(u)
            c0, c1 = int(cols.min()), int(cols.max()) + 1
            xm = 0.5 * (s.edges[u.k0] + s.edges[u.k1])
            zl = s.zone_edge(img, "left", s.edges[u.k0])
            zr = s.zone_edge(img, "right", s.edges[u.k1])
            if sr is not None and sr.mode in ("gap", "lead") and s.chars[u.k1 - 1] in LOOPED and (rb is None or rb.open):
                # A з, у, д that ended its word: its loop swings out to the right under the line
                # and nothing comes back up from it.  The next letter stands beside the letter's
                # BODY, over the loop - set beside the loop it stood a third of a letter away
                # («телевіз орів» with the «з» of «без»).
                zr_body = s.zone_edge(img, "right", s.edges[u.k1], down=0.0)
                if zr_body is not None and zr is not None:
                    zr = min(zr, zr_body)
            if high_entry:
                # ... by its body: the foot of the letter stands the usual lift away from the letter
                # before.  (Set by the end of the high stroke, the «п» of «написане» stood half a
                # letter from the «а»: «на писане».)
                base_p = s.base_at(s.edges[u.k0])
                r0, r1 = int(max(0, base_p - 0.5 * XH)), int(min(img.shape[0], base_p + ZONE_DOWN + 1))
                low_cols = np.where((img[r0:r1] > 0.3).any(0))[0]
                if len(low_cols):
                    zl = int(low_cols.min())
            elif lb is not None and lb.kind == "join" and not lb.open and not (sl is not None and sl.mode == "join") \
                    and not fresh:
                zl = min(lb.xb, lb.cut)  # the letter itself, not the stroke that led to it
            at_foot = False
            if sr is not None and sr.mode == "touch" and touch_x is None:
                # (a piece that ends in a cut through shared ink)
                nxt = units[t + 1]
                if bar is not None:
                    zr, at_foot = bar, True  # (the hook of an л, м, я at the foot of the bowl)
                elif rb is not None and rb.kind == "fused" and entry_kind(nxt.src.chars[nxt.k0].lower()) == "hook":
                    # The letter after begins with a hook at the line (л, м, я): it is met at the
                    # FOOT of this one.  A bar by which this letter ran on into the top of its old
                    # neighbour (his «Д» before an «о») leads nowhere now and goes.  («Для»: first a
                    # bar and a gap, then - joined to the top of the «л» - a join nobody writes.)
                    foot = self._drop_exit_bar(img, s, u)
                    if foot is not None:
                        zr, at_foot = foot, True
                # (at the foot the hook only just reaches the stem: set further in, the leg of the letter lay along it)
                touch_x = float(zr if zr is not None else c1) + (5.0 if at_foot else 0.0)
            touch_row = None
            if sr is not None and sr.mode == "touch" and touch_x is not None and not at_foot:
                xt = int(np.clip(touch_x, 1, img.shape[1]))
                base_t = s.base_at(xt)
                # (whatever its height: the bar his «Д» is left by lies higher than the small letters)
                rows_ = np.nonzero((img[:int(base_t + ZONE_DOWN + 1), max(0, xt - 5):xt] > 0.3).any(1))[0]
                if len(rows_):
                    touch_row = float(np.median(rows_))
            if t == m - 1 and s.chars[u.k1 - 1] in "вь" and rb is not None and not rb.open:
                # (for the audit: what still leads on behind the bowl of a word-final в, ь; not
                # б - its stem leans over its own foot)
                base_e = float(s.base_at(0.5 * (s.edges[u.k1 - 1] + s.edges[u.k1])))
                x_e = int(max(0, s.edges[u.k1 - 1]))
                low_e = np.flatnonzero((img[int(max(0, base_e - 0.3 * XH)):int(base_e + 0.1 * XH), x_e:] > 0.3).any(0))
                high_e = np.flatnonzero((img[int(max(0, base_e - 1.0 * XH)):int(max(1, base_e - 0.4 * XH)), x_e:] > 0.3).any(0))
                if len(low_e) and len(high_e):
                    end_bar = float(max(0, int(high_e.max()) - int(low_e.max())))
            pieces.append(dict(img=img, u=u, c0=c0, c1=c1, kept=kept, base=s.base_at(xm), zl=zl if zl is not None else c0,
                               zr=zr if zr is not None else c1, touch_row=touch_row, lead_at=lead_at,
                               touch=(touch_x if (sr is not None and sr.mode == "touch") else None)))
        # One word is written with one pressure: pieces that come from a paler and from a darker
        # written word are brought to the level of the whole (within limits; the word keeps the
        # darkness of the pen, only the jumps between its letters go)
        levels = []
        for p in pieces:
            u = p["u"]
            d = [v for v in u.src.dark[u.k0:u.k1] if v > 0]
            levels.append(float(np.median(d)) if d else 0.0)
        known = [(lv, p["u"].k1 - p["u"].k0) for lv, p in zip(levels, pieces) if lv > 0]
        if len(known) >= 2 and self.LEVEL is not None:
            order = sorted(known)
            half, acc, target = 0.5 * sum(n for _, n in order), 0.0, order[-1][0]
            for lv, n in order:  # the median over letters
                acc += n
                if acc >= half:
                    target = lv
                    break
            for lv, p in zip(levels, pieces):
                if lv > 0:
                    p["img"] = p["img"] * float(np.clip(target / lv, *self.LEVEL))
        # vertical corrections where two joining strokes do not pass at the same height
        for t, sm in enumerate(seams):
            if sm.mode == "join" and abs(sm.dy) >= 1.0 and t + 1 < len(pieces):
                d = float(np.clip(sm.dy, -0.25 * XH, 0.25 * XH))
                a, b = pieces[t], pieces[t + 1]
                a["img"] = self._shift_ramp(a["img"], 0.0, +d / 2, a["c0"], sm.xp)
                b["img"] = self._shift_ramp(b["img"], -d / 2, 0.0, sm.xu, b["c1"])
        up_h = int(max(p["base"] for p in pieces) + 0.3 * C)
        # the apostrophes of the word: chosen now, so that there is room for them above the letters
        # (a mark that did not fit on the canvas used to be left out without a word: «девять»)
        apostrophes = [self._apostrophe() for sm in seams if sm.mode == "apos"]
        if any(ap is None for ap in apostrophes):
            raise MissingMark("apostrophe")
        for crop, height in apostrophes:
            up_h = max(up_h, int(np.ceil(height + crop.shape[0])) + 8)
        down_h = int(max(p["img"].shape[0] - p["base"] for p in pieces) + 0.3 * C)
        H = up_h + down_h
        width = int(sum(p["c1"] - p["c0"] for p in pieces) + 2 * C + 40 * len(pieces))
        canvas = np.zeros((H, width), np.float32)
        x_off = [0.0] * len(pieces)  # canvas column of source column 0, per piece
        marks = []  # apostrophes to place: canvas x of their middle
        ka = 0  # which apostrophe comes next
        seam_x = []
        clash = []  # per seam: ink of the two pieces that lies on top of each other away from the seam (pixels)
        air = []  # per seam: the smallest distance between the ink of the two pieces (pixels; 0 = they touch)
        lap = []  # per seam: ink of the two pieces that lies on top of each other AT the seam (pixels)
        before = None  # the ink of the piece before, as placed
        before_seen = None  # ... as the eye sees it (the faded end of a stroke counts)
        for t, p in enumerate(pieces):
            if t == 0:
                x_off[t] = 0.5 * C - p["c0"]
            else:
                sm = seams[t - 1]
                q = pieces[t - 1]
                if sm.mode == "join":
                    x_off[t] = x_off[t - 1] + sm.xp - sm.xu
                    seam_x.append(x_off[t - 1] + sm.xp)
                elif sm.mode == "touch":
                    # (the stroke of the piece before fades out over its last three columns: the
                    # letter is set INTO that fade, or a pale column stands between the two - a
                    # white hairline across the place where they meet)
                    # ... and it meets the stroke at the HEIGHT at which the stroke ends.  The left
                    # edge of a letter is the tip of its lowest hook; a stroke that arrives higher
                    # (the bar his «Д» is left by) meets the letter further in, on its rising leg -
                    # set by the tip, the «л» of «Для» stood a gap away from a bar that led nowhere.
                    zl_t = p["zl"]
                    if q.get("touch_row") is not None:
                        r = q["touch_row"] - q["base"] + p["base"]
                        r0, r1 = int(max(0, r - 0.15 * XH)), int(min(p["img"].shape[0], r + 0.15 * XH + 1))
                        at = np.where((p["img"][r0:r1, p["c0"]:p["c1"]] > 0.3).any(0))[0] if r1 > r0 else []
                        if len(at) and 0 < p["c0"] + int(at.min()) - p["zl"] <= 0.45 * XH:
                            zl_t = p["c0"] + int(at.min())
                    x_off[t] = x_off[t - 1] + q["touch"] - 3 - zl_t
                    seam_x.append(x_off[t - 1] + q["touch"])
                elif sm.mode == "apos":
                    # An apostrophe stands free.  The gap between two letters is measured where the
                    # small letters are; the mark stands higher, where a tall letter leans over the
                    # gap and the next one begins with a stroke from above.  (In the middle of the
                    # gap it sat on the head of a «в» and on the top of the «я»: «девять».)  It is
                    # put where neither neighbour has ink at its height, with air on both sides,
                    # and the letters move apart as far as that takes.
                    crop, height = apostrophes[ka]
                    ka += 1
                    y1m = int(round(up_h - height))
                    y0m = y1m - crop.shape[0]

                    def reach(piece: dict, side: str) -> float | None:
                        dyp = int(round(up_h - piece["base"]))
                        r0 = max(0, y0m - int(APOS_ABOVE) - dyp)
                        r1 = min(piece["img"].shape[0], y1m + int(APOS_ABOVE) - dyp)
                        if r1 <= r0:
                            return None
                        cols_ = np.where((piece["img"][r0:r1, piece["c0"]:piece["c1"]] > 0.3).any(0))[0]
                        if not len(cols_):
                            return None
                        return float(piece["c0"] + (cols_.max() + 1 if side == "right" else cols_.min()))

                    ql, pr = reach(q, "right"), reach(p, "left")
                    x_off[t] = x_off[t - 1] + q["zr"] + sm.gap - p["zl"]
                    lo = x_off[t - 1] + ql + APOS_CLEAR if ql is not None else -np.inf
                    hi = x_off[t] + pr - APOS_CLEAR if pr is not None else np.inf
                    w_m = float(crop.shape[1])
                    if hi - lo < w_m:
                        x_off[t] += w_m - (hi - lo)
                        hi = lo + w_m
                    mid = 0.5 * (x_off[t - 1] + q["zr"] + x_off[t] + p["zl"])
                    marks.append(float(np.clip(mid, lo + w_m / 2, hi - w_m / 2)))
                    seam_x.append(mid)
                else:
                    x_off[t] = x_off[t - 1] + q["zr"] + sm.gap - p["zl"]
                    if sm.mode == "lead" and p.get("lead_at") is not None:
                        # The pen was lifted, and this piece brings the stroke that once came from
                        # its old neighbour: that stroke bridges the gap and ends at the letter
                        # before - AT ITS OWN HEIGHT.  The edge of a letter is where it reaches
                        # furthest (the belly of an «о»); a stroke that begins at the line, three
                        # pixels from that edge, begins a fifth of a letter from the ink that is
                        # there: «По гля...», a spur towards the «о» that does not arrive.
                        lx, lrow = p["lead_at"]
                        r = lrow - p["base"] + q["base"]
                        r0, r1 = int(max(0, r - 0.1 * XH)), int(min(q["img"].shape[0], r + 0.1 * XH + 1))
                        at = np.where((q["img"][r0:r1, q["c0"]:q["c1"]] > 0.3).any(0))[0] if r1 > r0 else []
                        if len(at):
                            reach = q["c0"] + int(at.max()) + 1
                            if 0 <= q["zr"] - reach <= 0.45 * XH:
                                x_off[t] = min(x_off[t], x_off[t - 1] + reach - 3.0 - lx)
                    seam_x.append(x_off[t - 1] + q["zr"] + 0.5 * sm.gap)
            if t > 0 and seams[t - 1].mode in ("touch", "lead") and before_seen is not None:
                # A stroke leads from one of the two pieces to the other: then their ink MEETS.
                # Where each rule above sets the piece - at the end of the stroke, at the edge of
                # the letter - is a column; the stroke ends at one height and the letter may have
                # its ink at another (a stroke that rose towards a tall neighbour over the hook of
                # an «л»; the bar of a «Д» beside an «и»): air between two letters with a stroke
                # pointing across it, "not connected" («хо лодильники», «Д итина»).  The piece
                # moves left until, in some row of the band of the small letters, its ink reaches
                # the ink before it - never more than half a letter.
                x_off[t] -= self._air(before_seen, p, x_off[t], up_h)
                if seams[t - 1].mode == "lead":
                    # ... and after a lifted pen it does not lie ON the ink before it either.  The
                    # piece is set by where its old stroke was cut; into a round (с, о, а) that
                    # stroke comes over the top and the bowl begins left of it: «прос» of
                    # «простих» with the «с» written over the «о».
                    x_off[t] += self._lying(before, p, x_off[t], up_h)
                # ... and they meet although the stroke ends at another height than the ink before
                # it: its tip is bent to that ink (see ``_meet``)
                bend = self._meet(before_seen, p, x_off[t], up_h, p["u"].src.pen)
                u_t = p["u"]
                if bend is not None and bend[0] == "bend":
                    _, down, left, length = bend
                    p["img"] = self._shift_ramp(p["img"], down, 0.0, int(p["zl"]), int(p["zl"]), reach=int(max(10, length)))
                    x_off[t] -= left
                elif bend is not None and entry_kind(u_t.src.chars[u_t.k0].lower()) not in ("hook", "rise"):
                    # It cannot be bent that far (the stroke that led from the lip of a small «с»
                    # into a «п», after a capital «С» whose lip ends a third of a letter lower):
                    # a connection line that ends in the air beside the letter it points at.  Such
                    # a stroke goes, as at the beginning of a word, and the pen is lifted: the
                    # letter stands the usual distance from the one before.  (Not the hook of an
                    # л, м, я or the first stroke of a в, е: those are the letter's own.)
                    _, x_s, length, s0, s1 = bend
                    keep = np.clip((np.arange(length, dtype=np.float32) - (length - 5)) / 5.0, 0.0, 1.0)
                    p["img"][s0:s1, x_s:x_s + length] *= keep[None, :]
                    cols_p = np.flatnonzero((p["img"] > 0.05).any(0))
                    p["c0"] = int(cols_p.min())
                    zl_new = u_t.src.zone_edge(p["img"], "left", u_t.src.edges[u_t.k0])
                    p["zl"] = zl_new if zl_new is not None else p["c0"]
                    q_u = q["u"]
                    seams[t - 1] = Seam("gap", gap=self._gap(q_u.src.chars[q_u.k1 - 1].lower(), u_t.src.chars[u_t.k0].lower()))
                    x_off[t] = x_off[t - 1] + q["zr"] + seams[t - 1].gap - p["zl"]
            dx = int(round(x_off[t]))
            dy = int(round(up_h - p["base"]))
            img = p["img"][:, p["c0"]:p["c1"]]
            xa = dx + p["c0"]
            if xa < 0:
                img, xa = img[:, -xa:], 0
            h_src = img.shape[0]
            ya, yb = max(0, dy), min(H, dy + h_src)
            w = min(img.shape[1], width - xa)
            if w > 0 and yb > ya:
                canvas[ya:yb, xa:xa + w] += img[ya - dy: yb - dy, :w]
                if self.debug is not None:
                    layer = np.zeros_like(canvas)
                    layer[ya:yb, xa:xa + w] = img[ya - dy: yb - dy, :w]
                    self.debug.append((t, layer))
                here = np.zeros(canvas.shape, bool)
                here[ya:yb, xa:xa + w] = img[ya - dy: yb - dy, :w] > 0.3
                if before is not None:
                    # two letters written over each other: in the band of the small letters (loops
                    # under the line cross what follows them by nature), away from where they join
                    both = before & here
                    both[int(up_h + 0.12 * XH):] = False
                    sx = int(round(seam_x[-1]))
                    lap.append(int(both[:, max(0, sx - int(0.3 * XH)):sx + int(0.3 * XH)].sum()))
                    both[:, max(0, sx - int(0.3 * XH)):sx + int(0.3 * XH)] = False
                    clash.append(int(both.sum()))
                    # (for tools.join_audit: two pieces that a stroke should join and that stand apart)
                    # (ink as the eye sees it: the faded end of a stroke counts)
                    seen = np.zeros(canvas.shape, bool)
                    seen[ya:yb, xa:xa + w] = img[ya - dy: yb - dy, :w] > 0.12
                    far = cv2.distanceTransform((~before_seen).astype(np.uint8), cv2.DIST_L2, 3)
                    air.append(round(float(far[seen].min()), 1) if seen.any() and before_seen.any() else -1.0)
                before = here
                before_seen = np.zeros(canvas.shape, bool)
                before_seen[ya:yb, xa:xa + w] = img[ya - dy: yb - dy, :w] > 0.12
        if len(marks) != len(apostrophes):
            raise MissingMark("apostrophe")
        if clash and max(clash) > self.CLASH:
            i = int(np.argmax(clash))
            raise Collision(units[i], units[i + 1], clash[i])
        for mx, (crop, height) in zip(marks, apostrophes):
            y1 = int(round(up_h - height))
            y0 = y1 - crop.shape[0]
            x0 = int(np.clip(round(mx - crop.shape[1] / 2), 0, width - crop.shape[1]))
            if y0 < 0 or crop.shape[1] > width:
                raise MissingMark("apostrophe")  # (cannot happen: the canvas was sized for it)
            # ... and it is not written at all if it would touch a letter after all: a mark that
            # cannot be told from the letters is a mark left out
            near = cv2.dilate((crop > 0.3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if (near & (canvas[y0:y1, x0:x0 + crop.shape[1]] > 0.3)).any():
                raise MissingMark("apostrophe")
            canvas[y0:y1, x0:x0 + crop.shape[1]] += crop
        peak = max(float(p["img"].max()) for p in pieces)
        np.minimum(canvas, 1.1 * peak, out=canvas)
        # back to the slanted writing
        M = np.float32([[1, -SLANT, SLANT * up_h], [0, 1, 0]])
        out = cv2.warpAffine(canvas, M, (int(width + SLANT * H) + 2, H), flags=cv2.INTER_CUBIC, borderValue=0)
        x0, y0, x1, y1 = ink_box(out)
        pad = 6
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(out.shape[1], x1 + pad), min(H, y1 + pad)
        out = out[y0:y1, x0:x1]
        ix0, _, ix1, _ = ink_box(out)
        peaks = [u.src.g.meta.get("peak", 0) for u in units if u.src.g.meta.get("peak", 0) > 0]
        g = Glyph(0, "word", 0, "sample" if any(u.src.g.source != "template" for u in units) else "template",
                  "assembled:" + "+".join(f"{u.src.text}[{u.k0}:{u.k1}]" for u in units),
                  ix0, up_h - y0, ix1 - ix0, 0, 0, float(np.mean([u.src.g.quality for u in units])), "",
                  a=out.astype(np.float32),
                  meta={"assembled": True, "pieces": len(units), "peak": float(np.median(peaks)) if peaks else 0.0,
                        "seams": [sm.mode for sm in seams], "seam_x": [int(round(x - x0)) for x in seam_x],
                        "clash": clash, "air": air, "lap": lap,
                        # for tools.word_audit: bits of ink that stand apart low in the word (read as
                        # a full stop or a comma), a bar behind the last letter
                        "specks": self._specks(out, up_h - y0), "end_bar": round(end_bar, 1),
                        # how much of its own ink every letter keeps (1.0 = all of it)
                        "kept": [round(v, 3) for p_ in pieces for v in p_["kept"]],
                        # what it was made of: (written word, its name, first letter, one past the last)
                        "units": [(u.src.text, u.src.g.origin, u.k0, u.k1) for u in units],
                        # apostrophes written at seams / carried inside pieces as separate marks
                        "apostrophes": (len(apostrophes), inside)})
        rows = np.where((out > 0.3).any(1))[0]
        g.asc = int(g.oy - rows.min()) if len(rows) else 0
        g.desc = int(rows.max() + 1 - g.oy) if len(rows) else 0
        return g

    # ---- public ------------------------------------------------------------------------
    def make(self, word: str, avoid=None) -> tuple[Glyph | None, list[str]]:
        """A new handwritten instance of ``word``; notes say what could not be done."""
        ok, why = self.can_write(word)
        if not ok:
            return None, [why]
        idx = footprint(word)
        chars = [word[i] for i in idx]
        apos = {k for k in range(1, len(idx)) if idx[k] - idx[k - 1] > 1}
        g = None
        for _ in range(6):
            units = self.plan(chars, apos, avoid)
            if units is None:
                return None, ["no way to assemble the word"]
            try:
                g = self._write(units, apos)
                break
            except MissingMark as e:
                return None, [f"the {e} of the word cannot be written"]
            except Collision as e:
                self.banned.add(e.pair)  # these two are not put next to each other again; another way is looked for
            except LostLetter as e:
                # the letters of that piece are not used again; another way is looked for
                u = e.unit
                u.src.bad.update(range(u.k0, u.k1))
                u.src.seen.bad.update(range(u.k0, u.k1))  # (the planner reads the word as it was: ``as_seen``)
                for k in range(u.k0, u.k1):
                    ch = u.src.chars[k]
                    self.index[ch] = [t for t in self.index.get(ch, []) if t != (u.src.index, k)]
                self.letters = {ch: len(v) for ch, v in self.index.items() if v}
                ok, why = self.can_write(word)
                if not ok:
                    return None, [why]
        if g is None:
            return None, ["no way to assemble the word without losing a letter"]
        g.text = word
        for u in units:
            for k in range(u.k0, u.k1):
                self.used[(u.src.index, k)] = self.used.get((u.src.index, k), 0) + 1
        self.made.append(g)
        return g, []

    def __call__(self, word: str, hand=None, avoid=None) -> Glyph | None:
        g, notes = self.make(word, avoid)
        if g is None:
            return None
        if hand is not None:
            for n in notes:
                hand.note("synthesized", n)
        return g

    def letter(self, ch: str) -> Glyph | None:
        """A single handwritten letter (for use as a symbol): one written on its own if there is
        one, else cut out of a word."""
        whole = [g for g in self.lib.words.get(ch, []) if not g.meta.get("assembled")]
        if whole:
            g = whole[int(self.rng.integers(len(whole)))]
            return Glyph(0, "word", 0, g.source, g.origin, g.ox, g.oy, g.w, g.asc, g.desc, g.quality, ch,
                         a=g.a.copy(), meta=dict(g.meta))
        if ch not in self.index:
            return None
        cands = sorted(self.index[ch], key=lambda t: -self.sources[t[0]].g.quality)[:6]
        si, k = cands[int(self.rng.integers(len(cands)))]
        g = self.assemble([Unit(self.sources[si], k, k + 1)], set())
        g.text = ch
        return g


def again(lib: Library, word: Glyph, cuts_of: dict[str, list[int]] | None = None) -> Glyph:
    """The assembled word ``word`` put together once more from the same pieces - the written
    words named in ``cuts_of`` (name -> cuts) cut THERE: what a render will write once those cuts
    are in the library (``fixing.apply_cuts`` puts them there the same way: the word as it was
    cut until now is kept with it).  Chance decides what it decided when the word was made
    (``assemble``): this is the second half of ``WordSynth._write``.
    Only the written words the pieces come from are prepared (and those with an apostrophe, if
    the word has one): a moment's work.  Raises ``LostLetter`` / ``Collision`` / ``MissingMark``
    where ``assemble`` does, ``KeyError`` when a piece's word is no longer there to be taken apart."""
    cuts_of = cuts_of or {}
    units = word.meta.get("units") or []
    by = {g.origin: g for gs in lib.words.values() for g in gs if not g.meta.get("assembled")}
    names = [origin for _, origin, _, _ in units]
    if any(ch in APOSTROPHES for ch in word.text):
        names += [g.origin for g in by.values() if any(ch in APOSTROPHES for ch in g.text)]
    small = Library()
    for origin in dict.fromkeys(names):
        g = copy.copy(by[origin])
        g.meta = dict(g.meta or {})
        if origin in cuts_of:
            if not g.meta.get("seen"):
                g.meta["seen"] = {"cuts": [int(c) for c in g.cuts], "fit": g.meta.get("fit"),
                                  "starved": [int(k) for k in g.meta.get("starved") or []]}
            g.cuts = [int(c) for c in cuts_of[origin]]
            g.meta = {k: v for k, v in g.meta.items() if k not in ("fit", "starved")}
            g.meta["cuts"] = "hand"
        small.words[g.text].append(g)
    synth = WordSynth(small, np.random.default_rng(0))
    src = {t.g.origin: t for t in synth.sources}
    idx = footprint(word.text)
    apos = {k for k in range(1, len(idx)) if idx[k] - idx[k - 1] > 1}
    g = synth.assemble([Unit(src[origin], int(k0), int(k1)) for _, origin, k0, k1 in units], apos,
                       chance=word.meta.get("chance") or [])
    g.text = word.text
    return g
