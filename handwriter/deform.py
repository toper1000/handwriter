"""No two the same: every glyph is bent a little each time it is written (on request).

The library holds a handful of instances of every letter and one or two of most words, and an
assembled word is put together from the same pieces whenever the same choice comes up: the same
word twice in a paragraph, the same letter right under itself on the next line - identical to
the pixel, which no hand does (user, 2026-12-02).  Moving, turning and resizing a glyph as a
whole (``render.Variation``) leaves it the same shape.

Here the SHAPE changes: for every placement one smooth displacement field is drawn over the whole
glyph - a word, a letter, a digit - and the ink is taken through it:

  stretch   the glyph is a little wider here and narrower there along its length
  lean      it leans a little more here and less there (x moves with the height over the line:
            so a letter is also squeezed more at its top than at its foot, or the other way)
  height    it is a little taller here and lower there, measured from the line it stands on
  uneven    its upper part is stretched a little more than its lower part, or less
  sit       it stands a hair above or below the line here and there

Every one of these is a smooth function ALONG the glyph (random knots about a letter apart, a
curve through them - no wave that repeats), so each letter of a word, each piece of an assembled
word gets its own deformation, and the field is continuous: two strokes that meet before meet
after, wherever they meet - joins cannot open, shift or tear, and a dot stays over its letter.
Nothing has to be pinned at the seams for that; what is pinned is the line (ink on the line
stays on it but for the "sit") and the two ends of a long glyph (a word keeps its length: the
layout is the one of the page without the option).

The field is not applied to the glyph and then stamped: it is folded into the ONE resampling by
which a glyph is put on the page anyway (``render._stamp``), so the ink is exactly as sharp as
without it.  It has a generator of its own: the glyph choices, the layout and the placement of
the page are those of the render without the option, and without the option not a line of this
module runs.  The library is never touched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wordcut import XH

KNOT = 0.95  # x-heights between two knots of a curve: about a letter
SLOW = 2.0  # ... the lean changes half as fast: over two letters (see LEAN)
LONG = 2.5  # a glyph longer than this many knot steps keeps its length (its two ends are pinned)

# Standard deviations at strength 1.  Measured on his pages, instances of one letter inside words
# differ by about a fifth in width and by several degrees in lean (scratch q_natvar.py): these
# are a small part of that - enough that two copies never coincide, not enough to be seen as a
# deformation.  Most of it is put where the texture of a stroke is not touched - lean, sit, the
# lean of the whole glyph - and less into stretching: a first balance with more height and
# "uneven" left copies that a reader could barely tell apart at strength 1 and, at strength 2,
# smeared the tall loop of a «в» (its grain drawn out into streaks) and pulled a tall letter
# sideways at its top (that was the lean changing too fast along the word: a lean K(x) widens
# the glyph at height h by dK/dx times h - hence SLOW).
# (2026-12-02: all of them doubled.  The user tried the slider and found the first strength 1 "a
# little too timid ... visible, but very subtle" and liked 2 the most: what was 2 is 1 now, what
# was 1 is 0.5, what was 3 is 1.5.)
STRETCH = 0.12  # local widening / narrowing (share of the width there)
LEAN = 0.044  # local lean (px sideways per px of height): 2.5 degrees
LEAN_ALL = 0.044  # ... and of the glyph as a whole: 2.5 degrees
HEIGHT = 0.06  # local height (share)
HEIGHT_ALL = 0.03
UNEVEN = 0.024  # the top stretched more than the foot (share, at one x-height)
SIT = 0.04  # x-heights up or down from the line
MOST = 2.0  # no knot further out than this many standard deviations
# ... and whatever the strength, no part of a glyph is stretched or leant further than this (a
# stroke drawn out by a quarter shows its grain as streaks):
STRETCH_MOST, LEAN_MOST, HEIGHT_MOST, UNEVEN_MOST = 0.2, 0.1, 0.14, 0.05
# ... of which the lean and the height of the glyph AS A WHOLE may take this much, so that room is
# always left for its letters to differ (held to the limit together, a word that leant far as a
# whole had every knot at the limit: one flat lean from end to end - found at the top of the slider)
LEAN_ALL_MOST, HEIGHT_ALL_MOST = 0.06, 0.08
UNEVEN_OVER = 1.3  # x-heights: above that the "uneven" term grows no further (tall loops)


def _curve(vals: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A smooth curve through equally spaced knot values (Catmull-Rom), at positions ``t`` counted
    in knot steps from the SECOND knot (the first and the last knot only shape the ends)."""
    n = len(vals)
    t = np.clip(t, 0.0, n - 3.000001)
    i = np.floor(t).astype(np.intp)
    f = (t - i).astype(np.float32)
    p0, p1, p2, p3 = vals[i], vals[i + 1], vals[i + 2], vals[i + 3]
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))


@dataclass
class Run:
    """One smooth random function along a glyph: knot values ``vals`` every ``step`` px, the second
    knot at X = ``x0``."""

    x0: float
    step: float
    vals: np.ndarray

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return _curve(self.vals, (X - self.x0) / self.step)

    @property
    def most(self) -> float:
        return float(np.abs(self.vals).max())


@dataclass
class Field:
    """The deformation of one placement.  ``source`` says where the ink of a point of the glyph AS
    IT IS WRITTEN comes from in the stored glyph; both in pixels of the glyph, X to the right of
    its reference point and h above its line."""

    shift: Run  # px sideways at the line (the accumulated stretch)
    lean: Run  # px sideways per px of height
    height: Run  # share
    uneven: Run  # share at one x-height
    sit: Run  # px
    xh: float  # the x-height the "uneven" term is measured in
    reach: float  # no point is moved further than this (px): the room a patch needs around the glyph

    def source(self, X: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        over = np.minimum(np.abs(h) / self.xh, UNEVEN_OVER)
        hs = (h - self.sit(X)) * (1.0 + self.height(X) + self.uneven(X) * over)
        return X + self.shift(X) + self.lean(X) * h, hs


class Deform:
    """The option: ``strength`` 1 is the default amount, 0.5 half of it, 2 twice (and the most)."""

    def __init__(self, strength: float = 1.0, seed: int = 1):
        self.strength = float(np.clip(strength, 0.02, 2.0))
        self.seed = int(seed) & 0x7FFFFFFF

    def page(self, number: int) -> "PageDeform":
        """The fields of one page, in the order its glyphs are drawn (the same seed, the same page)."""
        return PageDeform(self.strength, np.random.default_rng([self.seed, 0xDEF0, int(number)]))


class PageDeform:
    def __init__(self, strength: float, rng: np.random.Generator):
        self.strength = strength
        self.rng = rng

    def field(self, w: float, asc: float, desc: float, ox: float = 0.0, small: bool = False) -> Field:
        """A field for a glyph whose ink is ``w`` px wide from ``-ox`` on (X of its left end), reaches
        ``asc`` px over its line and ``desc`` under it; ``small``: written at index size."""
        rng, k = self.rng, self.strength
        xh = XH * (0.62 if small else 1.0)
        left = -float(ox)

        def run(sd: float, most: float, slow: float = 1.0, add: float = 0.0) -> Run:
            """Knots ``slow`` letters apart, never beyond ``MOST`` sd nor beyond ``most`` (with ``add``,
            a value for the glyph as a whole).  The second knot stands more than a step before the
            left end and the last ones as far behind the right end: the curve runs on smoothly past
            the ink on both sides (where it ends it is held, with a kink - never where ink is)."""
            step = KNOT * slow * xh * float(rng.uniform(0.85, 1.2))
            x0 = left - step * float(rng.uniform(1.0, 2.0))
            n = int(np.ceil((left + w - x0) / step)) + 5
            vals = np.clip(rng.normal(0.0, sd, n), -MOST * sd, MOST * sd) + add
            return Run(float(x0), float(step), np.clip(vals, -most, most).astype(np.float32))

        def whole(sd: float, most: float) -> float:
            return float(np.clip(np.clip(rng.normal(0.0, sd), -MOST * sd, MOST * sd), -most, most))

        # stretch: how much wider the glyph is in each knot step; added up it is a shift along x
        wide = run(k * STRETCH, STRETCH_MOST)
        shift = Run(wide.x0, wide.step, np.concatenate([[0.0], np.cumsum(wide.vals[:-1] * wide.step)]).astype(np.float32))
        ends = shift(np.array([left, left + w, left + 0.5 * w], np.float32))
        if w > LONG * shift.step:
            # a word keeps its length: both ends stay where they are (a straight line through two
            # points of the curve is taken off it - the curve of a straight line is that line)
            at = shift.x0 + shift.step * (np.arange(len(shift.vals), dtype=np.float32) - 1.0)  # X of every knot
            shift.vals -= (ends[0] + (ends[1] - ends[0]) * (at - left) / max(w, 1e-6)).astype(np.float32)
        else:
            shift.vals -= ends[2]  # a letter, a digit: its middle stays (it may be a hair wider or narrower)
        # ... and nowhere along the ink is it drawn out or pushed together by more than STRETCH_MOST
        # (the knots are held to that, but a curve through them can be steeper between two of them)
        along = np.arange(left, left + w + 2.0, 2.0, dtype=np.float32)
        steepest = float(np.abs(np.diff(shift(along))).max()) / 2.0 if len(along) > 1 else 0.0
        if steepest > STRETCH_MOST:
            shift.vals *= np.float32(STRETCH_MOST / steepest)
        lean = run(k * LEAN, LEAN_MOST, SLOW, whole(k * LEAN_ALL, LEAN_ALL_MOST))
        height = run(k * HEIGHT, HEIGHT_MOST, 1.0, whole(k * HEIGHT_ALL, HEIGHT_ALL_MOST))
        uneven = run(k * UNEVEN, UNEVEN_MOST)
        sit = run(k * SIT * xh, 0.06 * xh)
        tall = float(max(asc, desc, 1.0))
        reach = (shift.most + lean.most * tall + (height.most + uneven.most * UNEVEN_OVER) * tall + sit.most) * 1.2 + 2.0
        return Field(shift, lean, height, uneven, sit, float(xh), float(reach))  # (1.2: a curve swings a little past its knots)
