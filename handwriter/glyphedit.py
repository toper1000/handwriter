"""What the editor of a glyph does to its ink (tab Glyphs of the window Libraries) - without the
window: ink is drawn onto a glyph and erased from it, step by step, with a way back.

DRAWN INK IS THE GLYPH'S OWN INK.  A stroke that the user draws with the mouse is made of
RIBBONS: stretches of real strokes, cut out row for row ACROSS the stroke, so that a ribbon
holds everything a stroke is on the paper - how wide, how dark, the ragged edge, the streaks of
a ball pen, the tail where the pen left.  The ribbons come from the strokes of the glyph that is
being edited: their middle lines are followed through its picture (``trace``) and every clean
stretch - one stroke alone, no crossing, no neighbour - is taken (``Ribbons``).  So what is
drawn has the width, the darkness and the grain of what is there, because it IS what is there,
laid along another way.  A glyph with too little clean stroke of its own (a dot, a comma, a
letter that is all crossings) borrows from the glyphs written next to it on its page - the same
pen, the same light, the same sharpness of the photo -, then from the long strokes of the
library (fraction bars, minus signs).  And of all those stretches a stroke is made of the ones
that are LIKE the ink it goes on from: his strokes differ - a heavy downstroke is dark and
dense, a hairline pale, thin and grainy where the pen skipped - and a dense ribbon made paler
is not a hairline.  (A reader who was shown 32 glyphs, 16 of them with drawn ink, found 5; what
gave those away was drawn ink "smooth, dark, grain-free" beside a pale ragged stroke.)

What was tried first and looked like a patch (2026-12-13): ribbons of the library's long bars -
the ink the drawings are made of, ``graph.Pen`` -, made narrower and BLURRED until their
cross-section was the mean cross-section of the glyph's strokes.  A bar is twice as wide as the
stroke of a letter and crisp, and the mean cross-section of a letter's strokes is soft; but it
is soft because his strokes are ragged, each cross-section another one - not because they are
out of focus.  The blurred ribbon was a smooth tube without grain beside streaky ink.

Where a drawn stroke begins or ends on ink it has no blob and no tail: it goes on from that
ink.  Where ink is drawn on ink it gets only a little darker, as it does where two strokes of
his cross (the darkest ink of a «+» is 1.5 times the middle of a stroke, of a single bar 1.4).

The eraser takes ink away under a round tip whose rim is as soft as the edge of the glyph's
strokes: what is left of a stroke ends like ink, not like paper cut with scissors.

``Sheet`` is the picture while it is edited: the glyph with room around it (ink may be drawn
past the edge of the glyph's own picture), every step kept for Undo / Redo.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

from .ink import PPC

R = 10  # px: half the width of a ribbon
STEP = 0.5  # px: the raster a cross-section is described on
REACH = 12.0  # px: how far to each side of a stroke its cross-section is taken
TIP = 26  # px: the end of a stroke kept as a ribbon of its own (the tail of the pen and a little of the stroke)
ROOM = 48  # px: paper around a glyph on which ink may be drawn (``Sheet``)
STEPS = 200  # steps kept for Undo
OVER = 0.15  # of the weaker ink is added where ink is drawn on ink
ENOUGH = 150  # px of clean stroke: a glyph with less borrows ink from its neighbours
SOURCES = ("fracbar", "overline", "underline", "dash", "minus")  # the long strokes of a library


# ---- the strokes of a picture: which way they run, where their middle is -----------------------------

@dataclass
class Field:
    """A picture of ink and, at every pixel, the direction ACROSS the stroke there - the direction
    in which the ink changes most (the structure tensor) - and how much it is one direction only
    (1 on a stroke that runs alone, little at a crossing, a knot, a blob)."""

    a: np.ndarray
    s: np.ndarray  # the picture, calmed a little
    nx: np.ndarray
    ny: np.ndarray
    one_way: np.ndarray
    level: float  # the amount of ink of a full stroke


def field_of(a: np.ndarray) -> Field:
    a = np.asarray(a, np.float32)
    ink = a > 0.3
    level = float(np.percentile(a[ink], 80)) if ink.sum() >= 30 else 1.5
    s = cv2.GaussianBlur(a, (0, 0), 1.0)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    jxx, jxy, jyy = (cv2.GaussianBlur(v, (0, 0), 2.5) for v in (gx * gx, gx * gy, gy * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    one_way = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-9)
    return Field(a, s, np.cos(theta), np.sin(theta), one_way, max(level, 0.5))


def _middles(f: Field, least: float = 0.55, one_way: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """(rows, columns) of the pixels on the middle line of a stroke that runs alone."""
    ys, xs = np.nonzero((f.s > least * f.level) & (f.one_way > one_way))
    if not len(xs):
        return ys, xs
    beside = lambda k: map_coordinates(f.s, [ys + k * f.ny[ys, xs], xs + k * f.nx[ys, xs]], order=1, mode="constant")
    top = (f.s[ys, xs] >= beside(1.0)) & (f.s[ys, xs] >= beside(-1.0))
    return ys[top], xs[top]


@dataclass
class Strokes:
    """How the strokes of a picture of ink are made."""

    width: float  # px at half height
    core: float  # amount of ink in the middle of a stroke
    profile: np.ndarray  # the mean cross-section, 1 in the middle: at -REACH .. REACH, every STEP px
    measured: int = 0  # at so many places (0: nothing could be measured - the usual stroke)

    @property
    def soft(self) -> float:
        """How soft the edge is: px between 75 % and 25 % of the middle."""
        half = self.profile[len(self.profile) // 2:]
        d = np.arange(len(half)) * STEP
        below = lambda level: float(d[np.argmax(half < level)]) if (half < level).any() else float(d[-1])
        return below(0.25) - below(0.75)


def _across() -> np.ndarray:
    return np.arange(-REACH, REACH + STEP / 2, STEP)


def _width(p: np.ndarray, d: np.ndarray | None = None) -> float:
    """px between the two places where a cross-section is at half of its middle."""
    d = _across() if d is None else d
    step = float(d[1] - d[0])
    on = np.where(p >= 0.5 * float(p.max()))[0]
    if not len(on):
        return 0.0
    half = 0.5 * float(p.max())
    i0, i1 = int(on[0]), int(on[-1])
    left = d[i0] - step * (p[i0] - half) / max(p[i0] - p[i0 - 1], 1e-6) if i0 > 0 else d[i0]
    right = d[i1] + step * (p[i1] - half) / max(p[i1] - p[i1 + 1], 1e-6) if i1 + 1 < len(p) else d[i1]
    return float(right - left)


def usual_strokes(core: float = 1.5) -> Strokes:
    """The stroke of a ball pen as a phone sees it (the middle of the author's letters): for a
    picture too small to be measured - a dot, a comma."""
    d = _across()
    p = np.exp(-0.5 * (d / 2.8) ** 2).astype(np.float32)
    return Strokes(_width(p), core, p, 0)


def strokes_of(a: np.ndarray, field: Field | None = None) -> Strokes:
    """The strokes of a picture of ink: its cross-section taken across the strokes at up to 400
    places of their middle lines (where one stroke runs alone), the middle of all of them."""
    f = field or field_of(a)
    if (f.a > 0.3).sum() < 60:
        return usual_strokes(f.level)
    ys, xs = _middles(f)
    if len(xs) < 12:
        return usual_strokes(f.level)
    if len(xs) > 400:
        pick = np.linspace(0, len(xs) - 1, 400).astype(int)
        ys, xs = ys[pick], xs[pick]
    d = _across()
    prof = map_coordinates(f.a, [ys[:, None] + d[None, :] * f.ny[ys, xs][:, None], xs[:, None] + d[None, :] * f.nx[ys, xs][:, None]],
                           order=1, mode="constant")
    mid = len(d) // 2
    peak = prof[:, mid - 6: mid + 7].max(1)  # (within 3 px of the middle line)
    far = int(round(9.0 / STEP))  # one stroke alone: the ink is gone 9 px to either side
    keep = (peak > 0.5 * f.level) & (prof[:, :mid - far].max(1) < 0.3 * peak) & (prof[:, mid + far + 1:].max(1) < 0.3 * peak)
    prof, peak = prof[keep], peak[keep]
    if len(prof) < 12:
        return usual_strokes(f.level)
    prof = prof / peak[:, None]
    out = []  # every cross-section with the middle between its two half-height places at 0
    for p in prof:
        i0 = i1 = mid - 6 + int(np.argmax(p[mid - 6: mid + 7]))
        while i0 > 0 and p[i0 - 1] >= 0.5:
            i0 -= 1
        while i1 + 1 < len(p) and p[i1 + 1] >= 0.5:
            i1 += 1
        out.append(np.interp(d + 0.5 * (d[i0] + d[i1]), d, p, left=0.0, right=0.0))
    p = np.median(np.asarray(out), 0)
    p = np.clip(0.5 * (p + p[::-1]) / max(float(p.max()), 1e-6), 0.0, 1.0).astype(np.float32)  # (the same to both sides)
    return Strokes(_width(p), float(np.median(peak)), p, len(out))


def trace(a: np.ndarray, field: Field | None = None) -> list[tuple[np.ndarray, bool, bool]]:
    """The middle lines of the strokes of a picture: [(points (n, 2) of x, y, about a pixel apart,
    does the stroke END at the line's first point, does it end at its last)].

    A line is begun on the middle of a stroke that runs alone and followed both ways, a pixel at
    a time, kept on the darkest ink across the stroke; it stops where the ink ends (a free end:
    the pen was put down or lifted there), at a crossing or a knot (the ink has no one direction
    there), at a corner, at the edge of the picture, and where another line has been."""
    f = field or field_of(a)
    h, w = f.s.shape
    ys, xs = _middles(f, 0.5, 0.6)
    if not len(xs):
        return []
    order = np.argsort(-(f.s[ys, xs] * f.one_way[ys, xs]))
    taken = np.zeros((h, w), np.uint8)
    offs = (-1.0, -0.5, 0.0, 0.5, 1.0)

    def at(v: np.ndarray, x: float, y: float) -> float:
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        if x0 < 0 or y0 < 0 or x0 + 1 >= w or y0 + 1 >= h:
            return 0.0
        fx, fy = x - x0, y - y0
        return float(v[y0, x0] * (1 - fx) * (1 - fy) + v[y0, x0 + 1] * fx * (1 - fy) + v[y0 + 1, x0] * (1 - fx) * fy + v[y0 + 1, x0 + 1] * fx * fy)

    def walk(x: float, y: float, sign: float) -> tuple[list[tuple[float, float]], bool]:
        xi, yi = int(round(x)), int(round(y))
        tx, ty = -f.ny[yi, xi] * sign, f.nx[yi, xi] * sign
        pts: list[tuple[float, float]] = []
        seen: dict[tuple[int, int], int] = {(xi, yi): 0}
        for k in range(1, 4000):
            qx, qy = x + tx, y + ty
            xi, yi = int(round(qx)), int(round(qy))
            if not (1 <= xi < w - 1 and 1 <= yi < h - 1):
                return pts, False
            ax, ay = float(f.nx[yi, xi]), float(f.ny[yi, xi])
            best = max(offs, key=lambda o: at(f.s, qx + o * ax, qy + o * ay))
            qx, qy = qx + best * ax, qy + best * ay
            xi, yi = int(round(qx)), int(round(qy))
            if not (1 <= xi < w - 1 and 1 <= yi < h - 1):
                return pts, False
            if f.s[yi, xi] < 0.4 * f.level:
                return pts, True  # the ink ends
            if f.one_way[yi, xi] < 0.3 or taken[yi, xi]:
                return pts, False  # a crossing, a knot; another line
            if seen.get((xi, yi), k) < k - 6:
                return pts, False  # round a loop and back on its own way
            nx_, ny_ = -float(f.ny[yi, xi]), float(f.nx[yi, xi])
            if nx_ * tx + ny_ * ty < 0:
                nx_, ny_ = -nx_, -ny_
            if nx_ * tx + ny_ * ty < 0.55:
                return pts, False  # a corner
            tx, ty = 0.5 * (tx + nx_), 0.5 * (ty + ny_)
            n = max(float(np.hypot(tx, ty)), 1e-9)
            tx, ty = tx / n, ty / n
            x, y = qx, qy
            seen.setdefault((xi, yi), k)
            pts.append((x, y))
        return pts, False

    lines = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        if taken[y, x]:
            continue
        fwd, free_end = walk(x, y, 1.0)
        back, free_start = walk(x, y, -1.0)
        pts = np.array(back[::-1] + [(float(x), float(y))] + fwd, float)
        cv2.polylines(taken, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness=7)
        if len(pts) >= 16:
            lines.append((pts, free_start, free_end))
    return lines


# ---- real ink to draw with -------------------------------------------------------------------------

def _evenly(pts: np.ndarray, calm: float = 1.5) -> np.ndarray:
    """A way with a point every pixel, a little calmer than it was walked."""
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1] + 1e-6, 1.0)
    x, y = np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])
    if calm > 0 and len(t) > 8:
        x, y = gaussian_filter1d(x, calm, mode="nearest"), gaussian_filter1d(y, calm, mode="nearest")
    return np.stack([x, y], 1)


class Ribbons:
    """Real ink for drawn strokes: stretches of strokes, each a picture (2 R + 1 rows across the
    stroke, a column for every pixel along it), and the ends of strokes - the ink of a pen put
    down (``starts``: the stroke begins at the first column) and of a pen that leaves (``ends``:
    it ends at the last).  Every ribbon at one level of ink (1 in the middle of its stroke);
    what it was like where it was written - how dark, how wide - is kept beside it (``kinds``),
    and a stroke is drawn with the ribbons most like the ink that is wanted (``body``, ``tip``)."""

    def __init__(self) -> None:
        self.bodies: list[np.ndarray] = []
        self.starts: list[np.ndarray] = []
        self.ends: list[np.ndarray] = []
        self.kinds: dict[str, list[tuple[float, float]]] = {"bodies": [], "starts": [], "ends": []}  # (ink in the middle, px wide)
        self.width = 0.0  # the usual stroke of the glyph they are for: px wide ...
        self.level = 1.0  # ... and the ink in its middle
        self.own = 0  # px of clean stroke taken from the glyph itself
        self.real = False  # is it ink the writer wrote? (False: made here, no stroke could be taken)

    @property
    def length(self) -> int:
        return sum(b.shape[1] for b in self.bodies)

    # ---- taking ink
    def take(self, a: np.ndarray, width: float | None = None) -> int:
        """The strokes of a picture: every clean stretch of their traced middle lines.  ``width``:
        only stretches that are a stroke of that kind - from half to nearly twice as wide (a
        blot, a double line are no strokes to draw with).  Returns the px of stroke taken."""
        f = field_of(a)
        got = 0
        for pts, free_start, free_end in trace(a, f):
            pts = _evenly(pts)
            if len(pts) < 16:
                continue
            for free, first in ((free_start, True), (free_end, False)):
                if free:  # past the end, so that the tail of the ink is on the ribbon
                    v = (pts[0] - pts[4]) if first else (pts[-1] - pts[-5])
                    more = (pts[0] if first else pts[-1])[None, :] + np.arange(1, 9)[:, None] * (v / max(float(np.hypot(*v)), 1e-9))[None, :]
                    pts = np.concatenate([more[::-1], pts]) if first else np.concatenate([pts, more])
            got += self._ribbon(f.a, pts, free_start, free_end, width, cap=TIP - 10, least=24, level=f.level)
        return got

    def take_flat(self, a: np.ndarray, width: float | None = None) -> int:
        """A long flat stroke - a fraction bar, a minus sign: its middle is where its ink lies,
        column for column."""
        a = np.asarray(a, np.float32)
        cols = np.where((a > 0.3).any(0))[0]
        if len(cols) < 0.45 * PPC:
            return 0
        c0, c1 = max(0, int(cols.min()) - 3), min(a.shape[1], int(cols.max()) + 4)
        xs = np.arange(a.shape[1], dtype=float)
        mass = a.sum(0)
        good = mass > 0.5
        if good.sum() < 8:
            return 0
        yc = (a * np.arange(a.shape[0])[:, None]).sum(0) / np.maximum(mass, 1e-6)
        yc = gaussian_filter1d(np.interp(xs, xs[good], yc[good]), 4.0)
        pts = np.stack([xs[c0:c1], yc[c0:c1]], 1)
        long = len(cols) >= PPC
        level = float(np.percentile(a[a > 0.3], 80))
        return self._ribbon(a, pts, True, True, None, cap=16 if long else 12, least=48 if long else 24, level=level)

    def _ribbon(self, a: np.ndarray, pts: np.ndarray, free_start: bool, free_end: bool, width: float | None,
                cap: int, least: int, level: float) -> int:
        tx, ty = np.gradient(pts[:, 0]), np.gradient(pts[:, 1])
        norm = np.maximum(np.hypot(tx, ty), 1e-9)
        nx, ny = -ty / norm, tx / norm
        d = np.arange(-R, R + 1, dtype=float)[:, None]
        rib = np.maximum(map_coordinates(a, [pts[None, :, 1] + d * ny[None, :], pts[None, :, 0] + d * nx[None, :]],
                                         order=3, mode="constant"), 0.0).astype(np.float32)
        # (the pale skirt of a wide stroke reaches the border of the ribbon: it fades out there
        # instead of ending in a straight line - a reader found drawn ink by "a flat pale patch
        # with straight, blocky edges")
        rib *= np.clip((R - np.abs(d)) / 3.0, 0.0, 1.0).astype(np.float32) ** 0.5
        n = rib.shape[1]
        top = rib[R - 3: R + 4].max(0)
        wide = (rib > 0.5 * np.maximum(top, 1e-3)[None, :]).sum(0)
        med_w, med_p = float(np.median(wide)), float(np.median(top))
        if med_p < 0.3 * level or med_w < 2:
            return 0
        # clean stretches only: no place where the pen was set down twice or the stroke runs dry,
        # and nothing of a neighbour beside the stroke.  His strokes are ragged - wider and
        # narrower, darker and paler from one pixel to the next, and that IS the ink that is
        # wanted: a stretch ends where it is otherwise for some pixels on end, not at every one.
        clean = (wide <= 1.45 * med_w) & (wide >= 0.55 * med_w) & (top >= 0.6 * med_p) & (top <= 1.5 * med_p)
        clean &= np.maximum(rib[:2].max(0), rib[-2:].max(0)) < 0.3 * top
        clean = median_filter(clean.astype(np.uint8), 9, mode="nearest") > 0
        mine = _width(np.median(rib[:, clean] / np.maximum(top[clean], 1e-3)[None, :], 1), d[:, 0]) if clean.sum() >= 8 else 0.0
        if mine < 2.0 or (width and not 0.5 <= mine / width <= 1.9):
            return 0

        def keep(name: str, r: np.ndarray, part: slice) -> None:
            # (one level for all: what is left is the grain inside a stroke; how dark and how wide
            # THIS stretch was is kept beside it)
            dark = float(np.median(top[part][clean[part]])) if clean[part].any() else med_p
            wide_here = float(np.median(wide[part][clean[part]])) if clean[part].any() else med_w
            getattr(self, name).append(np.ascontiguousarray(r / max(dark, 1e-3), np.float32))
            self.kinds[name].append((dark, mine * wide_here / max(med_w, 1e-3)))
        tip = cap + 10
        if free_start and n > tip and clean[cap - 2: tip].mean() > 0.6:
            keep("starts", rib[:, :tip], slice(cap - 2, tip))
        if free_end and n > tip and clean[n - tip: n - cap + 2].mean() > 0.6:
            keep("ends", rib[:, n - tip:], slice(n - tip, n - cap + 2))
        lo, hi = (cap if free_start else 2), (n - cap if free_end else n - 2)
        got = 0
        if hi - lo >= least:
            edge = np.diff(np.concatenate([[0], clean[lo:hi].astype(np.int8), [0]]))
            for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
                if e - s >= least:
                    keep("bodies", rib[:, lo + s: lo + e], slice(lo + s, lo + e))
                    got += int(e - s)
        return got

    def ready(self, width: float, level: float = 1.0) -> "Ribbons":
        """Nothing more is taken: what no stroke gave is made (``real`` says so).  ``width``,
        ``level``: the usual stroke of the glyph the ribbons are for."""
        self.real = bool(self.bodies)
        self.width, self.level = float(width), float(level)
        rng = np.random.default_rng(1)
        d = np.arange(-R, R + 1, dtype=float)[:, None]
        if not self.bodies:  # no stroke anywhere: the cross-section and the unrest of a pen, without the grain of his paper
            for _ in range(8):
                n = 400
                half = 0.5 * width + gaussian_filter1d(rng.normal(0, 1.0, n), 30.0) * 2.0
                body = 1.0 / (1.0 + np.exp((np.abs(d) - half[None, :]) / 0.9))
                body *= (1.0 + gaussian_filter1d(rng.normal(0, 1.0, n), 12.0) * 0.35 + gaussian_filter1d(rng.normal(0, 1.0, n), 2.0) * 0.1)[None, :]
                body *= 1.0 + cv2.GaussianBlur(rng.normal(0, 1.0, body.shape).astype(np.float32), (0, 0), 0.9) * 0.22
                self.bodies.append(np.maximum(body, 0.0).astype(np.float32))
                self.kinds["bodies"].append((self.level, self.width))
        k = np.arange(TIP, dtype=float)[None, :]
        long = [(b, kind) for b, kind in zip(self.bodies, self.kinds["bodies"]) if b.shape[1] >= TIP] \
            or [(np.pad(b, ((0, 0), (0, TIP)), mode="edge"), kind) for b, kind in zip(self.bodies, self.kinds["bodies"])]
        if not self.starts:  # the pen put down, the pen lifted: bodies that fade
            self.starts = [(b[:, :TIP] / (1.0 + np.exp((5.0 - k) / 1.6))).astype(np.float32) for b, _ in long[:8]]
            self.kinds["starts"] = [kind for _, kind in long[:8]]
        if not self.ends:
            self.ends = [(b[:, -TIP:] / (1.0 + np.exp((k - (TIP - 7.0)) / 2.4))).astype(np.float32) for b, _ in long[:8]]
            self.kinds["ends"] = [kind for _, kind in long[:8]]
        return self

    @classmethod
    def for_glyph(cls, a: np.ndarray, near=(), lib=None, like: Strokes | None = None) -> "Ribbons":
        """Ink to draw on the glyph ``a`` with: its own strokes; if they are not ``ENOUGH``, the
        strokes of the pictures ``near`` (glyphs written beside it on its page: the nearest
        first), then the long strokes of the library ``lib`` - made as wide as its own."""
        like = like or strokes_of(a)
        out = cls()
        out.own = out.take(a, like.width)
        for b in near:  # (also when its own are enough: of more stretches more are like the ink that is wanted)
            if out.length >= 5 * ENOUGH and len(out.starts) >= 3 and len(out.ends) >= 3:
                break
            out.take(b, like.width)
        if lib is not None and (out.length < ENOUGH or not out.starts or not out.ends):
            for label in SOURCES:
                for g in lib.by_label.get((label, 0), []):
                    if g.source != "synth" and g.a is not None and g.w >= 0.45 * PPC and g.asc + g.desc <= 0.45 * PPC:
                        out.take_flat(g.a, like.width)
                        if out.length >= 6 * ENOUGH:
                            break
        return out.ready(like.width, like.core)

    # ---- giving ink
    @staticmethod
    def _join(a: np.ndarray, b: np.ndarray, x: int = 6) -> np.ndarray:
        x = max(1, min(x, a.shape[1], b.shape[1]))
        w = np.linspace(0.0, 1.0, x, dtype=np.float32)[None, :]
        return np.concatenate([a[:, :-x], a[:, -x:] * (1 - w) + b[:, :x] * w, b[:, x:]], 1)

    def _alike(self, name: str, level: float | None, width: float | None) -> np.ndarray:
        """For every ribbon of a kind: how likely it is taken for ink that is ``level`` dark and
        ``width`` wide - the nearer its own stroke was to that, the likelier."""
        level, width = level or self.level, width or self.width
        kinds = np.asarray(self.kinds[name], float).reshape(-1, 2)
        w = np.exp(-(np.log(np.maximum(kinds[:, 0], 1e-3) / level) / 0.25) ** 2 - (np.log(np.maximum(kinds[:, 1], 1e-3) / width) / 0.22) ** 2) + 1e-4
        return w / w.sum()

    def _fitted(self, r: np.ndarray, was: float, width: float | None) -> np.ndarray:
        """A ribbon made as wide as the stroke that is wanted (and as long, for that width) - only
        if it is not nearly that wide already: every resampling takes a little of its grain."""
        scale = (width or self.width) / max(was, 1e-3)
        if abs(scale - 1.0) <= 0.15:
            return r
        rows = np.arange(-R, R + 1, dtype=float)[:, None] / scale + R
        cols = np.arange(0.0, r.shape[1] - 1 + 1e-6, 1.0 / scale)[None, :]
        shape = (2 * R + 1, cols.shape[1])
        return np.maximum(map_coordinates(r, [np.broadcast_to(rows, shape), np.broadcast_to(cols, shape)], order=3, mode="constant"),
                          0.0).astype(np.float32)

    def tip(self, rng: np.random.Generator, name: str, level: float | None = None, width: float | None = None) -> np.ndarray:
        """The ink of a pen put down (``name`` "starts") or of a pen that leaves ("ends"), like
        ink that is ``level`` dark and ``width`` wide."""
        i = int(rng.choice(len(self.kinds[name]), p=self._alike(name, level, width)))
        return self._fitted(getattr(self, name)[i], self.kinds[name][i][1], width)

    def body(self, rng: np.random.Generator, n: int, level: float | None = None, width: float | None = None) -> np.ndarray:
        """Real ink for the middle of a stroke ``n`` px long, like ink that is ``level`` dark and
        ``width`` wide (None: the usual stroke of the glyph): stretches of strokes, joined - each
        as it is or turned over (the other way round, upside down)."""
        alike = self._alike("bodies", level, width)
        out = None
        while out is None or out.shape[1] < n:
            i = int(rng.choice(len(self.bodies), p=alike))
            b = self._fitted(self.bodies[i], self.kinds["bodies"][i][1], width)
            take = int(min(b.shape[1], rng.integers(40, 260)))
            s = int(rng.integers(0, b.shape[1] - take + 1))
            piece = b[:, s: s + take]
            if rng.random() < 0.5:
                piece = piece[:, ::-1]
            if rng.random() < 0.5:
                piece = piece[::-1, :]
            out = piece if out is None else self._join(out, piece)
        return out[:, :n]

    def ribbon(self, body: np.ndarray, n: int, start: np.ndarray | None, end: np.ndarray | None) -> np.ndarray:
        """``n`` px of ink: the first columns of ``body``, with the ink of a pen put down in
        front (``start``) and of a pen that leaves behind (``end``) - or without, where the
        stroke goes on from ink that is there."""
        n = max(int(n), 2)
        if start is not None and end is not None and n <= start.shape[1] + end.shape[1] - 6:
            h = max(1, n // 2)  # a stroke shorter than a start and an end: half of each
            return self._join(start[:, :h], end[:, -(n - h + min(6, h)):], min(6, h))[:, :n]
        out = body[:, :n]
        if start is not None:
            k = min(start.shape[1], n)
            out = self._join(start[:, :k], out[:, max(k - 6, 0):], min(6, k))[:, :n]
        if end is not None:
            k = min(end.shape[1], n)
            out = self._join(out[:, :n - k + min(6, k)], end[:, -k:], min(6, k))[:, :n]
        if out.shape[1] < n:
            out = np.pad(out, ((0, 0), (0, n - out.shape[1])))
        # (an end that goes on from ink comes out of that ink with a round nose: where a little
        # of it lies on paper it must not be a stroke cut off square - the reader of the first
        # blind set found one by its "almost square top edge")
        k = min(int(self.width) + 3, n // 2)
        if k >= 2:
            across = np.abs(np.arange(-R, R + 1, dtype=np.float32))[:, None]
            along = (np.arange(k, dtype=np.float32)[None, :] + 1.0) / k
            reach = (0.5 * self.width + 2.0) * np.sqrt(np.clip(1.0 - (1.0 - along) ** 2, 0.0, 1.0))
            nose = np.clip((reach - across) / 1.5 + 0.5, 0.0, 1.0)
            out = np.array(out, np.float32)
            if start is None:
                out[:, :k] *= nose
            if end is None:
                out[:, -k:] *= nose[:, ::-1]
        return out


# ---- drawing ---------------------------------------------------------------------------------------

def smooth(points) -> np.ndarray:
    """The way of the mouse as the way of a pen: a point every pixel, the corners of a hand on a
    mouse taken out (2.5 px), the two ends where they are."""
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 2:
        return p
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    keep = np.concatenate([[True], seg > 1e-6])
    p, seg = p[keep], seg[keep[1:]]
    if len(p) < 2:
        return p[:1]
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1])) + 1, 2))
    x, y = np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])
    k = min(10, len(t) - 1)
    if k >= 2:
        # (the ends stay where they are: the way is carried on past each of them, turned about
        # that end, before it is smoothed)
        calm = lambda v: gaussian_filter1d(np.concatenate([2 * v[0] - v[k:0:-1], v, 2 * v[-1] - v[-2:-k - 2:-1]]),
                                           2.5, mode="nearest")[k:-k]
        x, y = calm(x), calm(y)
    return np.stack([x, y], 1)


class Brush:
    """Draws strokes with the ink of ``ribbons``, as dark as the strokes ``like``.  ``size``:
    thicker or thinner than they are, on the user's word (1 = as written) - the ribbon is made
    that much larger or smaller, along the stroke as across it, so that the tail of a thin
    stroke is a thin stroke's tail; a thinner stroke is a little paler too, as his hairlines are."""

    def __init__(self, ribbons: Ribbons, like: Strokes, size: float = 1.0):
        self.ribbons, self.like, self.size = ribbons, like, float(size)
        self.gain = like.core * min(1.0, self.size) ** 0.6
        self.top = 1.3 * like.core  # ink on ink: no darker than this (or than what is there)

    def layer(self, way: np.ndarray, body: np.ndarray, from_ink: bool, to_ink: bool,
              rng: np.random.Generator, dark: tuple[float, float] = (1.0, 1.0)) -> tuple[np.ndarray, int, int] | None:
        """The ink of one stroke along ``way`` ((n, 2): x, y; from ``smooth``): (its picture, the
        column and the row of the picture's corner).  ``body``: the ink for its middle
        (``Ribbons.body``; the same for every call while the stroke is being drawn - the ink that
        is drawn must not change under the hand).  ``from_ink`` / ``to_ink``: it begins / ends on
        ink that is there and has no start / no end of its own.  ``dark``: how dark it is at its
        beginning and at its end, against the usual stroke of the glyph (a stroke that goes on
        from a pale hairline begins as pale).

        Every pixel near the way takes its ink from ONE place of the ribbon - the place it has
        along and across the nearest piece of the way: the ribbon is read once, nothing is
        averaged, its grain stays as sharp as it is."""
        way = np.asarray(way, float)
        if len(way) < 2:
            # the pen was put down and lifted: a dot as wide as a stroke
            w = max(2.0, 0.6 * self.like.width * self.size)
            way = np.array([[way[0, 0] - w / 2, way[0, 1]], [way[0, 0] + w / 2, way[0, 1]]])
            from_ink = to_ink = False
        seg = np.hypot(np.diff(way[:, 0]), np.diff(way[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(s[-1])
        if length < 0.5:
            return None
        t = np.arange(0.0, length + 0.17, 0.34)
        x, y = np.interp(t, s, way[:, 0]), np.interp(t, s, way[:, 1])
        tx, ty = np.gradient(x, t), np.gradient(y, t)
        norm = np.maximum(np.hypot(tx, ty), 1e-9)
        tx, ty = tx / norm, ty / norm
        nx, ny = -ty, tx
        n = int(np.ceil(length / self.size)) + 1
        start = None if from_ink else self.ribbons.tip(rng, "starts", self.like.core * dark[0])
        end = None if to_ink else self.ribbons.tip(rng, "ends", self.like.core * dark[1])
        if body.shape[1] < n:
            body = np.concatenate([body] + [body[:, ::-1], body] * (n // (2 * body.shape[1]) + 1), 1)
        rib = self.ribbons.ribbon(body, n, start, end)
        if dark != (1.0, 1.0):
            rib = rib * np.linspace(dark[0], dark[1], rib.shape[1], dtype=np.float32)[None, :]
        reach = R * self.size
        d = np.arange(-np.ceil(reach), np.ceil(reach) + 0.25, 0.5)
        px = x[None, :] + d[:, None] * nx[None, :]
        py = y[None, :] + d[:, None] * ny[None, :]
        x0, y0 = int(np.floor(px.min())) - 1, int(np.floor(py.min())) - 1
        bw, bh = int(np.ceil(px.max())) + 2 - x0, int(np.ceil(py.max())) + 2 - y0
        ix, iy = np.rint(px).astype(int) - x0, np.rint(py).astype(int) - y0
        # the place of every pixel's own middle along and across the way, from the sample nearest to it
        along = np.broadcast_to(t[None, :], px.shape) + (ix + x0 - px) * tx[None, :] + (iy + y0 - py) * ty[None, :]
        side = np.broadcast_to(d[:, None], px.shape) + (ix + x0 - px) * nx[None, :] + (iy + y0 - py) * ny[None, :]
        # (the sample that lies nearest to the middle of the stroke has the last word)
        order = np.argsort(-np.abs(side).ravel(), kind="stable")
        flat = (iy * bw + ix).ravel()[order]
        ta = np.full(bw * bh, -1.0)
        sa = np.zeros(bw * bh)
        ta[flat] = along.ravel()[order]
        sa[flat] = side.ravel()[order]
        on = ta >= 0
        vals = np.zeros(bw * bh, np.float32)
        # (read with a spline: the ragged edge and the grain of the ribbon stay as sharp as they are)
        vals[on] = np.maximum(map_coordinates(rib, [sa[on] / self.size + R, np.clip(ta[on], 0.0, length) / self.size],
                                              order=3, mode="constant"), 0.0)
        return vals.reshape(bh, bw) * self.gain, x0, y0


def lay(picture: np.ndarray, ink: np.ndarray, x0: int, y0: int, top: float) -> None:
    """Ink drawn onto a picture, in place.  On paper it lies as it is; on ink that is there it
    does not add up (a stroke that goes on from another must not end in a knot) - only a little
    of the weaker ink comes on top (``OVER``), no darker than ``top`` or than what was there."""
    h, w = picture.shape
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + ink.shape[1], w), min(y0 + ink.shape[0], h)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ink[cy0 - y0: cy1 - y0, cx0 - x0: cx1 - x0]
    part = picture[cy0:cy1, cx0:cx1]
    both = np.maximum(part, sub) + OVER * np.minimum(part, sub)
    part[:] = np.minimum(both, np.maximum(np.maximum(part, sub), top))


def rub(picture: np.ndarray, a: tuple[float, float], b: tuple[float, float], radius: float, soft: float) -> None:
    """Ink taken off a picture, in place, under a round tip moved from ``a`` to ``b`` (x, y):
    all of it inside ``radius``, none ``soft`` px further out."""
    h, w = picture.shape
    reach = radius + soft + 1.0
    x0, x1 = int(max(np.floor(min(a[0], b[0]) - reach), 0)), int(min(np.ceil(max(a[0], b[0]) + reach) + 1, w))
    y0, y1 = int(max(np.floor(min(a[1], b[1]) - reach), 0)), int(min(np.ceil(max(a[1], b[1]) + reach) + 1, h))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    vx, vy = b[0] - a[0], b[1] - a[1]
    along = np.clip(((xx - a[0]) * vx + (yy - a[1]) * vy) / max(vx * vx + vy * vy, 1e-9), 0.0, 1.0)
    dist = np.hypot(xx - (a[0] + along * vx), yy - (a[1] + along * vy))
    stays = np.clip((dist - radius) / max(soft, 1e-3), 0.0, 1.0)
    picture[y0:y1, x0:x1] *= stays * stays * (3.0 - 2.0 * stays)


# ---- the picture while it is edited ----------------------------------------------------------------

class Sheet:
    """The picture of a glyph while its ink is edited: the glyph with ``ROOM`` px of paper around
    it, what the mouse does to it stroke by stroke (``press`` / ``move`` / ``release``), and every
    state it was in (``undo`` / ``redo``).

    Coordinates are pixels of this picture: the glyph's own picture begins at (``ROOM``, ``ROOM``).
    ``ribbons``: the ink to draw with (``Ribbons.for_glyph``; None: the glyph's own strokes
    alone, and what they do not give is made)."""

    def __init__(self, a: np.ndarray, ribbons: Ribbons | None = None, seed: int = 0):
        self.own = np.asarray(a, np.float32)
        self.first = np.pad(self.own, ROOM).astype(np.float32)  # as it was when the editing began ...
        self.start = self.first  # ... and as it was last saved
        self.a = self.start.copy()
        self.like = strokes_of(self.own)
        self._ribbons = ribbons  # (made when the first stroke is drawn: following every stroke of a word takes a moment)
        self.rng = np.random.default_rng(seed)
        self._brushes: dict[float, Brush] = {}
        self.past: list[np.ndarray] = []  # the states before each step that was made ...
        self.ahead: list[np.ndarray] = []  # ... and the ones that were taken back
        self._tool = None  # while the mouse is down: "draw" | "erase"
        self._way: list[tuple[float, float]] = []
        self._before: np.ndarray | None = None
        self._body: np.ndarray | None = None

    # ---- how thick, how large
    @property
    def ribbons(self) -> Ribbons:
        if self._ribbons is None:
            self._ribbons = Ribbons.for_glyph(self.own, like=self.like)
        return self._ribbons

    @ribbons.setter
    def ribbons(self, ribbons: Ribbons) -> None:
        self._ribbons = ribbons
        self._brushes.clear()

    def brush(self, size: float = 1.0) -> Brush:
        size = round(float(size), 2)
        if size not in self._brushes:
            self._brushes[size] = Brush(self.ribbons, self.like, size)
        return self._brushes[size]

    def pen_width(self, size: float = 1.0) -> float:
        """px: how wide a drawn stroke is at half of its ink."""
        return self.like.width * float(size)

    # ---- one stroke of the mouse
    def press(self, tool: str, x: float, y: float, size: float = 1.0) -> None:
        """The mouse goes down at (x, y).  ``tool``: "draw" (``size``: thickness against the
        glyph's own strokes) or "erase" (``size``: px across the tip)."""
        self.release()
        self._tool, self._size = tool, float(size)
        self._way = [(float(x), float(y))]
        self._before = self.a.copy()
        if tool == "draw":
            self._seed = int(self.rng.integers(1 << 31))
            self._on_ink = self._inked(x, y)
            self._dark = self._dark_at(x, y) if self._on_ink else 1.0
            # (ink like the ink it goes on from: as dark, as wide - a hairline goes on as a hairline)
            self._body = self.ribbons.body(self.rng, 2400, self.like.core * self._dark, self._wide_at(x, y) if self._on_ink else None)
            self._redraw()
        else:
            rub(self.a, self._way[0], self._way[0], self._size / 2.0, self._soft())

    def move(self, x: float, y: float) -> None:
        if self._tool is None:
            return
        last = self._way[-1]
        if abs(x - last[0]) + abs(y - last[1]) < 0.2:
            return
        self._way.append((float(x), float(y)))
        if self._tool == "draw":
            self._redraw()
        else:
            rub(self.a, last, self._way[-1], self._size / 2.0, self._soft())

    def release(self) -> bool:
        """The mouse goes up: the stroke is a step that can be taken back.  True if ink changed."""
        if self._tool is None:
            return False
        self._tool = None
        changed = not np.array_equal(self.a, self._before)
        if changed:
            self.past.append(self._before)
            del self.past[:-STEPS]
            self.ahead.clear()
        self._before = self._body = None
        self._way = []
        return changed

    @property
    def busy(self) -> bool:
        return self._tool is not None

    def _soft(self) -> float:
        return float(np.clip(self.like.soft, 1.0, 3.5))

    def _inked(self, x: float, y: float) -> bool:
        """Does ink lie at (x, y) of the picture as it was before this stroke - enough of it to
        be a stroke one goes on from?"""
        h, w = self._before.shape
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            return False
        part = self._before[max(yi - 1, 0): yi + 2, max(xi - 1, 0): xi + 2]
        return float(part.max()) > 0.45 * self.like.core

    def _dark_at(self, x: float, y: float) -> float:
        """How dark the ink around (x, y) was before this stroke, against the usual stroke of the
        glyph: a stroke that goes on from it goes on as dark."""
        h, w = self._before.shape
        xi, yi = int(round(x)), int(round(y))
        part = self._before[max(yi - 5, 0): yi + 6, max(xi - 5, 0): xi + 6]
        ink = part[part > 0.3]
        if len(ink) < 6:
            return 1.0
        return float(np.clip(np.percentile(ink, 85) / max(self.like.core, 1e-3), 0.35, 1.4))

    def _wide_at(self, x: float, y: float) -> float:
        """How wide the stroke at (x, y) was before this stroke, px at half of its ink."""
        h, w = self._before.shape
        xi, yi = int(round(x)), int(round(y))
        x0, y0 = max(xi - 16, 0), max(yi - 16, 0)
        part = self._before[y0: yi + 17, x0: xi + 17]
        level = self._dark_at(x, y) * self.like.core
        far = cv2.distanceTransform((part > 0.5 * level).astype(np.uint8), cv2.DIST_L2, 5)
        near = far[max(yi - y0 - 3, 0): yi - y0 + 4, max(xi - x0 - 3, 0): xi - x0 + 4]
        wide = 2.0 * float(near.max()) - 1.0 if near.size else self.like.width
        return float(np.clip(wide, 0.55 * self.like.width, 1.6 * self.like.width))

    def _redraw(self) -> None:
        """The stroke that is being drawn, laid anew on the picture as it was before it."""
        way = smooth(self._way)
        brush = self.brush(self._size)
        to_ink = len(way) > 1 and self._inked(*way[-1])
        # (a generator begun anew every time: the start and the end of the stroke are the same
        # ones from the first movement of the mouse to the last)
        got = brush.layer(way, self._body, self._on_ink, to_ink, np.random.default_rng(self._seed),
                          (self._dark, self._dark_at(*way[-1]) if to_ink else self._dark))
        self.a[:] = self._before
        if got is not None:
            lay(self.a, got[0], got[1], got[2], brush.top)

    # ---- back and forward
    def undo(self) -> bool:
        if self.busy or not self.past:
            return False
        self.ahead.append(self.a)
        self.a = self.past.pop()
        return True

    def redo(self) -> bool:
        if self.busy or not self.ahead:
            return False
        self.past.append(self.a)
        self.a = self.ahead.pop()
        return True

    def start_over(self, a: np.ndarray | None = None, at: tuple[int, int] = (0, 0)) -> bool:
        """The picture as it was when the editing began - or the glyph ``a`` as it was written,
        before anything was ever changed (``at``: where its corner lies in the glyph's picture
        of today, which may have grown: dx, dy) - as one more step that can be taken back."""
        if self.busy:
            return False
        if a is None:
            new = self.first
        else:
            a = np.asarray(a, np.float32)
            new = np.zeros_like(self.a)
            x0, y0 = ROOM + int(at[0]), ROOM + int(at[1])
            h, w = min(a.shape[0], new.shape[0] - y0), min(a.shape[1], new.shape[1] - x0)
            if x0 < 0 or y0 < 0 or h <= 0 or w <= 0:
                return False
            new[y0:y0 + h, x0:x0 + w] = a[:h, :w]
        if np.array_equal(new, self.a):
            return False
        self.past.append(self.a)
        del self.past[:-STEPS]
        self.ahead.clear()
        self.a = new.copy()
        return True

    @property
    def changed(self) -> bool:
        """Is the picture another one than when the editing began (or than it was last saved)?"""
        return not np.array_equal(self.a, self.start)

    def saved(self) -> None:
        """The picture as it is was saved: that is what "changed" is counted from now."""
        self.start = self.a.copy()

    # ---- what is saved
    def result(self) -> tuple[np.ndarray, int, int]:
        """(the glyph's new picture, dx, dy): the glyph's own picture, larger only where ink was
        drawn past its edge (with a rim of 3 px, as far as the paper goes); (dx, dy) is where
        the corner of the old picture lies in the new one."""
        h, w = self.own.shape
        ys, xs = np.nonzero(self.a > 0.02)
        x0, y0, x1, y1 = ROOM, ROOM, ROOM + w, ROOM + h
        if len(xs):
            x0, y0 = min(x0, max(int(xs.min()) - 3, 0)), min(y0, max(int(ys.min()) - 3, 0))
            x1, y1 = max(x1, min(int(xs.max()) + 4, self.a.shape[1])), max(y1, min(int(ys.max()) + 4, self.a.shape[0]))
        return self.a[y0:y1, x0:x1].copy(), ROOM - x0, ROOM - y0
