"""Drawings: axes, curves, hatching - drawn with the writer's own strokes.

No page of the writer holds a drawing, so nothing here is a copy of one.  What is his: the ink.
A stroke is a RIBBON cut from his real long strokes (fraction bars): for every step along the
stroke the cross-section of the ink as it lies on the paper - its width, its edges, its grain, the
blob where the pen is put down and the tail where it leaves.  A path - an axis, a curve, one line
of a hatching - is covered with such ribbons.  The geometry is mine: the mathematical curve, moved
the way a hand moves that draws without a ruler (measured on his long bars: they wander by 0.05 to
0.1 cell over seven cells).  Numbers and letters are his glyphs, set by the formula layout.

Every drawing is reported ("synthesized").
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter

from . import mathparse as mp
from .graphspec import GraphSpec, Label, curve_runs, region
from .ink import PPC
from .layout import Box, Hand, Ink, row_box, shrink_box
from .library import Glyph, Library

C = float(PPC)
R = 10  # px: half the width of a ribbon (his strokes are 6 to 11 px wide at half height)
CAP = 16  # px: the start and the end of a stroke
LABEL_SIZE = 0.85  # numbers and letters of a drawing against the writing of the page
# How far the pen strays to the side of the path it follows (cells, the slowest wave; see
# ``Drawer._wander``).  There is no drawing of his to measure: these are what looks like a line
# drawn without a ruler by somebody who draws carefully.  Raised by a third to a half on
# 2026-11-29 (user: "a bit less smooth and a bit less straight, especially hatching"), and again
# on 2026-11-30 ("good, but not enough ... again a bit less straight and smooth, especially
# hatching; just add a bit more randomness"): 0.042 / 0.034 / 0.023 / 0.017 before that.
AMP_AXIS = 0.052
AMP_LINE = 0.044
AMP_CURVE = 0.030
AMP_HATCH = 0.027


# The unrest of a hand that draws a line without a ruler: bands of waves (how long - cells -
# and how strong against the slowest).  The two longest give a line its bow, the others are the
# hand itself ("too smooth, too ideal" without them - the user on the first drawings; raised on
# 2026-11-30 from 0.26 / 0.09 / 0.035: "less smooth").
UNREST = ((6.0, 1.0), (2.8, 0.5), (1.3, 0.3), (0.62, 0.13), (0.3, 0.055))


def hand_unrest(rng: np.random.Generator, s: np.ndarray, amp: float) -> np.ndarray:
    """Sideways drift of a hand along a path (``s``: arc length in px), in px.

    Each band of ``UNREST`` is NOISE of about that wavelength, not a wave: its humps differ in
    length and height and never repeat.  (Until 2026-11-30 each band was one sine wave with a
    random size.  A line then had the same hump again and again, and where the short waves drew
    a large size and the long ones a small one - both axes of the last drawing of Variant 4,
    set 2: 47 ripples of half a cell along the x axis, as strong as its bow - it looked "made on
    purpose" (user).  Of 400 lines 120 had short waves as strong as the slow ones.)  The long
    bands are as free as they were - a line may be nearly straight or well bowed; the short
    ones keep near their usual strength."""
    s = np.asarray(s, float)
    step = 2.0
    n = int((s[-1] - s[0]) / step) + 2
    m = 1 << int(np.ceil(np.log2(max(4 * n, 16 * 6.0 * C / step))))  # (long against the longest waves: nothing wraps round)
    f = np.maximum(np.fft.rfftfreq(m, d=step), 1e-12)  # cycles per px
    at = int(rng.integers(0, m - n))
    out = np.zeros(n)
    for lam, a in UNREST:
        shape = np.exp(-0.5 * (np.log(f * lam * C) / 0.42) ** 2)
        shape[0] = 0.0
        band = np.fft.irfft(shape * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))), m)
        band /= max(float(band.std()), 1e-12)
        if lam >= 2.0:
            k = float(np.clip(abs(rng.normal()), 0.3, 2.0))
        else:
            k = 0.6 * float(np.exp(np.clip(rng.normal(0.0, 0.25), -0.5, 0.35)))  # (0.6: the usual size of the old single wave)
        out += a / np.sqrt(2.0) * k * band[at:at + n]
    return np.interp(s - s[0], np.arange(n) * step, out) * amp * C


class Pen:
    """Ribbons of real ink: bodies, starts and ends of the writer's long strokes."""

    def __init__(self, lib: Library, rng: np.random.Generator):
        self.rng = rng
        self.bodies: list[np.ndarray] = []
        self.starts: list[np.ndarray] = []
        self.ends: list[np.ndarray] = []
        peaks = []
        for label in ("fracbar", "overline", "underline"):
            for g in lib.variants(label, 0):
                if g.source == "synth" or g.a is None or g.w < 1.0 * C:
                    continue
                self._take(np.asarray(g.a, np.float32), peaks)
        if not self.bodies or not self.starts or not self.ends:
            raise ValueError("no long stroke in the library to draw with")
        self.peak = float(np.median(peaks))
        # one level of ink for all ribbons (what is left is the grain inside a stroke)
        scale = lambda r: r * (self.peak / max(float(np.median(r.max(0))), 1e-3))
        self.bodies = [scale(r) for r in self.bodies]
        self.starts = [scale(r) for r in self.starts]
        self.ends = [scale(r) for r in self.ends]

    def _take(self, a: np.ndarray, peaks: list[float]) -> None:
        cols = np.where((a > 0.3).any(0))[0]
        if len(cols) < C:
            return
        c0, c1 = max(0, int(cols.min()) - 3), min(a.shape[1], int(cols.max()) + 4)
        xs = np.arange(a.shape[1], dtype=float)
        mass = a.sum(0)
        good = mass > 0.5
        yc = (a * np.arange(a.shape[0])[:, None]).sum(0) / np.maximum(mass, 1e-6)
        yc = gaussian_filter1d(np.interp(xs, xs[good], yc[good]), 4.0)
        d = np.arange(-R, R + 1, dtype=float)[:, None]
        rib = map_coordinates(a, [yc[None, c0:c1] + d, np.broadcast_to(xs[None, c0:c1], (2 * R + 1, c1 - c0))],
                              order=1, mode="constant").astype(np.float32)
        top = rib.max(0)
        width = (rib > 0.5 * np.maximum(top, 1e-3)).sum(0)
        med_w, med_p = float(np.median(width)), float(np.median(top))
        # clean stretches only: no place where the pen was set down twice or the stroke runs dry
        clean = (width <= 1.45 * med_w) & (width >= 0.55 * med_w) & (top >= 0.6 * med_p) & (top <= 1.5 * med_p)
        n = rib.shape[1]
        if clean[: CAP + 8].mean() > 0.6:
            self.starts.append(rib[:, : CAP + 10])
        if clean[-(CAP + 8):].mean() > 0.6:
            self.ends.append(rib[:, -(CAP + 10):])
        edge = np.diff(np.concatenate([[0], clean[CAP: n - CAP].astype(np.int8), [0]]))
        for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
            if e - s >= 48:
                self.bodies.append(rib[:, CAP + s: CAP + e])
                peaks.append(float(np.median(top[CAP + s: CAP + e])))

    @staticmethod
    def _join(a: np.ndarray, b: np.ndarray, x: int = 10) -> np.ndarray:
        x = min(x, a.shape[1], b.shape[1])
        w = np.linspace(0.0, 1.0, x, dtype=np.float32)[None, :]
        return np.concatenate([a[:, :-x], a[:, -x:] * (1 - w) + b[:, :x] * w, b[:, x:]], 1)

    def ribbon(self, n: int) -> np.ndarray:
        """Real ink for a stroke ``n`` px long: a start, stretches of strokes, an end."""
        rng = self.rng
        start = self.starts[int(rng.integers(len(self.starts)))]
        end = self.ends[int(rng.integers(len(self.ends)))]
        if n <= start.shape[1] + end.shape[1] - 10:
            h = max(2, n // 2)
            return self._join(start[:, :h], end[:, -(n - h + min(10, h)):], min(10, h))[:, :n]
        out = start
        while out.shape[1] < n - end.shape[1] + 10:
            b = self.bodies[int(rng.integers(len(self.bodies)))]
            take = int(min(b.shape[1], rng.integers(60, 260)))
            s = int(rng.integers(0, b.shape[1] - take + 1))
            piece = b[:, s: s + take]
            if rng.random() < 0.5:
                piece = piece[:, ::-1]
            if rng.random() < 0.5:
                piece = piece[::-1, :]
            out = self._join(out, piece)
        out = out[:, : n - end.shape[1] + 10]
        return self._join(out, end)[:, :n]

    def draw(self, canvas: np.ndarray, path: np.ndarray, gain: float = 1.0, thin: float = 1.0) -> None:
        """One stroke along ``path`` ((n, 2) of x, y in px of the canvas)."""
        seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(s[-1])
        if length < 2.0:
            return
        keep = np.concatenate([[True], seg > 1e-6])
        s, path = s[keep], path[keep]
        t = np.arange(0.0, length, 0.5)
        x, y = np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])
        tx, ty = np.gradient(x), np.gradient(y)
        norm = np.maximum(np.hypot(tx, ty), 1e-9)
        nx, ny = -ty / norm, tx / norm
        rib = self.ribbon(int(np.ceil(length)) + 1)
        # slow change of the pressure along a stroke
        k = np.arange(rib.shape[1]) / C
        rib = rib * (1.0 + 0.05 * np.sin(2 * np.pi * k / self.rng.uniform(2.5, 6.0) + self.rng.uniform(0, 6.3)))[None, :]
        d = np.arange(-R, R + 0.25, 0.5)
        rows = np.broadcast_to(d[:, None] / thin + R, (len(d), len(t)))
        cols = np.broadcast_to(t[None, :], (len(d), len(t)))
        vals = map_coordinates(rib, [rows, cols], order=1, mode="constant")
        px = x[None, :] + d[:, None] * nx[None, :]
        py = y[None, :] + d[:, None] * ny[None, :]
        h, w = canvas.shape
        x0, y0 = int(np.floor(px.min())) - 1, int(np.floor(py.min())) - 1
        bw, bh = int(np.ceil(px.max())) + 2 - x0, int(np.ceil(py.max())) + 2 - y0
        acc = np.zeros(bw * bh)
        wsum = np.zeros(bw * bh)
        fx, fy = px - np.floor(px), py - np.floor(py)
        ix, iy = np.floor(px).astype(int) - x0, np.floor(py).astype(int) - y0
        for ddx, ddy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            idx = ((iy + ddy) * bw + (ix + ddx)).ravel()
            acc += np.bincount(idx, (vals * wt).ravel(), bw * bh)
            wsum += np.bincount(idx, wt.ravel(), bw * bh)
        layer = (acc / np.maximum(wsum, 1.0)).reshape(bh, bw).astype(np.float32) * gain
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + bw, w), min(y0 + bh, h)
        if cx1 > cx0 and cy1 > cy0:
            sub = layer[cy0 - y0: cy1 - y0, cx0 - x0: cx1 - x0]
            region_ = canvas[cy0:cy1, cx0:cx1]
            # where two strokes cross the ink adds up, but not without end
            np.minimum(region_ + sub, max(1.25 * self.peak, float(region_.max(initial=0.0))), out=region_)


class Drawer:
    """One drawing: the strokes on a raster, the labels beside them."""

    def __init__(self, hand: Hand, spec: GraphSpec, rng: np.random.Generator, pen: Pen):
        self.hand, self.g, self.rng, self.pen = hand, spec, rng, pen
        g = spec
        self.ux, self.uy = g.ux * C, g.uy * C
        pad = 2.6 * C  # room for the arrows and for what is written beside the axes
        self.left = (g.x0 - g.xr[0]) * self.ux + pad
        self.top = (g.yr[1] - g.y0) * self.uy + pad
        w = int((g.xr[1] - g.xr[0]) * self.ux + 2 * pad)
        h = int((g.yr[1] - g.yr[0]) * self.uy + 2 * pad)
        self.canvas = np.zeros((h, w), np.float32)
        self.taken = np.zeros((h, w), bool)  # where labels stand already
        self.labels: list[tuple[Box, float, float]] = []  # box, x and baseline y in canvas px

    # ---- where things are ----------------------------------------------------------------
    def px(self, x, y) -> np.ndarray:
        g = self.g
        return np.stack([self.left + (np.asarray(x, float) - g.x0) * self.ux,
                         self.top - (np.asarray(y, float) - g.y0) * self.uy], -1)

    # ---- the hand --------------------------------------------------------------------------
    def _wander(self, s: np.ndarray, amp: float) -> np.ndarray:
        """Sideways drift of a hand along a path (``s``: arc length in px), in px."""
        return hand_unrest(self.rng, s, amp)

    def by_hand(self, pts: np.ndarray, amp: float = 0.02, free_end: float = 0.0) -> np.ndarray:
        """A path as a hand follows it: resampled, with a slow drift to the side.  ``free_end``:
        how far (cells, about) the end may miss its place - a straight line drawn without a ruler."""
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 1e-6])
        s, pts = s[keep], pts[keep]
        if s[-1] < 3.0:
            return pts
        t = np.arange(0.0, s[-1] + 1.0, 2.0)
        x, y = np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])
        tx, ty = np.gradient(x), np.gradient(y)
        norm = np.maximum(np.hypot(tx, ty), 1e-9)
        w = self._wander(t, amp)
        w -= w[0]  # the pen is put down where it should be
        rel = t / t[-1]
        w += free_end * C * self.rng.normal() * rel + 0.5 * free_end * C * self.rng.normal() * 4 * rel * (1 - rel)
        return np.stack([x - ty / norm * w, y + tx / norm * w], 1)

    def stroke(self, pts: np.ndarray, amp: float = 0.02, free_end: float = 0.0, dashed: bool = False,
               gain: float = 1.0, thin: float = 1.0) -> None:
        path = self.by_hand(np.asarray(pts, float), amp, free_end)
        if not dashed:
            self.pen.draw(self.canvas, path, gain, thin)
            return
        seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        at = 0.0
        while at < s[-1] - 0.12 * C:
            dash = self.rng.uniform(0.34, 0.48) * C
            sel = (s >= at) & (s <= at + dash)
            if sel.sum() >= 2:
                self.pen.draw(self.canvas, path[sel], gain, thin)
            at += dash + self.rng.uniform(0.22, 0.34) * C

    def straight(self, a, b, **kw) -> None:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.hypot(*(b - a)) / 4))
        self.stroke(a + (b - a) * np.linspace(0, 1, n)[:, None], **kw)

    # ---- the parts of a drawing ------------------------------------------------------------
    def axes(self) -> None:
        g, rng = self.g, self.rng
        o = self.px(g.x0, g.y0)
        xa = self.px(g.xr[0], g.y0) - [rng.uniform(0.25, 0.5) * C, 0]
        xb = self.px(g.xr[1], g.y0) + [rng.uniform(0.7, 1.0) * C, 0]
        ya = self.px(g.x0, g.yr[0]) + [0, rng.uniform(0.25, 0.5) * C]
        yb = self.px(g.x0, g.yr[1]) - [0, rng.uniform(0.7, 1.0) * C]
        tilt = lambda: rng.normal(0, 0.035)
        xb = xb + [0, tilt() * C]
        yb = yb + [tilt() * C, 0]
        self.straight(xa, xb, amp=AMP_AXIS, free_end=0.0)
        self._arrow(xb, np.array([1.0, 0.0]))
        self.straight(ya, yb, amp=AMP_AXIS, free_end=0.0)
        self._arrow(yb, np.array([0.0, -1.0]))
        self.tips = (xb, yb)
        self.origin_px = o

    def _arrow(self, tip: np.ndarray, d: np.ndarray) -> None:
        rng = self.rng
        for sign in (1, -1):
            ang = np.radians(sign * rng.uniform(17, 27))
            c, s = np.cos(ang), np.sin(ang)
            back = -np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])
            end = tip + back * rng.uniform(0.42, 0.6) * C
            self.straight(end, tip + rng.normal(0, 1.2, 2), amp=0.006, thin=0.95)

    def marks(self) -> None:
        g, rng = self.g, self.rng
        for m in g.marks:
            half = rng.uniform(0.12, 0.17) * C
            if m.axis == "x":
                p = self.px(m.value, g.y0) + [rng.normal(0, 1.5), 0]
                if abs(m.value - g.x0) > 1e-9:
                    self.straight(p - [rng.normal(0, 1.5), half], p + [0, half], amp=0.004, thin=0.95)
                box = self.label_box(m.label)
                dy, side = 0.3 * C + box.h_ink / 2, box.w / 2 + 0.16 * C
                self.place(box, [p + [0, dy], p + [side, dy], p + [-side, dy], p + [0, -dy], p + [side, -dy],
                                 p + [-side, -dy]])
            else:
                p = self.px(g.x0, m.value) + [0, rng.normal(0, 1.5)]
                if abs(m.value - g.y0) > 1e-9:
                    self.straight(p - [half, rng.normal(0, 1.5)], p + [half, 0], amp=0.004, thin=0.95)
                box = self.label_box(m.label)
                dx, up = 0.3 * C + box.w / 2, box.h_ink / 2 + 0.14 * C
                self.place(box, [p + [-dx, 0], p + [-dx, -up], p + [-dx, up], p + [dx, -up], p + [dx, up], p + [dx, 0]])

    def curves(self) -> None:
        g = self.g
        self.curve_paths: list[tuple[object, list[np.ndarray]]] = []
        for c in g.curves:
            runs = [self.px(r[:, 0], r[:, 1]) for r in curve_runs(g, c)]
            for path in runs:
                ch, rel = path[-1] - path[0], path - path[0]
                straight = np.abs(ch[0] * rel[:, 1] - ch[1] * rel[:, 0]).max() / max(np.hypot(*ch), 1.0) < 0.5
                self.stroke(path, amp=AMP_LINE if straight else AMP_CURVE, dashed=c.dashed)
            self.curve_paths.append((c, runs))
        for sg in g.segments:
            self.straight(self.px(*sg.a) + self.rng.normal(0, 1.5, 2), self.px(*sg.b) + self.rng.normal(0, 2.5, 2),
                          amp=AMP_LINE, dashed=sg.dashed)

    def hatching(self) -> None:
        g, rng = self.g, self.rng
        for n, hh in enumerate(g.hatches):
            xs, ys, mask = region(g, hh.conds)
            # (numbers stand in the picture before a region is hatched, and nobody hatches over them)
            m = 2 * int(0.1 * C) + 1
            written = maximum_filter(self.taken.astype(np.uint8), size=m) > 0
            # in px of the canvas: column i of the mask is xs[i], row j is ys[j]
            cx, cy = self.px(xs, np.full_like(xs, g.y0))[:, 0], self.px(np.full_like(ys, g.x0), ys)[:, 1]
            sign = -1.0 if n % 2 == 0 else 1.0  # «/» first, «\» for a second region
            # ... but never along a straight line of the drawing: hatched «/», the line y = x - 1
            # could not be told from the strokes beside it
            for _, runs in getattr(self, "curve_paths", []):
                for path in runs:
                    d = path[-1] - path[0]
                    ch, rel = d, path - path[0]
                    if np.hypot(*d) > C and np.abs(ch[0] * rel[:, 1] - ch[1] * rel[:, 0]).max() / np.hypot(*d) < 0.5:
                        ang = np.degrees(np.arctan2(d[1], d[0])) % 180.0
                        if abs(ang - (135.0 if sign < 0 else 45.0)) < 14.0:
                            sign = -sign
            step = rng.uniform(0.36, 0.44) * C * np.sqrt(2.0)
            cs = [yy - sign * xx for yy in (cy.min(), cy.max()) for xx in (cx.min(), cx.max())]
            lo, hi = min(cs), max(cs)
            x = np.arange(cx.min(), cx.max(), 3.0)
            ii = np.clip(np.round((x - cx[0]) / (cx[-1] - cx[0]) * (len(xs) - 1)).astype(int), 0, len(xs) - 1)
            # Strokes made one after another by a hand, not a ruled pattern: the distance from one
            # to the next is a little different every time, the direction turns slowly as the
            # hand moves across the region and a little with every stroke, and no stroke is
            # straight.  (Evenly spaced, exactly parallel and straight they were "way too
            # perfect" - the user.)  The unrest stays small enough for two strokes never to cross.
            turn = 0.0  # degrees away from the diagonal: a slow walk ...
            c = lo + rng.uniform(0, step)
            offsets = []
            while c < hi:
                offsets.append(c)
                c += step * float(np.clip(rng.normal(1.0, 0.19), 0.62, 1.45))
            for c in offsets:
                turn = float(np.clip(0.8 * turn + rng.normal(0, 1.4), -5.0, 5.0))
                c = c + rng.normal(0, 0.04) * C
                y = sign * x + c
                jj = np.round((y - cy[0]) / (cy[-1] - cy[0]) * (len(ys) - 1)).astype(int)
                ok = (jj >= 0) & (jj < len(ys))
                ok[ok] = mask[jj[ok], ii[ok]]
                yi, xi = np.round(y).astype(int), np.round(x).astype(int)
                inside = (yi >= 0) & (yi < written.shape[0]) & (xi >= 0) & (xi < written.shape[1])
                ok &= inside
                ok[inside] &= ~written[yi[inside], xi[inside]]
                d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
                for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                    if (b - a) * 3.0 * np.sqrt(2.0) < 0.3 * C:
                        continue
                    # (a stroke begins and ends near the edge of the region, not on it: a little
                    # short of it or a little over)
                    pa = np.array([x[a], y[a]]) + rng.uniform(-0.05, 0.11) * C * np.array([1.0, sign])
                    pb = np.array([x[b - 1], y[b - 1]]) - rng.uniform(-0.05, 0.11) * C * np.array([1.0, sign])
                    if np.hypot(*(pb - pa)) < 0.22 * C:
                        continue
                    # ... and one more for this stroke alone; a long stroke turns less than a short one
                    length = float(np.hypot(*(pb - pa)))
                    ang = np.radians((turn + rng.normal(0, 2.0)) * min(1.0, 2.5 * C / length))
                    mid, half = 0.5 * (pa + pb), 0.5 * (pb - pa)
                    half = np.array([half[0] * np.cos(ang) - half[1] * np.sin(ang),
                                     half[0] * np.sin(ang) + half[1] * np.cos(ang)])
                    self.straight(mid + half, mid - half, amp=AMP_HATCH, free_end=0.055,
                                  gain=float(rng.uniform(0.82, 0.97)), thin=float(rng.uniform(0.86, 0.95)))

    def points(self) -> None:
        rng = self.rng
        for p in self.g.points:
            o = self.px(*p.xy)
            t = np.linspace(0, 4 * np.pi, 24)
            r = np.linspace(0.6, 2.6, 24)
            self.pen.draw(self.canvas, o + np.stack([r * np.cos(t), r * np.sin(t)], 1) + rng.normal(0, 0.3, 2), 1.0)

    # ---- labels ----------------------------------------------------------------------------
    def label_box(self, lab: Label) -> Box:
        box = shrink_box(row_box(self.hand, lab.tree.items, 0), LABEL_SIZE)
        tops = [k.y - k.g.asc * k.sy for k in box.inks] or [0.0]
        bots = [k.y + k.g.desc * k.sy for k in box.inks] or [0.0]
        box.asc_ink, box.desc_ink = -min(tops), max(bots)
        box.h_ink = box.asc_ink + box.desc_ink
        return box

    def place(self, box: Box, centres: list) -> None:
        """Write a label with the middle of its ink at the first of ``centres`` that is free (the
        one with the least ink under it otherwise)."""
        ink = self.canvas > 0.25
        h, w = self.canvas.shape
        best = None
        for n, c in enumerate(centres):
            x0 = int(c[0] - box.w / 2)
            y0 = int(c[1] - box.h_ink / 2)
            x1, y1 = x0 + int(box.w) + 1, y0 + int(box.h_ink) + 1
            if x0 < 2 or y0 < 2 or x1 > w - 2 or y1 > h - 2:
                continue
            m = int(0.09 * C)  # air between a label and the strokes
            under = int(ink[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m].sum()) \
                + 50 * int(self.taken[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m].sum())
            score = under + 6 * n
            if best is None or score < best[0]:
                best = (score, x0, y0, x1, y1)
            if under == 0 and n < 6:
                break
        if best is None:
            c = centres[0]
            x0 = int(np.clip(c[0] - box.w / 2, 2, w - box.w - 3))
            y0 = int(np.clip(c[1] - box.h_ink / 2, 2, h - box.h_ink - 3))
            best = (0, x0, y0, x0 + int(box.w) + 1, y0 + int(box.h_ink) + 1)
        _, x0, y0, x1, y1 = best
        self.taken[y0:y1, x0:x1] = True
        self.labels.append((box, float(x0), float(y0 + box.asc_ink)))

    def names(self) -> None:
        g = self.g
        xb, yb = self.tips
        math = lambda s: Label(s, mp.parse_math(s)[0], g.line)
        bx = self.label_box(g.xname or math("x"))
        self.place(bx, [xb + [-0.15 * C, 0.3 * C + bx.h_ink / 2], xb + [-0.15 * C, -0.3 * C - bx.h_ink / 2]])
        by = self.label_box(g.yname or math("y"))
        self.place(by, [yb + [-0.35 * C - by.w / 2, 0.25 * C], yb + [0.35 * C + by.w / 2, 0.25 * C]])
        origin = g.origin
        if origin is None and g.x0 == 0.0 and g.y0 == 0.0 and not any(m.value == 0 for m in g.marks):
            origin = math("0")
        if origin is not None and origin.tree is not None:
            bo = self.label_box(origin)
            o = self.origin_px
            dx, dy = 0.3 * C + bo.w / 2, 0.3 * C + bo.h_ink / 2
            self.place(bo, [o + [-dx, dy], o + [dx, dy], o + [-dx, -dy]])

    def captions(self) -> None:
        g = self.g
        for c, runs in self.curve_paths:
            if c.label is None or not runs:
                continue
            box = self.label_box(c.label)
            path = max(runs, key=len)
            cands = []
            # ... beside the curve, or past one of its ends (a curve that ends on the frame of a
            # figure is named outside the frame)
            ends = []
            for end, k0, k1 in ((path[-1], -1, max(-8, -len(path))), (path[0], 0, min(7, len(path) - 1))):
                t = path[k0] - path[k1]
                t = t / max(np.hypot(*t), 1e-9)
                reach = 0.25 * C + 0.5 * (abs(t[0]) * box.w + abs(t[1]) * box.h_ink)
                side = np.array([-t[1], t[0]]) * 0.5 * (abs(t[1]) * box.w + abs(t[0]) * box.h_ink)
                ends += [end + t * reach, end + t * reach + side, end + t * reach - side]
            for far in (1.0, 1.6, 2.4):
                for f in (0.85, 0.7, 0.55, 0.4, 0.25, 0.12, 0.95, 0.05):
                    k = int(np.clip(f * (len(path) - 1), 1, len(path) - 2))
                    t = path[k + 1] - path[k - 1]
                    t = t / max(np.hypot(*t), 1e-9)
                    nrm = np.array([-t[1], t[0]])
                    # (a label lies flat: how far its middle must be from the curve depends on
                    # which way the curve runs there)
                    off = (0.22 * C + 0.5 * (abs(nrm[0]) * box.w + abs(nrm[1]) * box.h_ink)) * far
                    cands += [path[k] + nrm * off, path[k] - nrm * off]
                if far == 1.0:
                    cands += ends
            self.place(box, cands)
        for p in g.points:
            if p.label is None:
                continue
            box = self.label_box(p.label)
            o = self.px(*p.xy)
            dx, dy = 0.2 * C + box.w / 2, 0.2 * C + box.h_ink / 2
            self.place(box, [o + [f * a, f * b] for f in (1.0, 1.7, 2.5)
                             for a, b in ((dx, -dy), (-dx, -dy), (dx, dy), (-dx, dy), (0, -1.3 * dy), (1.3 * dx, 0))])
        for nt in g.notes:
            box = self.label_box(nt.label)
            self.place(box, [self.px(*nt.xy)])

    # ---- the whole ---------------------------------------------------------------------------
    def box(self) -> tuple[Box, float]:
        """(the drawing, how far right of the box origin its axes cross - cells).  The origin of
        the box is on the x axis; both are meant to be put on printed lines."""
        self.axes()
        self.curves()
        self.marks()
        self.names()
        self.hatching()
        self.points()
        self.captions()
        ys, xs = np.where(self.canvas > 0.05)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        for b, lx, ly in self.labels:
            x0, x1 = min(x0, int(lx)), max(x1, int(lx + b.w) + 1)
            y0, y1 = min(y0, int(ly - b.asc_ink)), max(y1, int(ly + b.desc_ink) + 1)
        a = self.canvas[max(y0, 0): y1, max(x0, 0): x1]
        gx0, gy0 = max(x0, 0), max(y0, 0)
        base = int(round(self.top))
        glyph = Glyph(0, "graph", 0, "synth", "graph", 0, base - gy0, a.shape[1], base - gy0, a.shape[0] - (base - gy0),
                      1.0, a=np.ascontiguousarray(a), meta={"peak": self.pen.peak, "graph": True})
        out = Box(first=("graph", "ord"), last=("graph", "ord"))
        out.inks.append(Ink(glyph, float(gx0 - x0), 0.0, hard=True, fixed=True))
        for b, lx, ly in self.labels:
            out.add(b, lx - x0, ly - base)
        for k in out.inks:
            k.hard = True
        out.w = float(x1 - x0)
        out.asc, out.desc = float(base - y0), float(y1 - base)
        out.tall = True
        self.hand.note("synthesized", "drawing (axes, curves, hatching: drawn with strokes cut from your fraction bars)")
        return out, (self.left - x0) / C


_PENS: dict[int, Pen] = {}


def graph_box(hand: Hand, spec: GraphSpec, rng: np.random.Generator) -> tuple[Box, float]:
    pen = _PENS.get(id(hand.lib))
    if pen is None:
        pen = _PENS[id(hand.lib)] = Pen(hand.lib, rng)
    pen.rng = rng
    return Drawer(hand, spec, rng, pen).box()
