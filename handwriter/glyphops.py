"""Operations on glyph rasters that respect pen physics.

A pen has one width.  So a glyph is never simply enlarged or shrunk by a large factor;
instead a stroke is lengthened *along itself*: a fraction bar is stretched along its
length, a bracket is de-slanted, stretched in its straight middle part and slanted
again.  Small uniform scale changes (a few percent) are allowed and are part of natural
variation.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .ink import PPC
from .library import Glyph

INK = 0.25  # amount above which a pixel counts as ink when measuring a glyph
X_HEIGHT = 0.62  # cells: height of the writer's small letters (the same number as wordcut.XH / PPC)


def ink_box(a: np.ndarray, thr: float = INK) -> tuple[int, int, int, int]:
    ys, xs = np.where(a > thr)
    if len(xs) == 0:
        return 0, 0, a.shape[1], a.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bracket_bulge(a: np.ndarray, opening: bool) -> float:
    """How round a bracket is: how far the middle of its stroke stands out from the straight line
    through its two ends, as a share of its height (0 = a straight stroke, which between words
    reads as a slash or a bar; the writer's brackets in running text have 0.05-0.11)."""
    ink = a > 0.3
    rows = np.where(ink.any(1))[0]
    if len(rows) < 12:
        return 0.0
    xs = np.arange(ink.shape[1])
    cx = np.array([(xs * ink[r]).sum() / ink[r].sum() for r in rows], float)
    n = max(2, len(rows) // 10)
    y0, x0, y1, x1 = rows[:n].mean(), cx[:n].mean(), rows[-n:].mean(), cx[-n:].mean()
    d = cx - (x0 + (rows - y0) * (x1 - x0) / max(y1 - y0, 1e-6))
    mid = d[len(rows) // 5: len(rows) - len(rows) // 5]
    out = -np.percentile(mid, 10) if opening else np.percentile(mid, 90)
    return float(out) / float(rows[-1] - rows[0] + 1)


FEET_DROP = 6.0  # px: the feet of the letters reach this far below the line a word is said to stand on (median over
# his written words of: the level of the feet minus the row where most columns end).  Keeps the level
# of words where every measurement of rows against printed lines was made.


def feet_row(ink: np.ndarray) -> float | None:
    """The row on which a joined word stands: the row where many columns of its ink end AND on
    which the band of the small letters stands.  ``ink``: boolean raster.  None if there is too
    little ink to say.  This is THE definition of a word's baseline: rows of real writing are
    fitted through it, written words carry it, assembled words are set on it.

    Counting column ends alone is not enough.  Columns of descenders are a minority and end
    lower, but a long flat stroke ends many columns on one row as well: the flag of a «б» («щоб»
    was set on its flag and written hanging under the line), the dots of «її», the hyphen of
    «по-друге», a joining stroke that runs flat a little above the feet.  None of them carries
    the letters: what counts is how much ink lies within one height of the small letters above
    the row."""
    cols = ink.any(0)
    if cols.sum() < 4:
        return None
    h = ink.shape[0]
    bottoms = h - 1 - np.argmax(ink[::-1], axis=0)[cols]
    # feet do not end on one raster row (round bottoms, a word that climbs): count over a few rows
    near = np.convolve(np.bincount(bottoms, minlength=h).astype(float), np.ones(9), mode="same")
    band = int(round(X_HEIGHT * PPC))
    total = np.concatenate([[0.0], np.cumsum(ink.sum(1).astype(float))])
    rows = np.arange(h)
    above = total[rows + 1] - total[np.maximum(rows + 1 - band, 0)]
    score = near * above
    if float(score.max()) <= 0.0:
        return None
    r = int(np.argmax(score))
    # That row says which ink is the feet; where the feet themselves are is read off the columns
    # that end near it: the level a fifth of them reach below.  (The row where MOST columns end
    # lies up to 0.15 cell above the feet of a word with long flat joining strokes - «Лапласа»,
    # «виявляться» - and hardly above them in a word of stems; pieces of two such words stood
    # at two heights in one assembled word.  On the real rows of the template pages words
    # scatter around their row's line by 0.0167 cell with this statistic, by 0.0203 with the
    # other one, and the far ones - 1 in 20 - by 0.069 instead of 0.083.)
    ends = bottoms.astype(float) + 1.0
    feet = ends[(ends >= r + 1.0 - 0.35 * band) & (ends <= r + 1.0 + 0.30 * band)]
    if len(feet) < 6:
        return float(np.median(bottoms[np.abs(bottoms - r) <= 6])) + 1.0
    return float(np.percentile(feet, 80)) - FEET_DROP


def remeasure(g: Glyph, a: np.ndarray, ox: float, oy: float, note: str = "") -> Glyph:
    """New glyph from a transformed raster; (ox, oy) is where the old reference point went.

    The reference x is re-anchored to the left edge of the ink, the baseline stays."""
    x0, y0, x1, y1 = ink_box(a)
    meta = dict(g.meta)
    if note:
        meta["ops"] = (meta.get("ops", "") + " " + note).strip()
    return replace(g, a=a.astype(np.float32), ox=int(x0), oy=int(round(oy)), w=int(x1 - x0),
                   asc=int(round(oy - y0)), desc=int(round(y1 - oy)), meta=meta)


def slant_of(g: Glyph) -> float:
    """tan of the lean of the glyph's main stroke (positive = top leans right); 0 if unclear."""
    ys, xs = np.where(g.a > INK)
    if len(xs) < 30:
        return 0.0
    w = g.a[ys, xs]
    mx, my = np.average(xs, weights=w), np.average(ys, weights=w)
    cxx = np.average((xs - mx) ** 2, weights=w)
    cyy = np.average((ys - my) ** 2, weights=w)
    cxy = np.average((xs - mx) * (ys - my), weights=w)
    if cyy < 2.5 * cxx:  # not an upright stroke
        return 0.0
    return float(np.clip(-cxy / cyy, -0.9, 0.9))


def _shear(a: np.ndarray, k: float, y_ref: float) -> tuple[np.ndarray, float]:
    """x' = x + k * (y_ref - y): leans the top to the right for k > 0. Returns (image, x shift)."""
    h, w = a.shape
    pad = int(np.ceil(abs(k) * h)) + 2
    M = np.float32([[1, -k, k * y_ref + pad], [0, 1, 0]])
    out = cv2.warpAffine(a, M, (w + 2 * pad, h), flags=cv2.INTER_CUBIC, borderValue=0)
    return out, float(pad)


def scale(g: Glyph, s: float, sy: float | None = None) -> Glyph:
    """Uniform (or slightly anisotropic) resize; keep |s - 1| small."""
    sy = s if sy is None else sy
    h, w = g.a.shape
    nw, nh = max(2, int(round(w * s))), max(2, int(round(h * sy)))
    interp = cv2.INTER_AREA if (s < 1 and sy < 1) else cv2.INTER_CUBIC
    a = cv2.resize(g.a, (nw, nh), interpolation=interp)
    return remeasure(g, a, g.ox * nw / w, g.oy * nh / h)


def stretch_along_x(g: Glyph, new_w: float, keep_left: float = 0.0, keep_right: float = 0.0) -> Glyph:
    """Lengthen a (roughly horizontal) stroke to an ink width of ``new_w`` pixels.

    ``keep_left`` / ``keep_right`` are fractions of the ink width that are not stretched
    (the hook of a root sign, the ends of a bar)."""
    x0, _, x1, _ = ink_box(g.a)
    w = x1 - x0
    if w < 4 or abs(new_w - w) < 1:
        return g
    a = g.a
    left = x0 + int(round(keep_left * w))
    right = x1 - int(round(keep_right * w))
    mid_w = right - left
    target = max(2, int(round(new_w - (w - mid_w))))
    if mid_w < 3:
        return g
    mid = cv2.resize(a[:, left:right], (target, a.shape[0]),
                     interpolation=cv2.INTER_AREA if target < mid_w else cv2.INTER_CUBIC)
    out = np.concatenate([a[:, :left], mid, a[:, right:]], axis=1)
    return remeasure(g, out, g.ox, g.oy, "stretched")


def stretch_along_y(g: Glyph, new_h: float, keep: float = 0.22) -> Glyph:
    """Make an upright, slanted stroke (bracket, bar, integral) ``new_h`` pixels tall.

    The stroke is de-slanted, its middle part is stretched, and it is slanted again, so the
    lean and the stroke width stay what they were."""
    x0, y0, x1, y1 = ink_box(g.a)
    h = y1 - y0
    if h < 6 or abs(new_h - h) < 1.5:
        return g
    k = slant_of(g)
    a, pad = _shear(g.a, -k, g.oy) if abs(k) > 0.03 else (g.a, 0.0)
    top = y0 + int(round(keep * h))
    bottom = y1 - int(round(keep * h))
    mid_h = bottom - top
    target = max(2, int(round(new_h - (h - mid_h))))
    mid = cv2.resize(a[top:bottom], (a.shape[1], target),
                     interpolation=cv2.INTER_AREA if target < mid_h else cv2.INTER_CUBIC)
    out = np.concatenate([a[:top], mid, a[bottom:]], axis=0)
    # the baseline moves with the rows above it
    if g.oy <= top:
        oy = float(g.oy)
    elif g.oy >= bottom:
        oy = g.oy + (target - mid_h)
    else:
        oy = top + (g.oy - top) * target / mid_h
    ox = g.ox + pad
    if abs(k) > 0.03:
        out, pad2 = _shear(out, k, oy)
        ox += pad2
    return remeasure(g, out, ox, oy, "stretched")


def rotate(g: Glyph, degrees: float) -> Glyph:
    """Rotate about the reference point (used for tilting bars and for recipes)."""
    h, w = g.a.shape
    pad = int(np.ceil(np.hypot(h, w))) + 2  # the pivot may be at an end of the stroke
    big = cv2.copyMakeBorder(g.a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    M = cv2.getRotationMatrix2D((g.ox + pad, g.oy + pad), degrees, 1.0)
    out = cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_CUBIC, borderValue=0)
    return remeasure(g, out, g.ox + pad, g.oy + pad)


def trim(g: Glyph, pad: int = 5) -> Glyph:
    """Crop the raster to its ink plus a small rim."""
    x0, y0, x1, y1 = ink_box(g.a, 0.05)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(g.a.shape[1], x1 + pad), min(g.a.shape[0], y1 + pad)
    return remeasure(g, g.a[y0:y1, x0:x1], g.ox - x0, g.oy - y0)


def scale_keep_pen(g: Glyph, s: float, stroke_px: float = 9.0) -> Glyph:
    """Resize a glyph while keeping the pen: after enlarging, strokes are thinned back to their
    original width (and thickened after shrinking), so the result looks written larger or
    smaller with the same pen rather than photographed closer."""
    if abs(s - 1.0) < 0.02:
        return g
    h, w = g.a.shape
    nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
    a = cv2.resize(g.a, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    r = abs(s - 1.0) * stroke_px / 2.0  # how much each stroke edge has to move back
    if r > 0.3:
        k = int(np.floor(r))
        frac = r - k
        op = cv2.erode if s > 1 else cv2.dilate
        base = a
        if k >= 1:
            base = op(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        nxt = op(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 3, 2 * k + 3)))
        a = (1 - frac) * base + frac * nxt
        a = cv2.GaussianBlur(a, (0, 0), 0.6)
    out = remeasure(g, a.astype(np.float32), g.ox * nw / w, g.oy * nh / h, f"resized x{s:.2f}")
    return out
