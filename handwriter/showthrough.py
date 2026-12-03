"""Writing that shows through the paper from the other side of the leaf.

What it looks like was measured on his own photos (scratch ``q_through.py``, ``q_strip2.py``,
``q_profile.py``; pictures ``out/debug/st_s6_a.png``, ``through_sample-6_map.png``):

* homework page sample-6 - the back of that leaf is written and shows through all over the
  page: mirrored, a NEUTRAL grey (density R G B 0.100 0.095 0.086 in the cores of its stronger
  strokes, where the front ink of that page has 1.38 1.46 1.00), strokes hardly wider than on
  the front (7-9 px of the page raster at half height) but with a soft skirt, and patchy: a
  firm stroke shows, a light one in parts or not at all;
* the template notebook - the paper of the blank pages - with the blue pen: in the photo of
  page W3 the facing page is the back of the leaf of W2, and W2 shows through it at density
  0.064 0.065 0.060 - grey again, although the ink is blue (front 1.51 1.40 0.78).

So: a grey, about 4-7 % as dense as the ink, mirrored so that the margin lines of the two sides
lie on each other (``register``).

Which pages: a leaf has a right-hand page in front and a left-hand page behind it.  Of the page
photos given in order, a right-hand page that is directly followed by a left-hand page is taken
as the front and the back of one leaf, and each of the two shows the other.  Nothing else is
paired: a first left-hand page has a leaf behind it that is not among the photos, and two pages
of the same side cannot be the two sides of anything.

Off unless asked for (``pipeline.render(show_through=True)``).  The writing of a page itself is
not touched by it: the layer is laid under the ink, made with a generator of its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ink import PPC, PageRaster

# Density behind a broad area of firm ink.  A stroke is softened on its way through and comes out
# at 0.6-0.7 of this: 0.07-0.08 for a firm stroke, 0.05 for an ordinary one (measured: 0.064 on
# his paper under the blue pen, 0.086-0.10 on the homework page under a darker one).
STRENGTH = 0.12
TINT = np.array([1.0, 1.0, 0.93], np.float32)  # ... per channel: a grey, a little less in the blue
SOFT = 3.0  # px of the page raster: how much softer a stroke is through the paper ...
SKIRT = (10.0, 0.22)  # ... and the wide, weak part of it (px, share)


def side_of(fold: str) -> str:
    """"L" (left-hand page: the fold is on its right) or "R" (right-hand page; also where the
    fold could not be told, as the layout does)."""
    return "L" if fold == "right" else "R"


def leaves(folds: list[str]) -> dict[int, int]:
    """For the pages in order (``PageGeom.fold`` of each): page index -> index of the page on
    the other side of its leaf.  A right-hand page directly followed by a left-hand page."""
    sides = [side_of(f) for f in folds]
    out: dict[int, int] = {}
    i = 0
    while i + 1 < len(sides):
        if sides[i] == "R" and sides[i + 1] == "L":
            out[i], out[i + 1] = i + 1, i
            i += 2
        else:
            i += 1
    return out


def describe(folds: list[str]) -> list[str]:
    """What was done, for the report (pages counted from 1)."""
    pairs = leaves(folds)
    sides = [side_of(f) for f in folds]
    fronts = sorted(i for i, j in pairs.items() if i < j)
    out = []
    if fronts:
        out.append("writing shows through the paper on pages " + ", ".join(f"{i + 1} and {i + 2}" for i in fronts)
                   + " (the two sides of a leaf)")
    else:
        out.append("show-through: no right-hand page is directly followed by a left-hand page among the photos, "
                   "so no two of them are the two sides of a leaf - nothing was added")
    odd = [i for i in range(len(sides) - 1) if sides[i] == sides[i + 1]]
    if odd:
        names = {"L": "left-hand", "R": "right-hand"}
        out.append("show-through: " + "; ".join(f"pages {i + 1} and {i + 2} are both {names[sides[i]]} pages" for i in odd[:6])
                   + (" ..." if len(odd) > 6 else "") + " - such pages are not the two sides of one leaf, nothing shows "
                   "through between them (give the photos as left, right, left, right ...)")
    return out


@dataclass(frozen=True)
class Leaf:
    """What is the leaf's own and the same from both of its sides."""

    miss_u: float  # how far the squares printed on its two sides miss each other (cells)
    miss_v: float
    strength: float  # density of a firm stroke seen through this leaf

    @staticmethod
    def of(seed: int, first_page: int) -> "Leaf":
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x7EAF, int(first_page)])
        miss = np.clip(rng.normal(0.0, 0.06, 2), -0.15, 0.15)
        return Leaf(float(miss[0]), float(miss[1]), STRENGTH * float(np.exp(np.clip(rng.normal(0.0, 0.12), -0.25, 0.25))))


def register(front_geom, back_geom) -> tuple[int, int]:
    """How the two sides of a leaf lie on each other, in whole cells: (s, dv) with
    u_back = s - u_front and v_back = v_front + dv.

    Across: the red margin line is printed at the same place on both sides of a leaf, and both
    pages know where theirs is to a tenth of a cell - the line of this side lies on the line of
    the other.  (First the mirror was set at the FOLD.  Where a page turns into the gutter is
    known to a cell or two - the paper bends away there - and on 9 of the 14 leaves of the blank
    pages what showed through stood one or two cells off: text that begins a cell after the
    margin line of its page began on the margin line seen from the other side - the user.)
    Only a page without a margin line is still set by its fold.
    Down: the pages of a notebook are trimmed together, so both sides end at the same printed
    line; of the top and the bottom edge the one that says a whole number of cells more
    clearly is believed (the top edge is often found a part of a cell off)."""
    mf, mb = getattr(front_geom, "margin_u", None), getattr(back_geom, "margin_u", None)
    if mf is not None and mb is not None:
        s = round(float(mf) + float(mb))
    else:
        s = round(_fold_u(front_geom) + _fold_u(back_geom))
    cands = [float(back_geom.bottom) - float(front_geom.bottom), float(back_geom.top) - float(front_geom.top)]
    dv = round(min(cands, key=lambda d: abs(d - round(d))))
    return int(s), int(dv)


def _fold_u(geom) -> float:
    return float(geom.right if geom.fold == "right" else geom.left)


def _field(shape: tuple[int, int], rng: np.random.Generator, cell: float, sd: float) -> np.ndarray:
    """A smooth random factor around 1 (``cell``: px between independent values)."""
    h, w = shape
    n = rng.normal(0.0, 1.0, (int(h / cell) + 3, int(w / cell) + 3)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.8)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n /= max(float(n.std()), 1e-6)
    return np.exp(sd * n).astype(np.float32)


def through(front: PageRaster, front_geom, back: PageRaster, back_geom, leaf: Leaf, rng: np.random.Generator,
            first: bool = True) -> PageRaster:
    """What of the writing on the other side of a leaf is seen on this side: optical density (to
    be multiplied by ``TINT`` per channel) on the raster of this page.

    ``front`` / ``back``: the ink of this page and of the page behind it as drawn (amounts, each
    in the cells of its own page); ``*_geom``: where the paper and the fold of each page are
    (``page.PageGeom``); ``first``: this page is the first of the two in the order of the
    photos (the leaf's misregistration has the other sign seen from the other side)."""
    fh, fw = front.data.shape
    out = np.zeros((fh, fw), np.float32)
    # How much of a stroke comes through: a firm stroke nearly all there is, a light one a
    # sixth - on his page the downstrokes of the back are there and the hairlines between them
    # are not.  (With a third for a light stroke the first pages had every stroke of the back
    # evenly there, like a watermark.)
    a = np.maximum(back.data, 0.0)
    seen = 1.0 - np.exp(-np.power(a / 1.1, 2.2))
    if not (seen > 0.02).any():
        return PageRaster(out, front.u0, front.v0, front.ppc)
    wide, share = SKIRT
    seen = (1.0 - share) * cv2.GaussianBlur(seen, (0, 0), SOFT) + share * cv2.GaussianBlur(seen, (0, 0), wide)
    # The same sheet from the other side: mirrored, the same height.  The squares of the two
    # sides are printed in register, so a printed line lies on a printed line (``register``) -
    # but for how far the two printings miss each other on this leaf.
    s, dv = register(front_geom, back_geom)
    s = s + leaf.miss_u  # u_back = s - u_front
    dv = dv + (leaf.miss_v if first else -leaf.miss_v)  # v_back = v_front + dv
    cb = int(round((s - front.u0 - back.u0) * PPC)) - 1  # column of the back = cb - column of the front
    rb = int(round((dv + front.v0 - back.v0) * PPC))  # row of the back = row of the front + rb
    bh, bw = seen.shape
    i0, i1 = max(0, cb - (bw - 1)), min(fw, cb + 1)  # columns of the front that have a column of the back
    j0, j1 = max(0, -rb), min(fh, bh - rb)
    if i1 > i0 and j1 > j0:
        cols = cb - np.arange(i0, i1)
        out[j0:j1, i0:i1] = seen[j0 + rb:j1 + rb][:, cols]
    # only on the paper of this page (not on the desk, not on the page beyond the fold)
    u = front.u0 + (np.arange(fw) + 0.5) / PPC
    v = front.v0 + (np.arange(fh) + 0.5) / PPC
    edge = 0.12
    mu = np.clip((u - front_geom.left - 0.05) / edge, 0, 1) * np.clip((front_geom.right - 0.05 - u) / edge, 0, 1)
    mv = np.clip((v - front_geom.top - 0.05) / edge, 0, 1) * np.clip((front_geom.bottom - 0.05 - v) / edge, 0, 1)
    out *= (mv[:, None] * mu[None, :]).astype(np.float32)
    # Paper is not equally dense everywhere - held against the light it is clouds of a
    # millimetre or two and a grain of fibres - so what is behind it comes through in patches.
    out *= _field((fh, fw), rng, 0.35 * PPC, 0.30)
    out *= _field((fh, fw), rng, 5.0, 0.22)
    out *= leaf.strength
    return PageRaster(out, front.u0, front.v0, front.ppc)
