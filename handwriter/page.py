"""What the renderer needs to know about a target photo: where the page is, where its
margin line and fold are, where writing may go, and what is already written.

All coordinates are page cells of the detected grid (``u`` right, ``v`` down).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .grid import Grid, detect_grid, straighten
from .imageio import srgb_to_linear
from .ink import extract_ink, paper_level, rectify

LOW = 24  # px per cell of the analysis raster


@dataclass
class PageGeom:
    grid: Grid
    left: float  # paper edges of this page (cells)
    right: float
    top: float
    bottom: float
    margin_u: float | None  # the printed red margin line, if any
    fold: str  # which side the spine is on: "left" | "right" | "unknown"
    text_left: float  # where writing starts / may run to
    text_right: float
    first_base: int  # printed line of the first / last usable baseline
    last_base: int
    start_base: int  # first baseline free of existing writing
    ink_rows: list[tuple[float, float]] = field(default_factory=list)  # v ranges of existing writing
    notes: list[str] = field(default_factory=list)
    ink_colour: dict | None = None  # colour of the writing already on the page (InkColour.to_json)
    ink_level: float | None = None  # ... and how dark its stroke cores are


def _lock_map(dens: np.ndarray, ok: np.ndarray, u0: float, v0: float) -> np.ndarray:
    """Per pixel (smoothed over 3 cells): how much darker the expected positions of printed
    lines are than the cell interiors, in both directions.  Positive on the page whose grid was
    fitted, about zero on the desk and on a facing page whose lines do not line up.
    ``ok`` marks pixels that may be used (inside the photo, not ink)."""
    h, w = dens.shape
    fx = (np.ceil(u0) - u0) * LOW
    fy = (np.ceil(v0) - v0) * LOW
    xs = np.arange(w) + 0.5
    ys = np.arange(h) + 0.5
    dx = np.abs(((xs - fx) + LOW / 2) % LOW - LOW / 2)  # distance to the nearest vertical line
    dy = np.abs(((ys - fy) + LOW / 2) % LOW - LOW / 2)
    on_v, off_v = dx < 1.6, dx > 5
    on_h, off_h = dy < 1.6, dy > 5
    blur = 3 * LOW
    okf = ok.astype(np.float32)

    def mean_where(mask_cols, mask_rows):
        m = (mask_rows[:, None] & mask_cols[None, :]).astype(np.float32) * okf
        return cv2.blur(dens * m, (blur, blur)) / np.maximum(cv2.blur(m, (blur, blur)), 1e-4)
    interior = mean_where(off_v, off_h)
    lock_h = mean_where(off_v, on_h) - interior
    lock_v = mean_where(on_v, off_h) - interior
    return np.minimum(lock_h, lock_v)


def _edge(profile: np.ndarray, inside_from: int, direction: int, plateau: float) -> float:
    """Walk outwards from ``inside_from`` until the profile falls below half the plateau."""
    i = inside_from
    n = len(profile)
    half = 0.5 * plateau
    while 0 < i < n - 1 and profile[i] > half:
        i += direction
    j = i - direction  # last index above half
    a, b = profile[j], profile[i]
    frac = (a - half) / (a - b) if a != b else 0.0
    return j + direction * float(np.clip(frac, 0, 1)) + 0.5


def analyze_page(rgb: np.ndarray, grid: Grid | None = None, with_ink: bool = True, _straight: bool = False,
                 sheet: bool = False) -> PageGeom:
    """Where the page lies in the photo and where it may be written on.

    ``sheet``: the photo of a WRITTEN page of the template (``harvest._extract``): its top and
    bottom are looked for further out than the printed lines show clearly (``further``).
    Nothing else differs, and for a page to write on nothing at all."""
    grid = grid or detect_grid(rgb)
    lin = srgb_to_linear(rgb)
    paper = paper_level(lin)
    T = np.clip(lin / paper, 0.004, 1.6).astype(np.float32)
    e = grid.extent()
    bounds = (np.floor(e[0]) - 2, np.floor(e[1]) - 2, np.ceil(e[2]) + 2, np.ceil(e[3]) + 2)
    rT = rectify(T, grid, bounds, ppc=LOW, interp=cv2.INTER_AREA)
    rL = rectify(lin, grid, bounds, ppc=LOW, interp=cv2.INTER_AREA).data
    u0, v0 = rT.u0, rT.v0
    dens = -np.log10(np.clip(rT.data[..., :2].mean(-1), 0.01, 2.0))
    lum = rL.mean(-1)
    h, w = dens.shape
    mx, my = grid.rectify_maps(u0, v0, u0 + w / LOW, v0 + h / LOW, LOW)
    inside = (mx > 1) & (mx < rgb.shape[1] - 2) & (my > 1) & (my < rgb.shape[0] - 2)
    notes: list[str] = []
    ok = (inside & (dens < 0.35)).astype(np.float32)
    d = np.clip(dens, 0, 0.35) * ok
    fx = (np.ceil(u0) - u0) * LOW
    fy = (np.ceil(v0) - v0) * LOW
    dxl = np.abs(((np.arange(w) + 0.5 - fx) + LOW / 2) % LOW - LOW / 2)  # distance to a vertical line
    dyl = np.abs(((np.arange(h) + 0.5 - fy) + LOW / 2) % LOW - LOW / 2)
    on_v, off_v, on_h, off_h = dxl < 1.6, dxl > 5, dyl < 1.6, dyl > 5

    def presence(rows: slice, cols: slice) -> tuple[np.ndarray, np.ndarray]:
        """How strongly horizontal lines show in every pixel column, vertical lines in every row."""
        sub, subok = d[rows, cols], ok[rows, cols]
        oh, fh = on_h[rows], off_h[rows]
        ov, fv = on_v[cols], off_v[cols]
        hu = (sub[oh].sum(0) / np.maximum(subok[oh].sum(0), 1)) - (sub[fh].sum(0) / np.maximum(subok[fh].sum(0), 1))
        vv = (sub[:, ov].sum(1) / np.maximum(subok[:, ov].sum(1), 1)) - (sub[:, fv].sum(1) / np.maximum(subok[:, fv].sum(1), 1))
        g = lambda x: cv2.GaussianBlur(x.reshape(1, -1).astype(np.float32), (0, 0), 0.3 * LOW).ravel()
        return g(hu), g(vv)

    def span(profile: np.ndarray) -> tuple[int, int]:
        n = len(profile)
        plateau = float(np.median(profile[n // 3: 2 * n // 3]))
        if plateau <= 0.004:
            raise RuntimeError("no squared page found in the photo")
        good = profile > 0.4 * plateau
        i = j = n // 2
        miss = 0
        while i > 0 and miss < 0.5 * LOW:  # tolerate short dips (dense writing, a crease)
            i -= 1
            miss = 0 if good[i] else miss + 1
        i += miss
        miss = 0
        while j < n - 1 and miss < 0.5 * LOW:
            j += 1
            miss = 0 if good[j] else miss + 1
        j -= miss
        return i, j + 1

    rows, cols = slice(0, h), slice(0, w)
    for _ in range(3):
        hu, vv = presence(rows, cols)
        ca, cb = span(hu)
        ra, rb = span(vv)
        ca, cb = ca + cols.start, cb + cols.start
        ra, rb = ra + rows.start, rb + rows.start
        # measure each direction only inside the other one's current extent (minus a safety rim)
        rows = slice(ra + (rb - ra) // 8, rb - (rb - ra) // 8)
        cols = slice(ca + (cb - ca) // 8, cb - (cb - ca) // 8)
        hu_full, _ = presence(rows, slice(0, w))
        _, vv_full = presence(slice(0, h), cols)
        ca, cb = span(hu_full)
        ra, rb = span(vv_full)
    band_v, band_u = rows, cols
    lum_u = cv2.GaussianBlur(np.median(lum[band_v], axis=0).reshape(1, -1).astype(np.float32), (0, 0), 1.0).ravel()
    lum_v = cv2.GaussianBlur(np.median(lum[:, band_u], axis=1).reshape(1, -1).astype(np.float32), (0, 0), 1.0).ravel()
    paper_lum = float(np.median(lum[band_v, band_u]))

    def snap(x: float, lumprof: np.ndarray, direction: int) -> float:
        """A clear brightness step (paper against desk) nearby is more exact than the lines' end."""
        lo, hi = int(max(1, x - 1.0 * LOW)), int(min(len(lumprof) - 1, x + 1.2 * LOW))
        dd = np.diff(lumprof)[lo:hi] * (-direction)
        if len(dd) and dd.max() > 0.06 * paper_lum:
            return lo + int(np.argmax(dd)) + 1.0
        return float(x)

    xl, xr = snap(ca, lum_u, -1), snap(cb, lum_u, +1)

    def crease(x: float, direction: int) -> float:
        """A page photographed with its neighbour: the squares run on past the fold, and the
        edge found above is the edge of the photo or of the NEXT page (1.4 cells past the fold
        on four of the blank pages - lines were written into the gutter).  The fold itself is a
        narrow dark crease a little inside: the page ends there."""
        # (looked for up to 2.8 cells inside: the red margin line, which is as dark in this
        # profile, stands 3.8 cells and more from the outer edge of a page)
        a, b = sorted((int(x - direction * 2.8 * LOW), int(x - direction * 0.3 * LOW)))
        a, b = max(a, LOW), min(b, len(lum_u) - LOW)
        if b - a < LOW:
            return x
        c = a + int(np.argmin(lum_u[a:b]))
        sides = [lum_u[max(0, c - 2 * LOW): c - LOW // 3], lum_u[c + LOW // 3: c + 2 * LOW]]
        if min(len(v) for v in sides) < LOW // 2:
            return x
        # (the darker side counts: the page falls into shadow towards the fold, the strip of the
        # next page beyond it is bright.  A printed line of the squares is 0.09 darker than the
        # paper around it, the crease 0.3 and more.)
        around = min(float(np.median(v)) for v in sides)
        depth = around - float(lum_u[c])
        if depth < 0.2 * paper_lum:
            return x
        half = float(lum_u[c]) + 0.5 * depth
        i = j = c
        while i > c - LOW and lum_u[i] < half:
            i -= 1
        while j < c + LOW and lum_u[j] < half:
            j += 1
        return float(c) + 0.5 if j - i < 0.7 * LOW else x

    def beyond(x: float, direction: int) -> float:
        """The squares end before the paper does.  Towards the back of a notebook a right-hand
        page rises into the fold: the last cell and a half of it catch the light and their
        printed lines fade, so the end of the lines - the edge found above - lies INSIDE the
        paper (1.4 to 1.8 cells on five of the blank pages: writing began three cells from the
        fold).  Where bare paper goes on for more than half a cell and then ends in a clear
        drop of brightness - the crease, or the desk - the page ends there.  (Paper that goes
        on and on is the facing page: no edge to be found that way.)"""
        i = int(round(x))
        k = 0
        while 0 < i + direction * k < len(lum_u) - 1 and k < 3 * LOW and lum_u[i + direction * k] >= 0.8 * paper_lum:
            k += 1
        j = i + direction * k
        if k <= 0.5 * LOW or k >= 3 * LOW or not 0 < j < len(lum_u) - 1:
            return x
        lo, hi = max(1, j - LOW // 3), min(len(lum_u) - 1, j + LOW // 3)
        dd = np.diff(lum_u)[lo:hi] * (-direction)  # (the step itself, as in ``snap``)
        return lo + int(np.argmax(dd)) + 1.0 if len(dd) else x

    def further(i: int, direction: int) -> int:
        """A written page of the template: the page goes on as far as its printed lines show at
        all.  The top and the bottom are where the vertical lines stop showing - less than 40 %
        of what they show in the middle of the page, for half a cell (``span``).  Under uneven
        light they show less towards one end: on a stranger's photo, brighter at the top, 30 to
        48 % for the five cells under the top edge, and for one whole cell less than 40 - the
        page "began" under its code and under the first row of writing, which were not on the
        prepared page at all.  Here the page goes on while the lines show a fifth of that and
        the paper is as bright as paper; where it ends, ``snap`` finds the edge of the sheet.
        (Beside the page - the desk, a keyboard - the lines show nothing, or less than nothing.)"""
        plateau = float(np.median(vv_full[h // 3: 2 * h // 3]))
        j, miss = int(i), 0
        while 0 < j < h - 1 and miss < 0.5 * LOW:
            j += direction
            seen = vv_full[j] > 0.2 * plateau and lum_v[j] > 0.7 * paper_lum
            miss = 0 if seen else miss + 1
        return j - direction * miss

    xl, xr = crease(xl, -1), crease(xr, +1)
    xl_seen, xr_seen = xl, xr  # (where the squares of the page end)
    xl, xr = beyond(xl, -1), beyond(xr, +1)
    if sheet:
        ra, rb = further(ra, -1), further(rb - 1, +1) + 1
    yt, yb = snap(ra, lum_v, -1), snap(rb, lum_v, +1)
    left, right = u0 + xl / LOW, u0 + xr / LOW
    top, bottom = v0 + yt / LOW, v0 + yb / LOW
    band_v = slice(int(yt) + 2 * LOW, int(yb) - 2 * LOW)
    band_u = slice(int(xl) + 2 * LOW, int(xr) - 2 * LOW)

    # red margin line: redness of the photo along u inside the page
    lab_img = cv2.cvtColor(np.clip(rL, 0, 1).astype(np.float32) ** (1 / 2.2), cv2.COLOR_RGB2Lab)
    red = np.median(lab_img[band_v, :, 1], axis=0)
    red = red - cv2.GaussianBlur(red.reshape(1, -1).astype(np.float32), (0, 0), 2.0 * LOW).ravel()
    red[: int(xl) + 4] = 0
    red[int(xr) - 4:] = 0
    k = int(np.argmax(red))
    margin_u = None
    # ... a strong line, or a pale one (some notebooks print it faintly: redness 0.5 where others
    # have 1.5) that is still the one narrow peak of the page, near one of its edges
    away = np.ones(len(red), bool)
    away[max(0, k - LOW): k + LOW + 1] = False
    away[: int(xl) + 4] = False
    away[int(xr) - 4:] = False
    rest = red[away] if away.any() else np.zeros(1, np.float32)
    noise = 1.4826 * float(np.median(np.abs(rest - np.median(rest)))) + 0.02
    pale = (red[k] > 0.3 and red[k] > 4.5 * noise and red[k] > 2.2 * max(float(rest.max()), 0.0)
            and min(k - xl, xr - k) < 7 * LOW)
    if (red[k] > 1.2 and red[k] > 6 * (np.median(np.abs(red)) + 0.05)) or pale:
        a, b, c = red[k - 1], red[k], red[k + 1]
        off = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-9 else 0.0
        margin_u = u0 + (k + 0.5 + float(np.clip(off, -0.5, 0.5))) / LOW
    else:
        notes.append(f"no margin line found (redness {red[k]:.2f} at u = {u0 + k / LOW:.1f}; elsewhere up to "
                     f"{float(rest.max()):.2f} at u = {u0 + float(np.flatnonzero(away)[int(np.argmax(rest))]) / LOW:.1f}, "
                     f"noise {noise:.2f})")
    # fold: the side where paper continues beyond the edge (the facing page), or the side away from the margin
    def outside_brightness(x: float, direction: int) -> float:
        a = int(np.clip(x + direction * 2.5 * LOW, 0, w - 1))
        b = int(np.clip(x + direction * 0.8 * LOW, 0, w - 1))
        seg = lum[band_v, min(a, b): max(a, b) + 1]
        return float(np.median(seg)) if seg.size else 0.0
    paper_lum = float(np.median(lum[band_v, band_u]))
    bl, br = outside_brightness(xl, -1) / paper_lum, outside_brightness(xr, +1) / paper_lum
    if margin_u is not None:
        fold = "right" if (margin_u - left) < (right - margin_u) else "left"
    elif max(bl, br) > 0.6 and abs(bl - br) > 0.15:
        fold = "left" if bl > br else "right"
    else:
        fold = "unknown"
        notes.append("could not tell which side the fold is on; treating the page as a right-hand page")

    # The squares fade before the fold (``beyond``): beside the fold the grid rests on nothing -
    # cells a third too wide, on one page slipped by a printed line - and what is written there
    # is drawn out and bent with it.  It is continued straight from where the squares are seen,
    # and the page is read once more with that grid.
    faded = (fold == "left" and xl < xl_seen) or (fold == "right" and xr > xr_seen)
    if faded and not _straight:
        if fold == "left":
            mended = straighten(grid, "left", left, u0 + xl_seen / LOW, top, bottom)
        else:
            mended = straighten(grid, "right", right, u0 + xr_seen / LOW, top, bottom)
        if mended:
            return analyze_page(rgb, grid, with_ink, _straight=True, sheet=sheet)

    # Where the writer starts and stops, measured on his pages (13 pages, two notebooks):
    # on left-hand pages his lines start 1.1-1.3 cells after the margin line and the longest end
    # 1.0-2.7 cells before the fold; on right-hand pages they start 1.1-2.1 cells from the fold and
    # the longest end at the margin line (0.0-0.7 before it; once he crossed it).
    if fold == "right":  # left-hand page: margin line on the left, writing runs towards the fold
        text_left = (margin_u + 1.15) if margin_u is not None else left + 1.5
        text_right = right - 1.0
    else:  # right-hand page (or unknown): writing starts next to the fold, ends at the margin line
        text_left = left + 1.3
        text_right = (margin_u - 0.15) if margin_u is not None else right - 1.5
    first_base = int(np.ceil(top + 2.0))
    last_base = int(np.floor(bottom - 1.3))

    ink_rows: list[tuple[float, float]] = []
    start_base = first_base
    if with_ink:
        # only what lies inside the writing area counts: page borders and the fold are not writing
        box = (text_left - 0.8, float(first_base) - 2.0, text_right + 0.3, float(last_base) + 1.0)
        layer = extract_ink(rgb, grid, box)
        r = layer.amount
        n, lab, stats, _ = cv2.connectedComponentsWithStats(layer.body.astype(np.uint8), connectivity=8)
        peak = np.zeros(n, np.float32)
        np.maximum.at(peak, lab.ravel(), r.data.ravel())
        # pen strokes are both sizeable and dark; leftovers of printed lines are neither
        strokes = (stats[:, cv2.CC_STAT_AREA] >= 150) & (peak >= 1.0)
        # what touches the border of the examined area is the page edge or the fold, not writing
        hh, ww = lab.shape
        x0s, y0s = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
        x1s, y1s = x0s + stats[:, cv2.CC_STAT_WIDTH], y0s + stats[:, cv2.CC_STAT_HEIGHT]
        strokes &= (x0s > 2) & (y0s > 2) & (x1s < ww - 2) & (y1s < hh - 2)
        strokes[0] = False
        body = strokes[lab]
        prof = body.sum(1).astype(np.float32)
        on = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.08 * r.ppc).ravel() > 8
        ys2 = np.where(on)[0]
        if len(ys2):
            breaks = np.where(np.diff(ys2) > 0.6 * r.ppc)[0]
            starts = np.r_[ys2[0], ys2[breaks + 1]]
            ends = np.r_[ys2[breaks], ys2[-1]]
            # a row of writing has real substance; a stray mark or a speck does not count
            ink_rows = [(float(r.v_of_y(a)), float(r.v_of_y(b))) for a, b in zip(starts, ends)
                        if (b - a) > 0.3 * r.ppc and prof[a:b + 1].sum() > 2500]
        ink_colour = ink_level = None
        if ink_rows:
            lowest = max(b for _, b in ink_rows)
            start_base = max(first_base, int(np.ceil(lowest + 1.7)))
            notes.append(f"existing writing down to v={lowest:.1f}; new writing starts on line {start_base}")
            # the writing already there is the best reference for how new ink must look in this photo
            lit = cv2.resize(layer.light, (body.shape[1], body.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.7
            core = body & lit & (r.data > 0.45)
            if core.sum() > 4000:
                ink_colour = layer.colour.to_json()
                ink_level = float(np.percentile(r.data[core], 80))
                notes.append("new ink is matched to the colour and darkness of the writing on the page")
    geom = PageGeom(grid, left, right, top, bottom, margin_u, fold, text_left, text_right, first_base,
                    last_base, start_base, ink_rows, notes)
    if with_ink:
        geom.ink_colour, geom.ink_level = ink_colour, ink_level
    return geom
