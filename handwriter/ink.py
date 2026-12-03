"""Ink as an absorber: from a photo to a clean map of how much ink lies on the paper.

Stages (all colour math in linear light):

1. ``paper_level``  — smooth estimate of the bare-paper brightness per channel (follows
   shadows and light falloff, ignores ink, sharpening halos and paper grain).
2. transmittance  T = photo / paper;  optical density  D = -log10(T).
3. ``rectify``      — T is resampled onto the flat page raster (``ppc`` pixels per cell)
   through the grid mapping, so printed lines lie exactly on integer cell coordinates.
4. ``grid_density`` — the printed grid is *modelled and subtracted*, not masked: for every
   printed line the density profile across the line is measured locally on its ink-free
   parts.  A stroke crossing a line therefore stays continuous.
5. ``ink_amount``   — one scalar per pixel (mean density of the red and green channels,
   where this blue-violet ink absorbs most) plus a matte of where ink is.

The scalar "amount" is what the glyph library stores; colour is a property of the photo
session and is described separately by ``InkColour`` (density of each channel as a
function of the amount).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .grid import Grid
from .imageio import srgb_to_linear

PPC = 128  # working resolution of the page raster: pixels per 5 mm cell
CORE = 0.45  # ink amount above which a pixel is certainly a pen stroke
WEAK = 0.13  # faint ink (stroke ends, edges) is accepted down to this level next to core ink


# --------------------------------------------------------------------------------------
# paper level
# --------------------------------------------------------------------------------------

def paper_level(lin: np.ndarray, sigma: float = 14.0) -> np.ndarray:
    """Bare-paper brightness per channel (HxWx3, linear light).

    Normalised convolution over pixels that look like paper.  Unlike a morphological
    closing this is not biased upwards by grain and by the bright halo the phone draws
    around dark strokes.
    """
    gray = lin.mean(-1)
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    closed = cv2.GaussianBlur(closed, (0, 0), 4)
    closed = cv2.resize(closed, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    paper = (gray > 0.80 * closed).astype(np.uint8)
    paper = cv2.erode(paper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    out = np.empty_like(lin)
    den1 = cv2.GaussianBlur(paper, (0, 0), sigma)
    den2 = cv2.GaussianBlur(paper, (0, 0), sigma * 4)
    for c in range(3):
        ch = lin[..., c]
        n1 = cv2.GaussianBlur(ch * paper, (0, 0), sigma)
        n2 = cv2.GaussianBlur(ch * paper, (0, 0), sigma * 4)
        fine = n1 / np.maximum(den1, 1e-6)
        coarse = np.where(den2 > 0.02, n2 / np.maximum(den2, 1e-6), closed * (ch.mean() / max(gray.mean(), 1e-6)))
        w = np.clip(den1 / 0.25, 0, 1)  # trust the fine estimate where enough paper is nearby
        out[..., c] = w * fine + (1 - w) * coarse
    return np.maximum(out, 1e-4)


def transmittance(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, paper): T = linear photo / paper level, clipped to a sane range."""
    lin = srgb_to_linear(rgb)
    paper = paper_level(lin)
    return np.clip(lin / paper, 0.004, 1.6).astype(np.float32), paper


# --------------------------------------------------------------------------------------
# page raster
# --------------------------------------------------------------------------------------

@dataclass
class PageRaster:
    """A quantity resampled onto the flat page: pixel (i, j) is the point
    u = u0 + (i + 0.5) / ppc,  v = v0 + (j + 0.5) / ppc  (cells)."""

    data: np.ndarray
    u0: float
    v0: float
    ppc: int = PPC

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[:2]

    def x_of_u(self, u):
        return (np.asarray(u, float) - self.u0) * self.ppc - 0.5

    def y_of_v(self, v):
        return (np.asarray(v, float) - self.v0) * self.ppc - 0.5

    def u_of_x(self, x):
        return self.u0 + (np.asarray(x, float) + 0.5) / self.ppc

    def v_of_y(self, y):
        return self.v0 + (np.asarray(y, float) + 0.5) / self.ppc


def rectify(image: np.ndarray, grid: Grid, bounds: tuple[float, float, float, float] | None = None,
            ppc: int = PPC, interp: int = cv2.INTER_CUBIC) -> PageRaster:
    """Resample ``image`` (photo pixel grid) onto the page raster."""
    if bounds is None:
        u0, v0, u1, v1 = grid.extent()
        bounds = (np.floor(u0), np.floor(v0), np.ceil(u1), np.ceil(v1))
    u0, v0, u1, v1 = bounds
    data = grid.rectify(image, u0, v0, u1, v1, ppc, interp)
    return PageRaster(data, float(u0), float(v0), ppc)


# --------------------------------------------------------------------------------------
# printed grid model
# --------------------------------------------------------------------------------------

def _line_family(dens: np.ndarray, ink: np.ndarray, first: float, ppc: int, half: int, block: int):
    """Density of the printed lines running along x (rows y = first + k*ppc).

    Returns an image of the same shape holding the modelled line density.
    """
    h, w = dens.shape
    out = np.zeros_like(dens)
    n_blocks = max(1, int(np.ceil(w / (block / 2))) - 1)
    centres = (np.arange(n_blocks) + 1) * block / 2
    y = first
    while y < h + half:
        yc = int(round(y))
        r0, r1 = yc - half, yc + half + 1
        if r1 <= 0 or r0 >= h:
            y += ppc
            continue
        rows = np.arange(max(r0, 0), min(r1, h))
        band = dens[rows]
        bad = ink[rows]
        prof = np.full((len(rows), n_blocks), np.nan, np.float32)
        for b, cx in enumerate(centres):
            c0, c1 = int(max(0, cx - block / 2)), int(min(w, cx + block / 2))
            seg = np.where(bad[:, c0:c1:2], np.nan, band[:, c0:c1:2])
            ok = np.isfinite(seg).sum(1)
            good_rows = ok >= 0.35 * seg.shape[1]
            if good_rows.sum() >= 0.8 * len(rows):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(seg, axis=1)
                # level of the paper next to the line: the lower quartile of the band profile
                edge = np.nanpercentile(med, 25)
                prof[:, b] = np.where(good_rows, med - edge, np.nan)
        # fill blocks where the line was hidden by ink from their neighbours, then smooth along the line
        for r in range(len(rows)):
            p = prof[r]
            ok = np.isfinite(p)
            if ok.sum() == 0:
                prof[r] = 0
            elif not ok.all():
                prof[r] = np.interp(np.arange(n_blocks), np.where(ok)[0], p[ok])
        if n_blocks >= 3:
            prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=1.0, sigmaY=1e-3, borderType=cv2.BORDER_REPLICATE)
        prof = np.clip(prof, 0, None)
        xs = np.arange(w)
        for i, r in enumerate(rows):
            out[r] = np.maximum(out[r], np.interp(xs, centres, prof[i]))
        y += ppc
    return out


def grid_density(dens: np.ndarray, raster: PageRaster, ink: np.ndarray) -> np.ndarray:
    """Modelled density of the printed grid on the page raster (same shape as ``dens``).

    The grid is printed in one layer, so where a horizontal and a vertical line cross the
    density is that of one line, not the sum: the model is the maximum of the two families.
    """
    ppc = raster.ppc
    half = int(round(0.19 * ppc))
    block = ppc
    first_y = float(raster.y_of_v(np.ceil(raster.v0)))
    gh = _line_family(dens, ink, first_y, ppc, half, block)
    first_x = float(raster.x_of_u(np.ceil(raster.u0)))
    gv = _line_family(np.ascontiguousarray(dens.T), np.ascontiguousarray(ink.T), first_x, ppc, half, block).T
    return np.maximum(gh, gv)


# --------------------------------------------------------------------------------------
# ink amount and matte
# --------------------------------------------------------------------------------------

@dataclass
class InkColour:
    """How this ink looks in one photo session: density of each channel as a function of
    the scalar ink amount (a lookup table over ``grid``)."""

    grid: np.ndarray  # amounts, ascending
    dens: np.ndarray  # (len(grid), 3) density of R, G, B

    def __call__(self, amount: np.ndarray) -> np.ndarray:
        a = np.clip(amount, self.grid[0], None)
        out = np.empty(amount.shape + (3,), np.float32)
        top = self.grid[-1]
        for c in range(3):
            base = np.interp(np.minimum(a, top), self.grid, self.dens[:, c])
            # beyond the measured range continue with the last slope
            slope = (self.dens[-1, c] - self.dens[-2, c]) / (self.grid[-1] - self.grid[-2])
            out[..., c] = base + np.maximum(a - top, 0) * slope
        return out

    def to_json(self) -> dict:
        return {"grid": self.grid.tolist(), "dens": self.dens.tolist()}

    @staticmethod
    def from_json(d: dict) -> "InkColour":
        return InkColour(np.asarray(d["grid"], np.float32), np.asarray(d["dens"], np.float32))


def fit_colour(dens3: np.ndarray, amount: np.ndarray, matte: np.ndarray) -> InkColour:
    """Median density of each channel as a function of the ink amount, from ink pixels."""
    edges = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.3], np.float32)
    sel = matte & (amount > edges[0])
    a = amount[sel]
    d = dens3[sel]
    grid, vals = [0.0], [[0.0, 0.0, 0.0]]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a >= lo) & (a < hi)
        if m.sum() < 200:
            continue
        grid.append(float(np.median(a[m])))
        vals.append([float(np.median(d[m, c])) for c in range(3)])
    if len(grid) < 3:
        grid, vals = [0.0, 1.0, 2.0], [[0, 0, 0], [1.03, 0.97, 0.6], [2.05, 1.95, 1.15]]
    return InkColour(np.asarray(grid, np.float32), np.asarray(vals, np.float32))


@dataclass
class InkLayer:
    amount: PageRaster  # float32, >= 0 inside the matte, 0 outside (halo: slightly negative allowed)
    matte: np.ndarray  # bool: pixels that belong to pen strokes (with a soft rim)
    core: np.ndarray  # bool: certain ink
    body: np.ndarray  # bool: strokes without the rim (core grown through faint ink)
    colour: InkColour
    light: np.ndarray  # float32, 1/8 scale: paper brightness relative to the well-lit part of the page
    strength: np.ndarray  # float32, 1/8 scale: local peak density of the printed lines
    grid_model: np.ndarray | None = None  # modelled printed-grid density (mean of R and G)
    paper_ok: np.ndarray | None = None  # bool: raster pixels that lie on photographed paper
    raw: np.ndarray | None = None  # the ink amount before the matte was applied (when asked for)


def _line_strength(model: np.ndarray, ppc: int) -> np.ndarray:
    """Local peak density of the printed lines at 1/8 scale (smooth)."""
    h, w = model.shape
    hh, ww = h // 8 * 8, w // 8 * 8
    pooled = model[:hh, :ww].reshape(hh // 8, 8, ww // 8, 8).max(axis=(1, 3))
    k = ppc // 8 + 1
    pooled = cv2.dilate(pooled, np.ones((k, k), np.uint8))
    return cv2.GaussianBlur(pooled, (0, 0), 1.5 * ppc / 8)


def _up(small: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def extract_ink(rgb: np.ndarray, grid: Grid, bounds: tuple[float, float, float, float] | None = None,
                ppc: int = PPC, keep_grid_model: bool = False, keep_raw: bool = False) -> InkLayer:
    """Photo -> clean ink layer on the page raster.

    Thresholds adapt to the photo: where the camera has pushed the contrast (deep shadow) the
    printed lines read several times darker than in the lit part, and so does the ink.
    """
    T, paper = transmittance(rgb)
    rast = rectify(T, grid, bounds, ppc)
    Tr = np.clip(rast.data, 0.004, 1.6)
    dens3 = -np.log10(Tr)
    h, w = rgb.shape[:2]
    mx, my = grid.rectify_maps(rast.u0, rast.v0, rast.u0 + Tr.shape[1] / ppc, rast.v0 + Tr.shape[0] / ppc, ppc)
    inside = (mx > 2) & (mx < w - 3) & (my > 2) & (my < h - 3)
    lum = cv2.remap(paper.mean(-1), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lit = float(np.percentile(lum[inside], 90))
    paper_ok = inside & (lum > 0.2 * lit)
    light = cv2.resize(lum / lit, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA).astype(np.float32)

    a_raw = 0.5 * (dens3[..., 0] + dens3[..., 1])
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    # pass 1: only what is certainly pen (the lines themselves reach 1.0 in deep shadow)
    sure = cv2.dilate((a_raw > 1.3).astype(np.uint8), ell) > 0
    model = grid_density(a_raw, rast, sure)
    strength = _line_strength(model, ppc)
    # pass 2: with the lines roughly gone, ink is whatever stands well above them
    s_full = _up(strength, a_raw.shape)
    rough_ink = cv2.dilate(((a_raw - model) > np.maximum(0.5, 1.2 * s_full)).astype(np.uint8), ell) > 0
    model = grid_density(a_raw, rast, rough_ink | sure)
    strength = _line_strength(model, ppc)
    s_full = _up(strength, a_raw.shape)
    amount = a_raw - model
    # the printed lines are tinted: each channel sees the same line pattern with its own strength
    on_line = (model > 0.04) & ~rough_ink & paper_ok
    clean3 = np.empty_like(dens3)
    for c in range(3):
        ratio = float(np.median(dens3[..., c][on_line] / model[on_line])) if on_line.sum() > 1000 else 1.0
        clean3[..., c] = dens3[..., c] - ratio * model
    # residual paper offset (grain mean, slow errors of the paper level): local mean of non-ink pixels
    small = cv2.resize(np.where(rough_ink, np.nan, amount).astype(np.float32), None, fx=1 / 8, fy=1 / 8,
                       interpolation=cv2.INTER_NEAREST)
    filled = np.where(np.isfinite(small), small, 0).astype(np.float32)
    wgt = np.isfinite(small).astype(np.float32)
    off = cv2.GaussianBlur(np.clip(filled, -0.1, 0.1) * wgt, (0, 0), 6) / np.maximum(cv2.GaussianBlur(wgt, (0, 0), 6), 1e-3)
    off = _up(off, amount.shape)
    amount = amount - off
    clean3 -= off[..., None]

    # the red margin line absorbs green but hardly any red: it is print, not pen
    not_pen = (clean3[..., 1] > 0.12) & (clean3[..., 0] < 0.5 * clean3[..., 1])
    not_pen = cv2.dilate(not_pen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    usable = paper_ok & ~not_pen
    core = (amount > np.maximum(CORE, 1.6 * s_full)) & usable
    weak = ((amount > np.maximum(WEAK, 0.45 * s_full)) & usable).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[core])] = True
    keep[0] = False
    body = keep[lab]
    rim = cv2.dilate(body.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    matte = rim & paper_ok
    well_lit = _up(light, amount.shape) > 0.6
    colour = fit_colour(clean3, amount, body & well_lit)
    raw = np.where(paper_ok, amount, 0).astype(np.float32) if keep_raw else None
    amount = np.where(matte, amount, 0).astype(np.float32)
    return InkLayer(PageRaster(amount, rast.u0, rast.v0, ppc), matte, core, body & paper_ok, colour, light,
                    strength.astype(np.float32), model if keep_grid_model else None, paper_ok, raw)
