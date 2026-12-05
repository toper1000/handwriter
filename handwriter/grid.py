"""Find the printed 5 mm grid of a notebook page and turn it into a coordinate system.

The grid is the only thing on the page whose true geometry is known, so it is used as
the page's own ruler.  Page coordinates are measured in cells: ``u`` grows to the right,
``v`` grows downwards, integer values lie on printed lines.  A single homography does not
fit a notebook page (curl near the spine, lens distortion), so the two coordinate
functions u(x, y) and v(x, y) are estimated densely.

Method: fringe analysis.  In a "darkness" image (optical density of the red channel
relative to the local paper level) the printed lines of one direction form a fringe
pattern  D ~ cos(2*pi*v(x, y)).  Multiplying by a carrier exp(-2*pi*i*y/p0) and low-pass
filtering leaves exp(2*pi*i*(v - y/p0)), whose phase is the wanted coordinate up to an
integer.  Ink is excluded through a weight mask (normalised convolution), the phase is
unwrapped by quality-guided flood fill, and a smooth surface (Chebyshev polynomial plus a
smoothed residual field) is fitted.  Further passes demodulate with the fitted surface as
carrier, which removes the bias caused by local pitch/orientation changes.

No peak picking and no line indexing are involved, which makes the detector insensitive
to handwriting crossing the lines, to show-through and to shadows.

Only the fundamental frequency of the fringes is used, so the analysis runs on a 4x
reduced image; the result is stored on a lattice with one node per 8 source pixels.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.signal import find_peaks

from .imageio import srgb_to_linear

CELL_MM = 5.0
_RED = 4  # reduction factor of the analysis image
_STEP = 8  # lattice step in source pixels (must be a multiple of _RED)
_SUB = _STEP // _RED

INK_DENSITY = 0.75  # red-channel density above which a pixel is certainly ink, not grid
#                     (printed lines reach ~0.2 where the photo is soft and ~0.5 where it is sharp;
#                      the core of a pen stroke is 1.0-2.0)
LINE_CLIP = 0.50    # densities are clipped here before fringe analysis


# --------------------------------------------------------------------------------------
# darkness image
# --------------------------------------------------------------------------------------

def paper_background(channel: np.ndarray, ksize: int = 41) -> np.ndarray:
    """Local paper brightness: everything thinner than ``ksize`` (ink, grid) is closed away."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)
    return cv2.GaussianBlur(closed, (0, 0), ksize / 3)


def density(channel_linear: np.ndarray, ksize: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """Optical density of one linear-light channel relative to the local paper level."""
    bg = paper_background(channel_linear, ksize)
    ratio = np.clip(channel_linear / np.maximum(bg, 1e-4), 1e-4, 1.5)
    return (-np.log10(ratio)).astype(np.float32), bg


# --------------------------------------------------------------------------------------
# pitch
# --------------------------------------------------------------------------------------

def _estimate_pitch(dark: np.ndarray, weight: np.ndarray, axis: int, lo: int, hi: int) -> float:
    """Dominant line spacing along ``axis`` (0: spacing of horizontal lines), in pixels of
    the array given."""
    a = dark * weight
    wgt = weight
    if axis == 1:
        a, wgt = a.T, wgt.T
    h, w = a.shape
    acc = np.zeros(hi + 2)
    half = max(4, w // 60)
    for x in np.linspace(0.12 * w, 0.88 * w, 32).astype(int):
        sl = slice(max(0, x - half), min(w, x + half))
        num = a[:, sl].sum(1)
        den = wgt[:, sl].sum(1)
        ok = den > 0.3 * (sl.stop - sl.start)
        if ok.sum() < 5 * hi:
            continue
        p = np.where(ok, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        p = p - cv2.blur(p.reshape(-1, 1), (1, 2 * hi // 3 * 2 + 1)).ravel()
        p[~ok] = 0
        f = np.fft.rfft(p, n=2 * len(p))
        ac = np.fft.irfft(f * np.conj(f))[: hi + 2]
        if ac[0] > 0:
            acc += ac / ac[0]
    seg = acc[lo: hi + 1]
    peaks, _ = find_peaks(seg)
    if len(peaks) == 0:
        raise RuntimeError("grid not found: no periodic structure")
    top = seg[peaks].max()
    # smallest lag whose peak is comparable to the highest one (the others are multiples)
    first = next(p for p in peaks if seg[p] >= 0.6 * top)
    i = lo + int(first)
    a0, b0, c0 = acc[i - 1], acc[i], acc[i + 1]
    d = a0 - 2 * b0 + c0
    off = 0.5 * (a0 - c0) / d if abs(d) > 1e-12 else 0.0
    return float(i + np.clip(off, -0.5, 0.5))


# --------------------------------------------------------------------------------------
# demodulation and unwrapping
# --------------------------------------------------------------------------------------

def _demodulate(dark: np.ndarray, weight: np.ndarray, carrier_phase: np.ndarray, sigma: float):
    """Low-passed  weight*dark*exp(-i*carrier_phase), normalised by the low-passed weight.

    Input arrays live on the reduced image; the result is sampled on the lattice.
    """
    wd = dark * weight
    re = cv2.GaussianBlur(wd * np.cos(carrier_phase), (0, 0), sigma)[::_SUB, ::_SUB]
    im = cv2.GaussianBlur(-wd * np.sin(carrier_phase), (0, 0), sigma)[::_SUB, ::_SUB]
    wn = cv2.GaussianBlur(weight, (0, 0), sigma)[::_SUB, ::_SUB]
    z = (re + 1j * im) / np.maximum(wn, 0.05)
    return z, wn


def _unwrap(psi: np.ndarray, quality: np.ndarray, qmin: float) -> np.ndarray:
    """Quality-guided 2-D phase unwrapping (best pixels first). NaN where never reached."""
    h, w = psi.shape
    out = np.full((h, w), np.nan)
    cy0, cy1, cx0, cx1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
    sub = quality[cy0:cy1, cx0:cx1]
    sy, sx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    sy += cy0
    sx += cx0
    out[sy, sx] = psi[sy, sx]
    heap = [(-float(quality[sy, sx]), sy, sx)]
    two_pi = 2 * np.pi
    psi_l = psi.tolist()
    q_l = quality.tolist()
    seen = np.zeros((h, w), bool)
    seen[sy, sx] = True
    while heap:
        _, y, x = heapq.heappop(heap)
        base = out[y, x]
        p0 = psi_l[y][x]
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx]:
                q = q_l[ny][nx]
                if q < qmin:
                    continue
                d = psi_l[ny][nx] - p0
                d -= two_pi * round(d / two_pi)
                out[ny, nx] = base + d
                seen[ny, nx] = True
                heapq.heappush(heap, (-q, ny, nx))
    return out


# --------------------------------------------------------------------------------------
# smooth surface = polynomial + smoothed residual
# --------------------------------------------------------------------------------------

@dataclass
class Surface:
    """Scalar field over the image: Chebyshev polynomial plus a residual lattice."""

    coef: np.ndarray  # (deg+1, deg+1): coef[i, j] multiplies T_i(xn) T_j(yn)
    shape: tuple[int, int]  # source image (h, w)
    lat_shape: tuple[int, int]  # lattice (rows, cols); node i <-> source pixel i*_STEP
    resid: np.ndarray | None = None  # residual on the lattice

    def _n(self, x, y):
        h, w = self.shape
        return 2.0 * np.asarray(x, float) / (w - 1) - 1.0, 2.0 * np.asarray(y, float) / (h - 1) - 1.0

    def poly(self, x, y):
        xn, yn = self._n(x, y)
        xn, yn = np.broadcast_arrays(xn, yn)
        return C.chebval2d(xn, yn, self.coef)

    def __call__(self, x, y):
        val = self.poly(x, y)
        if self.resid is not None:
            x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
            shp = x.shape
            mx = np.ascontiguousarray(x.reshape(-1, 1) / _STEP, dtype=np.float32)
            my = np.ascontiguousarray(y.reshape(-1, 1) / _STEP, dtype=np.float32)
            out = np.empty(mx.shape, np.float32)
            # cv2.remap is limited to 32767 rows per call
            for s in range(0, mx.shape[0], 30000):
                out[s:s + 30000] = cv2.remap(self.resid, mx[s:s + 30000], my[s:s + 30000],
                                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            val = val + out.reshape(shp)
        return val

    def lattice_xy(self):
        ny, nx = self.lat_shape
        return np.arange(nx) * _STEP, np.arange(ny) * _STEP

    def coarse(self) -> np.ndarray:
        """Field sampled on the lattice."""
        xs, ys = self.lattice_xy()
        xn, yn = self._n(xs, ys)
        val = C.chebgrid2d(xn, yn, self.coef).T  # chebgrid2d -> [ix, iy]
        if self.resid is not None:
            val = val + self.resid
        return val


def _fit_surface(values: np.ndarray, weights: np.ndarray, shape: tuple[int, int], deg: int,
                 clip: float) -> tuple[Surface, np.ndarray]:
    """Robust weighted polynomial fit to a lattice field (NaN = no data).

    ``clip`` is the residual (in field units) beyond which data are distrusted.
    """
    h, w = shape
    ys = np.arange(values.shape[0]) * _STEP
    xs = np.arange(values.shape[1]) * _STEP
    X, Y = np.meshgrid(xs, ys)
    ok = np.isfinite(values) & (weights > 0)
    xn = 2.0 * X[ok] / (w - 1) - 1.0
    yn = 2.0 * Y[ok] / (h - 1) - 1.0
    t = values[ok]
    wt = weights[ok].astype(np.float64)
    n = len(t)
    sel = np.arange(n)
    if n > 40000:
        sel = np.random.default_rng(0).choice(n, 40000, replace=False)
    A = C.chebvander2d(xn[sel], yn[sel], [deg, deg])
    ts, ws = t[sel], wt[sel]
    rw = np.ones(len(sel))
    coef = None
    for it in range(12):
        sw = np.sqrt(ws * rw)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], ts * sw, rcond=None)
        r = A @ coef - ts
        s = max(1.4826 * np.median(np.abs(r)), clip / 8)
        rw = 1.0 / (1.0 + (r / (2.5 * s)) ** 2)
        # early iterations must tolerate a bad start; tighten gradually
        lim = clip * max(1.0, 4.0 - it)
        rw[np.abs(r) > lim] = 0.0
    surf = Surface(coef.reshape(deg + 1, deg + 1), shape, values.shape)
    full = np.full(values.shape, np.nan)
    full[ok] = C.chebval2d(xn, yn, surf.coef) - t
    inl = ok & (np.abs(full) <= clip)
    return surf, inl


def _smooth_residual(resid: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised-convolution smoothing of a residual field; fades to zero far from data."""
    good = np.isfinite(resid)
    r = np.where(good, resid, 0.0).astype(np.float32)
    w = np.where(good, weight, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(r * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    out = num / np.maximum(den, 1e-6)
    conf = np.clip(den / 0.12, 0, 1)
    return (out * conf).astype(np.float32)


_LEGACY_MAPS = False


class legacy_maps:
    """Context in which ``Grid.rectify_maps`` behaves as it did before 2026-11-26 (wobbling maps).
    Only for reproducing the blob numbering of pages that were aligned on such rasters."""

    def __enter__(self):
        global _LEGACY_MAPS
        self._old, _LEGACY_MAPS = _LEGACY_MAPS, True
        return self

    def __exit__(self, *exc):
        global _LEGACY_MAPS
        _LEGACY_MAPS = self._old
        return False


def upsample_field(field: np.ndarray, xs: np.ndarray, ys: np.ndarray, xs_new: np.ndarray,
                   ys_new: np.ndarray) -> np.ndarray:
    """A smooth field given on a regular mesh (``field[j, i]`` at ``(xs[i], ys[j])``), evaluated on
    another regular mesh, as float32.

    This must be a real interpolating spline.  ``cv2.remap(..., INTER_CUBIC)`` is *not* usable for
    coordinate fields: its kernel (a = -0.75) does not reproduce a linear ramp, so between two
    nodes the interpolated coordinate runs in an S-curve.  A map upsampled that way stretches and
    squeezes the image by a third, once per node spacing — wobbling outlines and beads of ink in
    every stroke.  (That was done here until 2026-11-26.)"""
    from scipy.interpolate import RectBivariateSpline
    kx, ky = min(3, len(xs) - 1), min(3, len(ys) - 1)
    spline = RectBivariateSpline(np.asarray(ys, float), np.asarray(xs, float), np.asarray(field, float), kx=kx, ky=ky, s=0)
    return spline(np.asarray(ys_new, float), np.asarray(xs_new, float)).astype(np.float32)


# --------------------------------------------------------------------------------------
# the page grid
# --------------------------------------------------------------------------------------

@dataclass
class Grid:
    """Printed grid of one photo: two coordinate fields over the image."""

    U: Surface  # u(x, y) in cells
    V: Surface  # v(x, y) in cells
    shape: tuple[int, int]
    pitch_px: tuple[float, float]  # typical cell size in source pixels (x, y)
    support: np.ndarray  # lattice bool mask: where the grid was actually seen
    quality: np.ndarray  # lattice fringe amplitude (min of both directions), ~1 = typical
    rms_px: tuple[float, float] = (0.0, 0.0)  # last-pass residual of u and v in pixels

    # ---- pixel -> page -------------------------------------------------------------
    def to_page(self, x, y):
        return self.U(x, y), self.V(x, y)

    # ---- page -> pixel -------------------------------------------------------------
    def to_px(self, u, v, iters: int = 12):
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        u, v = np.broadcast_arrays(u, v)
        h, w = self.shape
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        u_c, v_c = float(self.U(cx, cy)), float(self.V(cx, cy))
        x = cx + (u - u_c) * self.pitch_px[0]
        y = cy + (v - v_c) * self.pitch_px[1]
        e = 3.0
        lim = 3.0 * max(self.pitch_px)
        for _ in range(iters):
            fu = self.U(x, y) - u
            fv = self.V(x, y) - v
            ux = (self.U(x + e, y) - self.U(x - e, y)) / (2 * e)
            uy = (self.U(x, y + e) - self.U(x, y - e)) / (2 * e)
            vx = (self.V(x + e, y) - self.V(x - e, y)) / (2 * e)
            vy = (self.V(x, y + e) - self.V(x, y - e)) / (2 * e)
            det = ux * vy - uy * vx
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            dx = np.clip((fu * vy - fv * uy) / det, -lim, lim)
            dy = np.clip((fv * ux - fu * vx) / det, -lim, lim)
            x = x - dx
            y = y - dy
        return x, y

    def extent(self) -> tuple[float, float, float, float]:
        """(u_min, v_min, u_max, v_max) of the region where the grid was seen."""
        Uc, Vc = self.U.coarse(), self.V.coarse()
        s = self.support
        return float(Uc[s].min()), float(Vc[s].min()), float(Uc[s].max()), float(Vc[s].max())

    def cell_px(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Local size of a cell in pixels (along u, along v) at pixel (x, y)."""
        e = 4.0
        ux = (self.U(x + e, y) - self.U(x - e, y)) / (2 * e)
        uy = (self.U(x, y + e) - self.U(x, y - e)) / (2 * e)
        vx = (self.V(x + e, y) - self.V(x - e, y)) / (2 * e)
        vy = (self.V(x, y + e) - self.V(x, y - e)) / (2 * e)
        det = ux * vy - uy * vx
        # columns of the inverse Jacobian are d(x,y)/du and d(x,y)/dv
        du = np.hypot(vy / det, -vx / det)
        dv = np.hypot(-uy / det, ux / det)
        return du, dv

    def rectify_maps(self, u0: float, v0: float, u1: float, v1: float, px_per_cell: float):
        """cv2.remap maps that resample the photo onto a regular page-space raster."""
        nu = int(round((u1 - u0) * px_per_cell))
        nv = int(round((v1 - v0) * px_per_cell))
        # mapping evaluated at page-raster pixel centres on a coarse mesh, then upsampled
        n_cu = max(2, int((u1 - u0) * 4) + 1)
        n_cv = max(2, int((v1 - v0) * 4) + 1)
        cu = np.linspace(u0, u1, n_cu)
        cv_ = np.linspace(v0, v1, n_cv)
        Um, Vm = np.meshgrid(cu, cv_)
        X, Y = self.to_px(Um, Vm)
        if _LEGACY_MAPS:
            # the upsampling used until 2026-11-26 (see upsample_field): wrong, kept only so that the
            # blobs of pages aligned before that date can be reproduced exactly (harvest.prepare)
            ru = (np.arange(nu) + 0.5) / px_per_cell
            rv = (np.arange(nv) + 0.5) / px_per_cell
            fx = (ru / (u1 - u0) * (n_cu - 1)).astype(np.float32)
            fy = (rv / (v1 - v0) * (n_cv - 1)).astype(np.float32)
            gx, gy = np.meshgrid(fx, fy)
            mx = cv2.remap(X.astype(np.float32), gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            my = cv2.remap(Y.astype(np.float32), gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return mx, my
        ru = u0 + (np.arange(nu) + 0.5) / px_per_cell  # page coordinates of the raster pixel centres
        rv = v0 + (np.arange(nv) + 0.5) / px_per_cell
        return upsample_field(X, cu, cv_, ru, rv), upsample_field(Y, cu, cv_, ru, rv)

    def rectify(self, image: np.ndarray, u0: float, v0: float, u1: float, v1: float,
                px_per_cell: float, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
        """Resample ``image`` onto a regular page-space raster (1 cell -> px_per_cell px).

        Raster pixel (i, j) covers page coordinates u0 + (i + 0.5)/px_per_cell, etc.
        """
        mx, my = self.rectify_maps(u0, v0, u1, v1, px_per_cell)
        return cv2.remap(image, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def _lattice_to_reduced(field: np.ndarray, shape_r: tuple[int, int]) -> np.ndarray:
    """Bilinear upsampling of a lattice field to the reduced image (node i <-> pixel i*_SUB)."""
    hr, wr = shape_r
    gx, gy = np.meshgrid(np.arange(wr, dtype=np.float32) / _SUB, np.arange(hr, dtype=np.float32) / _SUB)
    return cv2.remap(field.astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _coordinate_field(dark: np.ndarray, weight: np.ndarray, axis: int, pitch_r: float,
                      shape_src: tuple[int, int], deg: int, debug: dict | None, tag: str):
    """Estimate one coordinate field (axis 0 -> v from horizontal lines, 1 -> u).

    ``dark``/``weight`` are on the reduced image, ``pitch_r`` is in reduced pixels.
    """
    hr, wr = dark.shape
    coord = (np.arange(hr, dtype=np.float32)[:, None] if axis == 0
             else np.arange(wr, dtype=np.float32)[None, :])
    carrier = np.ascontiguousarray(np.broadcast_to(2 * np.pi * coord / pitch_r, (hr, wr)), dtype=np.float32)

    # pass 1: fixed carrier, wide-band filter, explicit unwrapping
    z, wn = _demodulate(dark, weight, carrier, sigma=0.9 * pitch_r)
    amp = np.abs(z)
    sel = wn > 0.5
    ref = np.percentile(amp[sel], 75) if np.any(sel) else float(amp.max())
    quality = (amp / max(ref, 1e-9)) * np.clip(wn / 0.5, 0, 1)
    psi = _unwrap(np.angle(z), quality, qmin=0.3)
    lat_coord = coord[::_SUB, :] if axis == 0 else coord[:, ::_SUB]
    field = np.broadcast_to(lat_coord / pitch_r, psi.shape) + psi / (2 * np.pi)
    surf, inl = _fit_surface(field, quality, shape_src, deg, clip=0.30)
    resid = np.where(inl, field - surf.coarse(), np.nan)
    if debug is not None:
        debug[f"{tag}_psi0"] = psi
        debug[f"{tag}_inl0"] = inl
        debug[f"{tag}_field_resid0"] = field - surf.coarse()
        debug[f"{tag}_q0"] = quality
    surf.resid = _smooth_residual(resid, quality, sigma=1.0 * pitch_r / _SUB)

    # passes 2..: demodulate with the fitted surface as carrier (narrow-band, no unwrapping)
    good = inl
    delta = resid
    for _ in range(3):
        model_r = _lattice_to_reduced(surf.coarse(), (hr, wr))
        z2, wn2 = _demodulate(dark, weight, (2 * np.pi * model_r).astype(np.float32), sigma=1.3 * pitch_r)
        amp2 = np.abs(z2)
        sel = wn2 > 0.5
        ref2 = np.percentile(amp2[sel], 75) if np.any(sel) else float(amp2.max())
        quality = (amp2 / max(ref2, 1e-9)) * np.clip(wn2 / 0.5, 0, 1)
        d = np.angle(z2) / (2 * np.pi)
        good = (quality > 0.35) & (np.abs(d) < 0.2)
        delta = np.where(good, d, np.nan)
        surf.resid = (surf.resid + _smooth_residual(delta, quality, sigma=0.7 * pitch_r / _SUB)).astype(np.float32)

    rms_cells = float(np.sqrt(np.nanmean(delta[good] ** 2))) if np.any(good) else float("nan")
    if debug is not None:
        debug[f"{tag}_quality"] = quality
        debug[f"{tag}_delta"] = delta
    return surf, quality, good, rms_cells


def line_darkness(rgb: np.ndarray):
    """Density image used for grid work: (density of red channel, paper level, ink mask)."""
    lin = srgb_to_linear(rgb)
    red = np.ascontiguousarray(lin[..., 0])
    dens, bg = density(red, 41)
    ink = dens > INK_DENSITY
    ink = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    return dens, bg, ink


def detect_grid(rgb: np.ndarray, debug: dict | None = None, deg: int = 7) -> Grid:
    """Detect the printed grid in an sRGB float image (HxWx3, values 0..1)."""
    h, w = rgb.shape[:2]
    dens, bg, ink = line_darkness(rgb)
    paper = bg > 0.35 * np.percentile(bg, 95)
    weight = (paper & ~ink).astype(np.float32)
    dark = np.clip(dens, 0, LINE_CLIP)

    # reduce 4x (weighted area average)
    hr, wr = h // _RED, w // _RED
    size = (wr, hr)
    w_r = cv2.resize(weight[: hr * _RED, : wr * _RED], size, interpolation=cv2.INTER_AREA)
    d_r = cv2.resize((dark * weight)[: hr * _RED, : wr * _RED], size, interpolation=cv2.INTER_AREA)
    d_r = d_r / np.maximum(w_r, 1e-3)
    # zero-mean fringes: subtract the local mean density
    s = 8.0
    mean = cv2.GaussianBlur(d_r * w_r, (0, 0), s) / np.maximum(cv2.GaussianBlur(w_r, (0, 0), s), 1e-3)
    d_r = ((d_r - mean) * (w_r > 0.2)).astype(np.float32)
    w_r = np.where(w_r > 0.2, w_r, 0).astype(np.float32)

    lo, hi = 8, 70  # admissible pitch in reduced pixels (32..280 source pixels per cell)
    pitch_y = _estimate_pitch(d_r, w_r, 0, lo, hi)
    pitch_x = _estimate_pitch(d_r, w_r, 1, lo, hi)

    V, qv, okv, rms_v = _coordinate_field(d_r, w_r, 0, pitch_y, (h, w), deg, debug, "v")
    U, qu, oku, rms_u = _coordinate_field(d_r, w_r, 1, pitch_x, (h, w), deg, debug, "u")
    support = okv & oku
    grid = Grid(U=U, V=V, shape=(h, w), pitch_px=(pitch_x * _RED, pitch_y * _RED), support=support,
                quality=np.minimum(qu, qv),
                rms_px=(rms_u * pitch_x * _RED, rms_v * pitch_y * _RED))
    if debug is not None:
        debug.update(dens=dens, bg=bg, ink=ink)
    return grid


def draw_grid(rgb: np.ndarray, grid: Grid) -> np.ndarray:
    """Overlay the lines u = integer, v = integer on the photo (debug)."""
    out = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).copy()
    h, w = grid.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) / _STEP, np.arange(h, dtype=np.float32) / _STEP)
    Uc = cv2.remap(grid.U.coarse().astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Vc = cv2.remap(grid.V.coarse().astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sup = cv2.remap(grid.support.astype(np.uint8), gx, gy, cv2.INTER_NEAREST) > 0
    for F, col, col5 in ((Vc, (255, 0, 0), (255, 150, 0)), (Uc, (0, 170, 0), (0, 90, 255))):
        fl = np.floor(F + 0.5)
        edge = np.zeros((h, w), bool)
        edge[:-1, :] |= fl[:-1, :] != fl[1:, :]
        edge[:, :-1] |= fl[:, :-1] != fl[:, 1:]
        five = edge & (np.mod(fl, 5) == 0)
        out[edge & sup] = col
        out[five & sup] = col5
        m = edge & ~sup
        out[m] = (out[m] * 0.6 + np.array(col) * 0.4).astype(np.uint8)
    return out


def straighten(grid: Grid, side: str, u_edge: float, u_seen: float, v0: float, v1: float,
               inside: float = 7.0, off: float = 0.12) -> bool:
    """Beside a fold the squares of a page may not be seen: towards the back of a notebook the
    paper rises into the fold and its last cells are bare and bright.  The grid there rests on
    nothing: what the fit made of it had cells a third too wide on four of the author's blank
    pages, and on one it had slipped by a printed line - a cell almost twice as wide between
    cells too narrow.  Whatever is written there is drawn out and bent with the grid (a bar came
    out as a wide S, a letter half as wide again).

    So from where the squares end - or, further inside, from the first cell that is not as wide
    as the cells of its row deeper in the page (``off``: by more than an eighth) - the u field is
    continued STRAIGHT to the fold and past it: every cell as wide as the regular ones of its
    row.  (The true cells there are a little narrower - the paper turns away - but nothing says
    by how much; text does not stand on the vertical lines.)

    ``side``: where the fold is ("left" | "right"); ``u_edge``: the edge of the page there,
    ``u_seen``: where its squares end, ``v0`` .. ``v1``: its rows (all in cells of this grid).
    The field is changed in place; True if anything was changed."""
    Uc = grid.U.coarse().astype(np.float64)
    Vc = grid.V.coarse()
    ny, nx = Uc.shape
    if side == "right":  # (the same from the other side: columns counted from the fold)
        Uc, Vc = -Uc[:, ::-1], Vc[:, ::-1]
        u_edge, u_seen = -u_edge, -u_seen
    new = Uc.copy()
    done = False
    for j in range(ny):
        u = Uc[j]
        if not np.all(np.diff(u) > 0):
            continue  # (a row of the desk, where the field is anything)
        i0, i1 = int(np.searchsorted(u, u_edge + inside)), int(np.searchsorted(u, u_edge + inside + 6.0))
        if i1 >= nx or i1 - i0 < 8:
            continue
        if not v0 - 1.0 <= float(Vc[j, i0]) <= v1 + 1.0:
            continue
        s_ref = (u[i1] - u[i0]) / (i1 - i0)  # cells per node where the page is regular
        m = max(2, int(round(1.0 / s_ref)))  # nodes in a cell
        # the last node from which the grid is to be believed: at the end of the squares ...
        i_ok = int(np.searchsorted(u, u_seen + 0.5))
        # ... or further inside, where a cell is first too wide or too narrow
        for i in range(i0, max(i_ok - m, 0) - 1, -1):
            if abs((u[i + m] - u[i]) / (m * s_ref) - 1.0) > off:
                i_ok = max(i_ok, i + 1)
                break
        if i_ok <= 0 or i_ok >= i0:
            continue
        k = np.arange(i_ok)
        new[j, :i_ok] = u[i_ok] - s_ref * (i_ok - k)
        done = True
    if not done:
        return False
    # (one row is continued from a column a little further in than the next: the correction is
    # smoothed along the fold, so that no letter is sheared where two such rows meet)
    from scipy.ndimage import gaussian_filter1d
    corr = gaussian_filter1d((new - Uc).astype(np.float32), 3.0, axis=0, mode="nearest")
    if side == "right":
        corr = -corr[:, ::-1]
    grid.U.resid = (grid.U.resid + corr).astype(np.float32) if grid.U.resid is not None else corr.astype(np.float32)
    return True
