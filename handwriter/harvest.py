"""Harvesting labelled glyphs from real pages.

A page is prepared once (grid, ink layer, connected components, text lines; cached under
``out/cache``).  A human or an agent then *aligns* each line with its transcription by
writing the transcription in the normal input notation with component numbers attached:

    $z@3 (@4 x@5 ,@6 0@7 )@8 =@9+10 x@11 ^{2@12} -@13 2@14 x@15$

``@n+m`` after a symbol lists the components that make it up, ``@-`` marks a symbol that is
unusable, and the same component under two neighbouring symbols means they touch.
Function names are spelled ``\\fn{s@1 i@2+3 n@4}`` so that both the name and its letters are
collected.  The transcription is parsed by the real parser, so every component ends up
attached to a leaf of the formula tree: label, size level and structural role included.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from . import mathparse as mp
from .grid import detect_grid
from .imageio import load_photo
from .ink import CORE, PPC, InkColour, extract_ink, rectify
from .inline import MathSeg, TextSeg, UnderlineSeg, parse_inline
from .mathparse import ParseError
from . import places
from .symbols import TEXT_INPUT

ROOT = Path(__file__).resolve().parents[1]


def cache_dir() -> Path:
    """Where the prepared pages of the current library are kept."""
    return places.current().cache


def __getattr__(name: str):
    if name == "CACHE":  # (the constant of before 2026-12-02, for the tools that still say harvest.CACHE)
        return cache_dir()
    raise AttributeError(name)


MIN_AREA = 40  # px at PPC: smaller specks are dust (a full stop is about 80)


# --------------------------------------------------------------------------------------
# page preparation
# --------------------------------------------------------------------------------------

@dataclass
class Component:
    id: int
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int
    area: int
    cx: float
    cy: float
    peak: float
    line: int = -1
    light: float = 1.0  # paper brightness at the component relative to the lit part of the page


@dataclass
class PagePrep:
    name: str
    amount: np.ndarray  # float32 ink amount on the page raster
    labels: np.ndarray  # int32 component id per pixel (strokes with their rim), 0 = none
    comps: dict[int, Component]
    lines: list[float]  # v of the centre of each text line
    colour: InkColour
    u0: float
    v0: float
    ppc: int = PPC
    _rgb: np.ndarray | None = None
    also: np.ndarray | None = None  # int32: a second blob the pixel belongs to as well (where two blobs touch), 0 = none

    @property
    def rgb(self) -> np.ndarray:
        """Rectified photo (uint8) for viewing."""
        if self._rgb is None:
            from PIL import Image
            self._rgb = np.asarray(Image.open(cache_dir() / f"{self.name}.rect.jpg").convert("RGB"))
        return self._rgb

    def u(self, x):
        return self.u0 + (np.asarray(x, float) + 0.5) / self.ppc

    def v(self, y):
        return self.v0 + (np.asarray(y, float) + 0.5) / self.ppc

    def mask(self, comp_ids) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Boolean mask of the given components (with rim) cropped to their joint bounding box."""
        cs = [self.comps[i] for i in comp_ids]
        pad = 6
        x0 = max(0, min(c.x0 for c in cs) - pad)
        y0 = max(0, min(c.y0 for c in cs) - pad)
        x1 = min(self.labels.shape[1], max(c.x1 for c in cs) + pad)
        y1 = min(self.labels.shape[0], max(c.y1 for c in cs) + pad)
        ids = list(comp_ids)
        m = np.isin(self.labels[y0:y1, x0:x1], ids)
        if self.also is not None:
            m |= np.isin(self.also[y0:y1, x0:x1], ids)  # ink it shares with a blob it touches
        return m, (x0, y0, x1, y1)


def template_photos() -> dict[str, str]:
    """Template page code -> file name of its photo (``photos.txt`` of the current library)."""
    f = places.current().photos_txt
    out: dict[str, str] = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


# Around a place where two blobs were separated the ink belongs to both - but only as much as the
# cut itself took (cells; 0.02 = 2.5 px): enough that neither stroke has a notch.  More than that
# gives each blob a stub of the other (a dash over an «є» from the tip of the loop above it, an
# arrowhead under a «д»).  Where strokes cross or lie on each other, ``stroke`` lines follow them.
SHARE = 0.02


def _hand_lines(word: str) -> dict[str, list[tuple[float, float, float, float, float]]]:
    f = places.current().harvest / "cuts.txt"
    out: dict[str, list[tuple[float, float, float, float, float]]] = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                toks = v.split()
                kind = ""
                if toks and toks[0].isalpha():
                    kind, toks = toks[0], toks[1:]
                if kind != word:
                    continue
                nums = [float(t) for t in toks]
                if len(nums) in (4, 5):
                    out.setdefault(k.strip(), []).append(tuple(nums[:4]) + (nums[4] if len(nums) == 5 else SHARE,))
    return out


def hand_cuts() -> dict[str, list[tuple[float, float, float, float, float]]]:
    """Places where two things that touch are separated by hand (``harvest/cuts.txt``):
    ``<page>: u0 v0 u1 v1 [r]`` — a straight cut in page cells; ``r``: how far around the cut the
    ink belongs to both sides (cells; default ``SHARE``)."""
    return _hand_lines("")


# Half the width of a pen stroke (cells; 5 px): how far a ``stroke`` line reaches where the width of
# the stroke cannot be measured (it never runs alone).
STROKE_R = 0.04
# ... and ink this close outside the reach of the lines of a place goes to the nearest of them
STROKE_RIM = 0.03


def hand_strokes() -> dict[str, list[tuple[list[tuple[float, float]], float | None, int]]]:
    """Strokes drawn by hand through a place where blobs touch (``harvest/cuts.txt``):
    ``<page>: stroke u v  u v  ... [r]`` — the centre line of ONE stroke of one blob, as a chain of
    points in page cells; ``r``: half the width of the stroke (cells; if it is left out the width
    is measured where the stroke runs alone, see ``_trace``).  The FIRST point lies on ink that
    is the blob's beyond doubt (away from the contact): it says whose the stroke is.
    Per page: [(points, r or None, line number in the file)]."""
    f = places.current().harvest / "cuts.txt"
    out: dict[str, list[tuple[list[tuple[float, float]], float | None, int]]] = {}
    if f.exists():
        for n, line in enumerate(f.read_text(encoding="utf-8-sig").splitlines(), start=1):
            line = line.split("#")[0].strip()
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            toks = v.split()
            if not toks or toks[0] != "stroke":
                continue
            try:
                nums = [float(t) for t in toks[1:]]
            except ValueError:
                raise ValueError(f"harvest/cuts.txt, line {n}: a stroke line holds numbers only") from None
            r = nums.pop() if len(nums) % 2 else None
            if len(nums) < 4:
                raise ValueError(f"harvest/cuts.txt, line {n}: a stroke line needs at least two points")
            out.setdefault(k.strip(), []).append(([(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)], r, n))
    return out


def find_photo(name: str) -> Path:
    place = places.current()
    chosen = template_photos().get(name)
    if chosen:
        for folder in place.photo_dirs:
            p = folder / chosen
            if p.exists():
                return p
        raise FileNotFoundError(f"{name}: photos.txt of the library names {chosen}, which is not among its photos")
    # a page that is not of the template (a sample of real writing, a blank page): by its name, in
    # the folders of the library first, then in the project's input/ folders (in the order of before)
    folders = list(place.photo_dirs) + [ROOT / "input" / sub for sub in ("samples", "blank", "template")]
    for folder in sorted(set(folders), key=_photo_order(folders)):
        for ext in (".jpg", ".jpeg", ".png"):
            p = folder / (name + ext)
            if p.exists():
                return p
    raise FileNotFoundError(name)


def _photo_order(folders: list[Path]):
    """Sort key: samples, blank, template of the project's input/ as before 2026-12-02; a library's own
    folders before them (in their order)."""
    old = [ROOT / "input" / sub for sub in ("samples", "blank", "template")]
    own = [f for f in folders if f not in old]
    rank = {f: i for i, f in enumerate(own + old)}
    return lambda f: rank[f]


def _detect_lines(body: np.ndarray, comps: list[Component], ppc: int) -> list[float]:
    prof = np.zeros(body.shape[0], np.float32)
    for c in comps:
        prof[c.y0:c.y1] += c.area / max(c.y1 - c.y0, 1)
    sm = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.22 * ppc).ravel()
    pk, _ = find_peaks(sm, distance=int(1.2 * ppc), prominence=0.05 * float(sm.max() + 1e-6))
    centres = [float(p) for p in pk]
    # components far from every detected line form lines of their own (short headings etc.)
    left = sorted(c.cy for c in comps if c.area > 60 and
                  (not centres or min(abs(c.cy - p) for p in centres) > 1.5 * ppc))
    group: list[float] = []
    for y in left:
        if group and y - group[-1] > 1.0 * ppc:
            centres.append(float(np.median(group)))
            group = []
        group.append(y)
    if group:
        centres.append(float(np.median(group)))
    return sorted(centres)


def _extract(name: str, photo, grid, is_template: bool, frame=None, tag: str = "layer", keep_raw: bool = False):
    """Photo -> ink layer on the page raster.  ``frame``: the raster to use (u0, v0, u1, v1 in cells);
    by default the whole grid, or for a template page (photographed with the desk around it) the paper.

    For template pages the layer is cached (``out/cache/<page>.<tag>.npz``), so that the division
    into rows and blobs can be redone without going through the photo again."""
    from .ink import InkLayer, PageRaster
    f = cache_dir() / f"{name}.{tag}.npz"
    if is_template and f.exists():
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        raw = z["raw"].astype(np.float32) if "raw" in z.files else None
        if raw is not None or not keep_raw:
            return InkLayer(PageRaster(z["amount"].astype(np.float32), meta["u0"], meta["v0"], meta["ppc"]), z["matte"],
                            z["body"], z["body"], InkColour.from_json(meta["colour"]), z["light"], z["light"], raw=raw)
    bounds = frame
    if bounds is None and is_template:
        from .page import analyze_page
        geom = analyze_page(photo.rgb, grid, with_ink=False, sheet=True)
        bounds = (geom.left + 0.3, geom.top + 0.3, geom.right - 0.3, geom.bottom - 0.3)
    layer = extract_ink(photo.rgb, grid, bounds, keep_raw=keep_raw)
    if is_template:
        rast = layer.amount
        meta = dict(colour=layer.colour.to_json(), u0=rast.u0, v0=rast.v0, ppc=rast.ppc)
        extra = {"raw": layer.raw.astype(np.float16)} if layer.raw is not None else {}
        np.savez_compressed(f, amount=rast.data.astype(np.float16), matte=layer.matte, body=layer.body,
                            light=layer.light, meta=json.dumps(meta), **extra)
        rast.data = rast.data.astype(np.float16).astype(np.float32)  # exactly what a later run will load
        if layer.raw is not None:
            layer.raw = layer.raw.astype(np.float16).astype(np.float32)
    return layer


# How the rows of a template page are found.  1: every page as a page of words - the rows are the
# bumps of the ink profile (``rows.find_rows``).  2 (since 2026-12-12): a page of symbols as a
# form - the template says how many rows it has and how far apart (``rows.find_form_rows``);
# pages of words as before.  A page that is prepared keeps the way it was divided (``rows`` in
# its prep.npz; none there: 1): the lines of its alignment and everything corrected by hand
# name its rows and its pieces of ink, so it must come out the same whenever it is divided
# again (a cut by hand in the window does that).  Only a page that is prepared for the first
# time, or analysed anew, is divided the way of today.
ROWS_NOW = 2
_FORMS: dict = {}


def form_of(name: str) -> list[tuple[int, float]] | None:
    """What the template says about the rows of page ``name`` if it is a page of symbols: for every
    row, the page code first, (how many printed lines below the row before it it begins, how tall
    it is - cells).  None for a page of words and for a page the template does not have."""
    manifest = ROOT / "template" / "manifest.txt"
    try:
        stamp = manifest.stat().st_mtime_ns
    except OSError:
        return None
    if _FORMS.get("stamp") != stamp:
        from .template import load_manifest
        _FORMS.clear()
        _FORMS["stamp"] = stamp
        for page in load_manifest(manifest):
            if page.part != "words" and len(page.rows) > 1:
                _FORMS[page.id] = [(int(r.step), float(r.asc + r.desc)) for r in page.rows]
    return _FORMS.get(name)


def rows_method(name: str) -> int:
    """The way the rows of the prepared page ``name`` were found; of a page that is not prepared
    yet: the way of today."""
    f = cache_dir() / f"{name}.prep.npz"
    if not f.exists():
        return ROWS_NOW
    z = np.load(f, allow_pickle=False)
    return int(json.loads(str(z["meta"])).get("rows", 1))


def divide_rows(name: str, layer, method: int | None = None):
    """A template page is written on every second line and its rows touch: the ink is divided
    into rows before the blobs are numbered - by the hand cuts of ``harvest/cuts.txt`` first, then
    by a seam between every two rows (``rows.split_rows``).

    Returns (ink mask with the cuts and seams opened, rows, band index per pixel, reach, crossed):
    ``reach`` gives, for every ink pixel a seam or a hand cut passes through, how far around it the
    ink is shared by the blobs that meet there (pixels); ``crossed`` marks the seams' share of it.

    ``method``: how the rows are found (``ROWS_NOW``); None: as the page was divided before."""
    from .rows import apply_cuts, clear_fold, split_rows
    form = form_of(name) if (rows_method(name) if method is None else method) >= 2 else None
    rast = layer.amount
    a, ppc = rast.data, rast.ppc
    whole = clear_fold(layer.body, ppc)
    cuts = hand_cuts().get(name, [])
    body = apply_cuts(whole, cuts, rast.u0, rast.v0, ppc)
    reach = np.zeros(body.shape, np.float32)
    for cut in cuts:
        line = ~apply_cuts(np.ones(body.shape, bool), [cut], rast.u0, rast.v0, ppc) & whole
        reach[line] = np.maximum(reach[line], cut[4] * ppc)
    open_ = apply_cuts(np.ones(body.shape, bool), cuts, rast.u0, rast.v0, ppc)  # the seams may use the cuts
    body, rows, _, band, crossed = split_rows(body, np.where(open_, a, 0.0) if cuts else a, ppc, form)
    reach[crossed] = np.maximum(reach[crossed], SHARE * ppc)
    return body, rows, band, reach, crossed


def _segment(name: str, layer, is_template: bool, method: int | None = None):
    """Divide the ink of a layer into numbered blobs.  (``method``: see ``divide_rows``.)

    Returns (labels, body_ids, components, v of the row centres, also): ``labels`` gives every
    stroke pixel with its rim the number of its blob, ``body_ids`` only the strokes themselves,
    ``also`` a second blob for ink that two blobs share where they touch (None if there is none)."""
    rast = layer.amount
    a = rast.data
    ppc = rast.ppc
    body = layer.body
    band = None
    reach = None
    if is_template:
        body, rows, band, reach, _ = divide_rows(name, layer, method)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, lab.ravel(), a.ravel())
    first_px = np.unique(lab, return_index=True)[1]  # one pixel of every blob (labels are 0..n-1, all present)
    raw: list[Component] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        ly = min(int(cent[i][1]) // 8, layer.light.shape[0] - 1)
        lx = min(int(cent[i][0]) // 8, layer.light.shape[1] - 1)
        raw.append(Component(i, int(x), int(y), int(x + w), int(y + h), int(area), float(cent[i][0]),
                             float(cent[i][1]), float(peak[i]), light=float(layer.light[ly, lx])))
    if band is not None:
        centres = [float(r.y(a.shape[1] / 2.0)) for r in rows]
        for c in raw:
            c.line = int(band.ravel()[first_px[c.id]])
    else:
        centres = _detect_lines(layer.body, raw, ppc)
        for c in raw:
            c.line = int(np.argmin([abs(c.cy - p) for p in centres])) if centres else 0
    raw.sort(key=lambda c: (c.line, c.x0))
    remap = np.zeros(n, np.int32)
    numbers = _stable_numbers(name, raw)
    for new, c in zip(numbers, raw):
        remap[c.id] = new
        c.id = new
    body_ids = remap[lab]
    # every matte pixel takes the id of the nearest stroke
    _, idx = cv2.distanceTransformWithLabels((body_ids == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(idx.max()) + 1, np.int32)
    on = body_ids > 0
    lut[idx[on]] = body_ids[on]
    matte = layer.matte
    if band is not None:
        # ink belongs to a blob only close to it (a broken hairline does, a speck of dust half a
        # cell away does not), and the rim of a blob stays on its own side of the seam
        matte = matte & (cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0)
        row_of = np.zeros(int(body_ids.max()) + 1, np.int32)
        for c in raw:
            row_of[c.id] = c.line + 1
        near = lut[idx]
        matte = matte & (row_of[near] == band.astype(np.int32) + 1)
    labels = np.where(matte, lut[idx], 0).astype(np.int32)
    also = None
    if reach is not None and (reach > 0).any():
        labels, also, body_ids = _share(labels, body_ids, layer.matte, reach)
    traced = traced_strokes(name, layer.body, rast.u0, rast.v0, ppc)
    if traced:
        labels, also, body_ids = _own_strokes(labels, also, body_ids, layer.matte, traced, ppc)
    return labels, body_ids, raw, [float(rast.v_of_y(p)) for p in centres], also


def _share(labels: np.ndarray, body_ids: np.ndarray, support: np.ndarray, reach: np.ndarray):
    """Ink at a place where two blobs were separated belongs to both of them.

    Where the tip of a descender of one row touches a letter of the next, the ink the cut took is
    part of both strokes; given to one of them only, the other has a notch.  ``reach``: for every
    ink pixel a seam or a hand cut passes through, how far around it the ink is shared (pixels:
    the width of the cut, no more - see ``SHARE``); ``support``: all ink with its soft rim.
    (Strokes that cross or lie on each other are divided afterwards, by ``_own_strokes``.)
    Returns (labels - the pixels of the cuts given to the nearest blob -, second owner per pixel
    or None if nothing is shared, strokes)."""
    from scipy.spatial import cKDTree
    H, W = labels.shape
    labels = labels.copy()
    body_ids = body_ids.copy()
    also = np.zeros((H, W), np.int32)
    n, cl, stats, _ = cv2.connectedComponentsWithStats((reach > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        place = cl[y:y + h, x:x + w] == i
        r = float(reach[y:y + h, x:x + w][place].max())
        pad = int(np.ceil(r)) + 2
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        here = cl[y0:y1, x0:x1] == i
        sup = support[y0:y1, x0:x1]
        lab = labels[y0:y1, x0:x1]
        strokes = body_ids[y0:y1, x0:x1]
        # the blobs that meet here: the ones whose strokes lie right at the cut
        dist = cv2.distanceTransform((~here).astype(np.uint8), cv2.DIST_L2, 5)
        meet = [int(v) for v in np.unique(strokes[(dist <= 3.0) & (strokes > 0)])]
        if len(meet) < 2:
            continue
        sub = also[y0:y1, x0:x1]
        ys, xs = np.nonzero((dist <= r) & sup)
        ids = lab[ys, xs]
        pts = np.stack([ys, xs], 1).astype(np.float32)
        owned = np.isin(ids, meet)
        if not owned.any():
            continue
        free = ids == 0  # (the pixels of the cut itself, and rim that was left on the wrong side of it)
        if free.any():
            _, j = cKDTree(pts[owned]).query(pts[free])
            ids[free] = ids[owned][j]
            lab[ys[free], xs[free]] = ids[free]
        for b_ in meet:
            mine, other = ids == b_, np.isin(ids, [m for m in meet if m != b_])
            if mine.any() and other.any():
                _, j = cKDTree(pts[other]).query(pts[mine])
                sub[ys[mine], xs[mine]] = ids[other][j]
    return labels, (also if also.any() else None), body_ids


def _trace(xy: np.ndarray, ink: np.ndarray, r: float | None, ppc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A stroke drawn by hand, made exact: points every 1.5 px along it (x, y) and half the width
    of the stroke at each of them (pixels).

    Nobody reads a centre line off a picture to the pixel.  Where the stroke runs alone (the
    ink across it is one run no wider than a stroke, and the line lies in it or right beside it)
    the points are moved onto the middle of that run and the width is measured; through the
    place itself - where two strokes lie on each other and there is no telling - the correction
    and the width are carried over from the clean stretches on both sides.  ``r``: a fixed half
    width (pixels) instead of the measured one."""
    H, W = ink.shape
    seg = np.hypot(*np.diff(xy, axis=0).T)
    along = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(along[-1] / 1.5) + 1)
    t = np.linspace(0.0, along[-1], n)
    x, y = np.interp(t, along, xy[:, 0]), np.interp(t, along, xy[:, 1])
    idx = np.arange(n)
    dx = x[np.minimum(idx + 3, n - 1)] - x[np.maximum(idx - 3, 0)]
    dy = y[np.minimum(idx + 3, n - 1)] - y[np.maximum(idx - 3, 0)]
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    nx, ny = -dy / norm, dx / norm
    ts = np.arange(-0.09 * ppc, 0.09 * ppc + 0.25, 0.5)
    mid = len(ts) // 2
    off, half = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        xs, ys = np.round(x[i] + ts * nx[i]).astype(int), np.round(y[i] + ts * ny[i]).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        v = np.zeros(len(ts), bool)
        v[ok] = ink[ys[ok], xs[ok]]
        d = np.diff(np.r_[0, v.astype(np.int8), 0])
        best = None
        for ra, rb in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            gap = 0.0 if ra <= mid < rb else 0.5 * min(abs(ra - mid), abs(rb - 1 - mid))
            if best is None or gap < best[0]:
                best = (gap, int(ra), int(rb))
        if best is None or best[0] > 0.045 * ppc or best[1] == 0 or best[2] == len(ts):
            continue  # no stroke here, or ink that runs out of sight: two strokes side by side
        width = 0.5 * (best[2] - best[1])
        centre = 0.5 * (ts[best[1]] + ts[best[2] - 1])
        if width > 0.105 * ppc or abs(centre) > 0.055 * ppc:
            continue  # wider than a stroke (two in one), or not the stroke that was meant
        off[i], half[i] = centre, 0.5 * width
    good = ~np.isnan(off)
    if good.sum() >= 3:
        from scipy.ndimage import median_filter
        o = np.interp(idx, idx[good], median_filter(off[good], 5, mode="nearest"))
        w = np.interp(idx, idx[good], median_filter(half[good], 5, mode="nearest"))
        ker = np.ones(9) / 9.0
        o = np.convolve(np.pad(o, 4, mode="edge"), ker, mode="valid")
        w = np.convolve(np.pad(w, 4, mode="edge"), ker, mode="valid") + 1.0
    else:
        o, w = np.zeros(n), np.full(n, STROKE_R * ppc)
    if r is not None:
        w = np.full(n, r)
    return x + o * nx, y + o * ny, w


def traced_strokes(name: str, ink: np.ndarray, u0: float, v0: float, ppc: int):
    """The hand-drawn strokes of a page as they are used: [(x, y, half width - arrays in pixels of the
    raster -, line number in ``harvest/cuts.txt``)]."""
    out = []
    for pts, r, n in hand_strokes().get(name, []):
        xy = np.array([((u - u0) * ppc, (v - v0) * ppc) for u, v in pts], np.float64)
        out.append((*_trace(xy, ink, None if r is None else r * ppc, ppc), n))
    return out


def _own_strokes(labels: np.ndarray, also: np.ndarray | None, body_ids: np.ndarray, support: np.ndarray,
                 traced: list, ppc: int):
    """Ink at a place where blobs touch, divided by the strokes somebody drew through it.

    A seam is one line from the left edge of the page to the right; where the loop of a «д» lies ON
    the hump of the «т» below it, or a tail passes through a tall loop, no line divides the two
    letters - each stroke has to be followed through the place.  ``traced`` (``traced_strokes``)
    are those strokes: the ink within a stroke's width of its line belongs to the blob under the
    line's first point, ink within the width of the lines of two blobs to both, and ink just
    outside (the soft rim) to the blob of the nearest line.  Everything a radius around a cut
    used to hand out as well - a stub of the other letter's stroke - stays with its letter.
    Returns (labels, second owner per pixel or None, strokes)."""
    H, W = labels.shape
    labels, body_ids = labels.copy(), body_ids.copy()
    also = np.zeros((H, W), np.int32) if also is None else also.copy()
    rim = STROKE_RIM * ppc
    tubes = []
    for x, y, half, n in traced:
        reach = float(half.max()) + rim
        x0, x1 = int(max(0, np.floor(x.min() - reach - 2))), int(min(W, np.ceil(x.max() + reach + 3)))
        y0, y1 = int(max(0, np.floor(y.min() - reach - 2))), int(min(H, np.ceil(y.max() + reach + 3)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"harvest/cuts.txt, line {n}: the stroke lies outside the page")
        d = np.full((y1 - y0, x1 - x0), np.inf, np.float32)  # <= 0: within the stroke
        for px, py, hw in zip(x, y, half):
            m = int(np.ceil(hw + rim)) + 1
            xa, xb = max(x0, int(px) - m), min(x1, int(px) + m + 2)
            ya, yb = max(y0, int(py) - m), min(y1, int(py) + m + 2)
            if xa >= xb or ya >= yb:
                continue
            gy, gx = np.mgrid[ya:yb, xa:xb]
            sl = d[ya - y0:yb - y0, xa - x0:xb - x0]
            np.minimum(sl, (np.hypot(gx - px, gy - py) - hw).astype(np.float32), out=sl)
        # whose stroke it is: the blob whose ink lies under its first point
        fx, fy = float(x[0]), float(y[0])
        xa, xb = int(max(0, fx - 5)), int(min(W, fx + 6))
        ya, yb = int(max(0, fy - 5)), int(min(H, fy + 6))
        yy, xx = np.nonzero(body_ids[ya:yb, xa:xb] > 0)
        if not len(yy):
            raise ValueError(f"harvest/cuts.txt, line {n}: no ink under the first point of the stroke")
        j = int(np.argmin(np.hypot(yy + ya - fy, xx + xa - fx)))
        tubes.append((int(body_ids[ya + yy[j], xa + xx[j]]), (x0, y0, x1, y1), d))
    # the lines of one place: those whose reaches overlap
    group = list(range(len(tubes)))

    def find(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in range(len(tubes)):
        for j in range(i):
            a, b = tubes[i][1], tubes[j][1]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                group[find(i)] = find(j)
    for g in sorted({find(i) for i in range(len(tubes))}):
        part = [tubes[i] for i in range(len(tubes)) if find(i) == g]
        x0, y0 = min(t[1][0] for t in part), min(t[1][1] for t in part)
        x1, y1 = max(t[1][2] for t in part), max(t[1][3] for t in part)
        blobs = sorted({t[0] for t in part})
        dist = np.full((len(blobs), y1 - y0, x1 - x0), np.inf, np.float32)
        for blob, (bx0, by0, bx1, by1), d in part:
            sl = dist[blobs.index(blob), by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
            np.minimum(sl, d, out=sl)
        order = np.argsort(dist, axis=0)
        first = np.take_along_axis(dist, order[:1], 0)[0]
        ids = np.array(blobs, np.int32)
        lab, sub, strokes = labels[y0:y1, x0:x1], also[y0:y1, x0:x1], body_ids[y0:y1, x0:x1]
        zone = support[y0:y1, x0:x1] & (first <= rim)
        # (ink of a blob that has no line here is not touched outside the strokes themselves)
        zone &= (first <= 0) | (lab == 0) | np.isin(lab, ids)
        lab[zone] = ids[order[0]][zone]
        sub[zone] = 0
        if len(blobs) > 1:
            second = np.take_along_axis(dist, order[1:2], 0)[0]
            both = zone & (second <= 0)
            sub[both] = ids[order[1]][both]
        moved = zone & (strokes > 0)
        strokes[moved] = lab[moved]
    return labels, (also if also.any() else None), body_ids


def is_legacy(name: str) -> bool:
    """Was this page aligned on a raster made with the old, wobbling maps (before 2026-11-26)?
    Its blobs are then reproduced on such a raster and carried over to the true one."""
    f = signature_path(name)
    return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("maps") != "spline"


def _old_positions(maps_old, maps_new, chunk: int = 512):
    """Two rasters show the same photo through different maps.  For every pixel of the new raster:
    its position (x, y) on the old one."""
    mx0, my0 = maps_old
    mx1, my1 = maps_new
    h, w = mx1.shape
    J = np.array([[np.mean(np.diff(mx1[::16], axis=1)), np.mean(np.diff(mx1[:, ::16], axis=0))],
                  [np.mean(np.diff(my1[::16], axis=1)), np.mean(np.diff(my1[:, ::16], axis=0))]], float)
    Ji = np.linalg.inv(J) * 0.8  # (damped: the old map's own step swings between 0.75 and 1.5 of the true one)
    px = np.empty((h, w), np.float32)
    py = np.empty((h, w), np.float32)
    worst = 0.0
    for y0 in range(0, h, chunk):
        y1 = min(h, y0 + chunk)
        tx, ty = mx1[y0:y1], my1[y0:y1]
        qx, qy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        gx, gy = qx.copy(), qy.copy()
        for _ in range(22):
            ex = cv2.remap(mx0, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - tx
            ey = cv2.remap(my0, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - ty
            qx -= (Ji[0, 0] * ex + Ji[0, 1] * ey).astype(np.float32)
            qy -= (Ji[1, 0] * ex + Ji[1, 1] * ey).astype(np.float32)
            np.clip(qx, 0, w - 1, out=qx)
            np.clip(qy, 0, h - 1, out=qy)
        ex = cv2.remap(mx0, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - tx
        ey = cv2.remap(my0, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - ty
        # where the two rasters cannot be matched (the rim of the old raster, where its mesh ended,
        # and what lies outside the photo) nothing is carried over; the caller checks that no blob
        # was there.  A match must also lie where the pixel is: the two rasters differ by a wobble of
        # a pixel or two, never more.  (Where the old map runs flat at the rim any place "matches":
        # bits of ink from the rim were once carried into the middle of blobs far away - a word
        # «на» came out with a swirl 2 cells under it.)
        lost = (np.hypot(ex, ey) > 0.3) | (np.abs(qx - gx) > 6.0) | (np.abs(qy - gy) > 6.0)
        qx[lost] = -10.0
        qy[lost] = -10.0
        px[y0:y1], py[y0:y1] = qx, qy
    del worst
    return px, py


def prepare(name: str, force: bool = False, rows: int | None = None) -> PagePrep:
    """Grid, ink layer, blobs and rows of a real page (cached in out/cache).  ``rows``: how the
    rows of a template page are found (``ROWS_NOW``); None: as the page was divided before, a
    page that is prepared for the first time the way of today."""
    CACHE = cache_dir()
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.prep.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        comps = {int(r[0]): Component(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]),
                                      float(r[6]), float(r[7]), float(r[8]), int(r[9]), float(r[10]))
                 for r in z["comps"]}
        return PagePrep(name, z["amount"].astype(np.float32), z["labels"], comps, meta["lines"],
                        InkColour.from_json(meta["colour"]), meta["u0"], meta["v0"], meta["ppc"],
                        also=z["also"] if "also" in z.files else None)
    from PIL import Image

    from .grid import legacy_maps
    is_template = name in template_photos()
    photo = load_photo(find_photo(name))
    grid = detect_grid(photo.rgb)
    if is_legacy(name):
        # 1. the blobs as they were numbered: on a raster made with the old maps
        with legacy_maps():
            old = _extract(name, photo, grid, is_template, tag="layer0")
            labels0, body0, raw, lines_v, also0 = _segment(name, old, is_template)
            r0 = old.amount
            ppc = r0.ppc
            frame = (r0.u0, r0.v0, r0.u0 + r0.data.shape[1] / ppc, r0.v0 + r0.data.shape[0] / ppc)
            maps0 = grid.rectify_maps(*frame, ppc)
        check = int(labels0.astype(np.int64).sum() % (2 ** 31))
        light0 = old.light
        del old
        # 2. the ink on the true raster, same frame
        layer = _extract(name, photo, grid, is_template, frame=frame, keep_raw=True)
        if layer.amount.data.shape != labels0.shape:
            raise RuntimeError(f"{name}: the two rasters differ in size")
        # 3. the blobs carried over
        px, py = _old_positions(maps0, grid.rectify_maps(*frame, ppc))
        del maps0
        labels = cv2.remap(labels0.astype(np.float32), px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=0).astype(np.int32)
        body_ids = cv2.remap(body0.astype(np.float32), px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(np.int32)
        also = None if also0 is None else cv2.remap(also0.astype(np.float32), px, py, cv2.INTER_NEAREST,
                                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.int32)
        del px, py, labels0, body0, also0
        a = np.where(labels > 0, layer.raw, 0.0).astype(np.float32)
        from scipy import ndimage
        boxes = ndimage.find_objects(body_ids)
        wanted = _aligned_numbers(name)
        kept: list[Component] = []
        for c in raw:
            sl = boxes[c.id - 1] if c.id - 1 < len(boxes) else None
            m = (body_ids[sl] == c.id) if sl is not None else np.zeros((1, 1), bool)
            if m.sum() < 0.45 * c.area:
                if c.id in wanted:
                    raise RuntimeError(f"{name}: blob {c.id} (area {c.area}), which the alignment uses, could not "
                                       f"be carried over to the true raster")
                continue  # something at the rim of the raster (page edge, shadow of the fold): not writing
            ys, xs = np.nonzero(m)
            c.x0, c.y0, c.x1, c.y1 = sl[1].start, sl[0].start, sl[1].stop, sl[0].stop
            c.area = int(m.sum())
            c.cx, c.cy = float(xs.mean() + c.x0), float(ys.mean() + c.y0)
            c.peak = float(a[sl][m].max())
            kept.append(c)
        raw = kept
        rast_u0, rast_v0 = r0.u0, r0.v0
        colour = layer.colour
        extra = {"legacy_check": check}
        del light0
    else:
        layer = _extract(name, photo, grid, is_template)
        method = rows_method(name) if rows is None else int(rows)
        labels, body_ids, raw, lines_v, also = _segment(name, layer, is_template, method)
        a = layer.amount.data
        ppc = layer.amount.ppc
        rast_u0, rast_v0 = layer.amount.u0, layer.amount.v0
        frame = (rast_u0, rast_v0, rast_u0 + a.shape[1] / ppc, rast_v0 + a.shape[0] / ppc)
        colour = layer.colour
        extra = {"rows": method} if is_template and method != 1 else {}  # (1: the file as it always was)
    rect = rectify(photo.rgb, grid, frame).data
    Image.fromarray((np.clip(rect, 0, 1) * 255 + 0.5).astype(np.uint8)).save(CACHE / f"{name}.rect.jpg", quality=92)
    return _finish(name, f, is_template, a, labels, body_ids, also, raw, lines_v, colour, rast_u0, rast_v0, ppc, extra)


def _finish(name: str, f: Path, is_template: bool, a, labels, body_ids, also, raw, lines_v, colour,
            rast_u0: float, rast_v0: float, ppc: int, extra: dict) -> PagePrep:
    """The last step of ``prepare``: the boxes of the blobs, the file of the prepared page."""
    if also is not None or is_template:
        # the box of a blob takes in the ink it shares with a neighbour, and strokes it was given by hand
        from scipy import ndimage
        known = {c.id: c for c in raw}
        if also is not None:
            also = np.where(np.isin(also, list(known)) & (labels > 0), also, 0).astype(np.int32)
        for owned in ((body_ids,) if also is None else (body_ids, also)):
            for cid, sl in enumerate(ndimage.find_objects(owned), start=1):
                if sl is not None and cid in known:
                    c = known[cid]
                    c.x0, c.y0 = min(c.x0, sl[1].start), min(c.y0, sl[0].start)
                    c.x1, c.y1 = max(c.x1, sl[1].stop), max(c.y1, sl[0].stop)
        if also is not None and not also.any():
            also = None
    table = np.array([[c.id, c.x0, c.y0, c.x1, c.y1, c.area, c.cx, c.cy, c.peak, c.line, c.light] for c in raw],
                     np.float64)
    meta = dict(lines=lines_v, colour=colour.to_json(), u0=rast_u0, v0=rast_v0, ppc=ppc, **extra)
    more = {} if also is None else {"also": also}
    np.savez_compressed(f, amount=a.astype(np.float16), labels=labels, comps=table, meta=json.dumps(meta), **more)
    return PagePrep(name, a.astype(np.float16).astype(np.float32), labels, {c.id: c for c in raw}, lines_v, colour,
                    rast_u0, rast_v0, ppc, also=also)


def prepare_again(name: str, anew: bool = False) -> PagePrep:
    """The rows and blobs of a template page made anew after a change of ``harvest/cuts.txt`` -
    from its cached ink layer, without going through the photo again: the grid, the ink and the
    picture of the page are what they were, and finding the grid is half of the time of
    ``prepare``.  (A page without a cached layer, and a page of the first days whose blobs live on
    another raster, is prepared in full.)

    The rows are found the way they were found when the page was prepared - the page must come
    out the same when nothing changed.  ``anew``: the way of today (``ROWS_NOW``): for a page
    nothing refers to yet."""
    CACHE = cache_dir()
    f = CACHE / f"{name}.prep.npz"
    method = ROWS_NOW if anew else rows_method(name)
    if (name not in template_photos() or is_legacy(name) or not (CACHE / f"{name}.layer.npz").exists()
            or not (CACHE / f"{name}.rect.jpg").exists()):
        return prepare(name, force=True, rows=method)
    layer = _extract(name, None, None, True)
    labels, body_ids, raw, lines_v, also = _segment(name, layer, True, method)
    rast = layer.amount
    return _finish(name, f, True, rast.data, labels, body_ids, also, raw, lines_v, layer.colour, rast.u0, rast.v0,
                   rast.ppc, {"rows": method} if method != 1 else {})


# Blobs used by the alignment that may lose their number in the extraction under way without it
# being stopped: the ones the user is dividing by hand (``fixing.cut_ink`` sets it, and gives the
# number on to a piece afterwards).
_MAY_VANISH = 0


def signature_path(name: str) -> Path:
    return places.current().harvest / f"{name}.comps.json"


def _stable_numbers(name: str, comps: list[Component]) -> list[int]:
    """Component numbers for a freshly extracted page.

    The alignment files refer to components by number.  The numbers of the first extraction
    are recorded (with each component's box) in ``harvest/<page>.comps.json``; a later
    extraction gives every component the number of the recorded one it coincides with, so the
    alignments survive a lost cache and small changes of the extraction code.  Components
    that match nothing get new numbers; if components used by the alignment cannot be found
    again the build stops rather than mislabel ink."""
    f = signature_path(name)
    fresh = list(range(1, len(comps) + 1))
    if not f.exists():
        # ("maps": the page raster is made with true maps; files without it date from before 2026-11-26)
        f.write_text(json.dumps({"maps": "spline",
                                 "boxes": {str(i): [c.x0, c.y0, c.x1, c.y1, c.area] for i, c in zip(fresh, comps)}}),
                     encoding="utf-8")
        return fresh
    old = {int(k): v for k, v in json.loads(f.read_text(encoding="utf-8"))["boxes"].items()}
    if len(old) == len(comps) and all(old.get(i, [None])[:4] == [c.x0, c.y0, c.x1, c.y1] for i, c in zip(fresh, comps)):
        return fresh

    out, used, lost = [], set(), 0
    for c in comps:
        best, best_iou = None, 0.0
        for k, (x0, y0, x1, y1, _a) in old.items():
            if k in used or x1 <= c.x0 or c.x1 <= x0 or y1 <= c.y0 or c.y1 <= y0:
                continue
            inter = (min(x1, c.x1) - max(x0, c.x0)) * (min(y1, c.y1) - max(y0, c.y0))
            iou = inter / float((x1 - x0) * (y1 - y0) + (c.x1 - c.x0) * (c.y1 - c.y0) - inter)
            if iou > best_iou:
                best, best_iou = k, iou
        if best is not None and best_iou >= 0.6:
            used.add(best)
            out.append(best)
        else:
            out.append(-1)
    nxt = max(old) + 1
    fresh_boxes = {}
    for i, k in enumerate(out):
        if k < 0:
            out[i] = nxt
            c = comps[i]
            fresh_boxes[str(nxt)] = [c.x0, c.y0, c.x1, c.y1, c.area]
            nxt += 1
    if fresh_boxes:
        # A number once given stays with its blob: blobs that a hand cut or a moved seam created are
        # recorded as well.  (They used to be numbered afresh at every extraction, in the order of
        # the page: when a seam moved and one more blob appeared, the piece of a quotation mark
        # that the alignment calls 150 became 151 and an «Н» took its number.)
        sig = json.loads(f.read_text(encoding="utf-8"))
        sig["boxes"].update(fresh_boxes)
        f.write_text(json.dumps(sig), encoding="utf-8")
    wanted = _aligned_numbers(name)
    lost = sorted(wanted - used)
    if len(lost) > max(0.02 * max(len(wanted), 1), _MAY_VANISH):
        raise RuntimeError(f"{name}: the ink extraction changed and {len(lost)} components used by "
                           f"harvest/{name}.txt can no longer be found (e.g. {lost[:8]}); the page has to be re-aligned")
    return out


def _aligned_numbers(name: str) -> set[int]:
    f = places.current().harvest / f"{name}.txt"
    if not f.exists():
        return set()
    out: set[int] = set()
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("L"):
            for m in re.finditer(r"@(\d+(?:\+\d+)*)", line):
                out.update(int(t) for t in m.group(1).split("+"))
    return out


# --------------------------------------------------------------------------------------
# annotated transcription
# --------------------------------------------------------------------------------------

_ANN = re.compile(r"@(-|\d+(?:\+\d+)*)")
_MATH_TOK = re.compile(r"\\[a-zA-Z]+|\\.|\s+|.", re.S)
_TEXT_TOK = re.compile(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*|\s+|.", re.S)
_FN_ITEM = re.compile(r"\s*(\S)(?:@(-|\d+(?:\+\d+)*))?")


def _ann_value(text: str) -> list[int] | None:
    return None if text == "-" else [int(t) for t in text.split("+")]


def strip_annotations(src: str):
    """Annotated line -> (clean source, {clean position: components}, {clean position: letters}).
    A binomial coefficient has two brackets and one command: ``\\binom@L@R{n@..}{k@..}`` - the
    second annotation (the closing bracket) is kept under ``("close", position)``."""
    out: list[str] = []
    length = 0
    last_tok = ""
    ann: dict[int | tuple, list[int] | None] = {}
    letters: dict[int, list[tuple[str, list[int] | None]]] = {}
    i, math = 0, False
    last: int | None = None

    def emit(tok: str) -> None:
        nonlocal length
        out.append(tok)
        length += len(tok)

    while i < len(src):
        ch = src[i]
        if ch == "@":
            m = _ANN.match(src, i)
            if not m or last is None:
                raise ParseError("stray @ (expected @number, @n+m or @- right after a symbol)", i)
            if last in ann:
                if last_tok != "\\binom" or ("close", last) in ann:
                    raise ParseError("two annotations on one symbol", i)
                ann[("close", last)] = _ann_value(m.group(1))
            else:
                ann[last] = _ann_value(m.group(1))
            i = m.end()
            continue
        if ch == "$":
            math = not math
            emit("$")
            last = None
            i += 1
            continue
        if math and src.startswith(r"\fn{", i):
            j = src.find("}", i)
            if j < 0:
                raise ParseError(r"unclosed \fn{", i)
            items = [(m.group(1), None if m.group(2) is None else _ann_value(m.group(2)))
                     for m in _FN_ITEM.finditer(src[i + 4: j]) if m.group(1)]
            name = "".join(ch for ch, _ in items)
            cmd = mp._FN_TEXT.get(name) or (r"\mathrm{const}" if name == "const" else None)
            if cmd is None:
                raise ParseError(f"\\fn{{{name}}}: not a known function name", i)
            last = length
            emit(cmd + " ")
            union: list[int] = []
            for _, c in items:
                for k in (c or []):
                    if k not in union:
                        union.append(k)
            whole = bool(union) and all(c for _, c in items)
            ann[last] = union if whole else None
            letters[last] = [(ch, c if c is not None else None) for ch, c in items]
            i = j + 1
            continue
        m = (_MATH_TOK if math else _TEXT_TOK).match(src, i)
        tok = m.group(0)
        if not tok.isspace():
            last = length
            last_tok = tok
        emit(tok)
        i = m.end()
    if math:
        raise ParseError("formula opened with $ is not closed", len(src))
    return "".join(out), ann, letters


@dataclass
class Leaf:
    label: str  # glyph label, "fn:sin", or "word"
    comps: list[int] | None  # None: marked unusable; []: annotation missing
    level: int = 0  # 0 main line, 1+ index size
    role: str = "main"  # main | sup | sub | num | den | lim_lo | lim_hi | index | radicand | case | text
    text: str = ""  # the word, for label "word"
    letters: list = field(default_factory=list)  # letters of a function name: (char, comps)
    tall: bool = False
    path: tuple = ()  # ids of the enclosing structures, outermost first (for statistics)
    pos: int = 0


class _Walker:
    def __init__(self, ann, letters):
        self.ann = dict(ann)
        self.letters = letters
        self.used: set[int] = set()
        self.out: list[Leaf] = []
        self.uid = 0

    def take(self, pos: int):
        if pos in self.ann:
            self.used.add(pos)
            return self.ann[pos]
        return []

    def leaf(self, label, pos, level, role, path, **kw):
        self.out.append(Leaf(label, self.take(pos), level, role, path=path, pos=pos, **kw))

    def new_id(self, kind: str) -> str:
        self.uid += 1
        return f"{kind}{self.uid}"

    def node(self, n, off: int, level: int, role: str, path: tuple) -> None:
        if isinstance(n, mp.Sym):
            self.leaf(n.label, off + n.pos, level, role, path, tall=n.tall)
        elif isinstance(n, mp.Fn):
            p = off + n.pos
            self.leaf("fn:" + n.name, p, level, role, path, letters=self.letters.get(p, []))
        elif isinstance(n, mp.Text):
            self.out.append(Leaf("word", self.take(off + n.pos), level, role, n.text.strip(), path=path, pos=off + n.pos))
        elif isinstance(n, mp.Space):
            pass
        elif isinstance(n, mp.Row):
            for c in n.items:
                self.node(c, off, level, role, path)
        elif isinstance(n, mp.Script):
            sid = self.new_id("script")
            if n.base is not None:
                self.node(n.base, off, level, role, path + (sid + ":base",))
            for q in n.prime_pos:
                self.leaf("prime", off + q, level, "prime", path + (sid + ":prime",))
            if n.sub is not None:
                self.node(n.sub, off, level + 1, "sub", path + (sid + ":sub",))
            if n.sup is not None:
                self.node(n.sup, off, level + 1, "sup", path + (sid + ":sup",))
        elif isinstance(n, mp.Frac):
            fid = self.new_id("frac")
            self.leaf("fracbar", off + n.pos, level, role, path + (fid + ":bar",))
            self.node(n.num, off, level, "num", path + (fid + ":num",))
            self.node(n.den, off, level, "den", path + (fid + ":den",))
        elif isinstance(n, mp.Binom):
            # two tall brackets around two rows, one over the other (no bar)
            bid = self.new_id("binom")
            self.leaf("lparen", off + n.pos, level, role, path + (bid + ":left",), tall=True)
            self.out.append(Leaf("rparen", self.take(("close", off + n.pos)), level, role, tall=True,
                                 path=path + (bid + ":right",), pos=off + n.pos))
            self.node(n.top, off, level, "num", path + (bid + ":num",))
            self.node(n.bottom, off, level, "den", path + (bid + ":den",))
        elif isinstance(n, mp.Sqrt):
            rid = self.new_id("sqrt")
            self.leaf("radical", off + n.pos, level, role, path + (rid + ":sign",))
            if n.index is not None:
                self.node(n.index, off, level + 1, "index", path + (rid + ":index",))
            self.node(n.body, off, level, "radicand", path + (rid + ":body",))
        elif isinstance(n, mp.BigOp):
            bid = self.new_id("op")
            self.leaf(n.label, off + n.pos, level, role, path + (bid + ":op",))
            if n.sub is not None:
                self.node(n.sub, off, level + 1, "lim_lo", path + (bid + ":lo",))
            if n.sup is not None:
                self.node(n.sup, off, level + 1, "lim_hi", path + (bid + ":hi",))
        elif isinstance(n, mp.Delim):
            did = self.new_id("delim")
            if n.left:
                self.leaf(n.left, off + n.lpos, level, role, path + (did + ":left",))
            self.node(n.body, off, level, role, path + (did + ":body",))
            if n.right:
                self.leaf(n.right, off + n.rpos, level, role, path + (did + ":right",))
        elif isinstance(n, mp.Accent):
            aid = self.new_id("accent")
            self.leaf(n.kind, off + n.pos, level, role, path + (aid + ":mark",))
            self.node(n.body, off, level, role, path + (aid + ":body",))
        elif isinstance(n, mp.Cases):
            cid = self.new_id("cases")
            self.leaf("casesbrace", off + n.pos, level, role, path + (cid + ":brace",))
            for i, r in enumerate(n.rows):
                for j, c in enumerate(r):
                    self.node(c, off, level, "case", path + (f"{cid}:r{i}c{j}",))
        else:  # pragma: no cover
            raise TypeError(type(n))

    def segs(self, segs: list, path: tuple = ()) -> None:
        for s in segs:
            if isinstance(s, MathSeg):
                self.node(s.tree, s.pos, 0, "main", path)
            elif isinstance(s, UnderlineSeg):
                self.segs(s.body, path + ("underline",))
            elif isinstance(s, TextSeg):
                for m in _TEXT_TOK.finditer(s.text):
                    tok = m.group(0)
                    if tok.isspace():
                        continue
                    p = s.pos + m.start()
                    if len(tok) > 1 or tok.isalpha():
                        self.out.append(Leaf("word", self.take(p), 0, "text", tok, path=path, pos=p))
                    else:
                        self.leaf(TEXT_INPUT.get(tok, tok), p, 0, "text", path)


def parse_annotated(src: str) -> tuple[str, list[Leaf]]:
    """Annotated line -> (clean transcription, leaves in reading order)."""
    clean, ann, letters = strip_annotations(src)
    inl = parse_inline(clean)
    w = _Walker(ann, letters)
    w.segs(inl.segs)
    stray = sorted((k if isinstance(k, int) else k[1]) for k in set(ann) - w.used)
    if stray:
        raise ParseError(f"annotation not attached to a symbol (near {clean[max(0, stray[0] - 6): stray[0] + 6]!r})",
                         stray[0])
    return clean, w.out


@dataclass
class LineAlign:
    line: int  # index of the prepared line (L<k>)
    src: str
    clean: str
    leaves: list[Leaf]
    file_line: int


@dataclass
class PageAlign:
    name: str
    lines: list[LineAlign]
    junk: set[int]
    errors: list[str]
    contaminated: set[int] = field(default_factory=set)  # assigned blobs that also hold ink of another symbol


def load_alignment(path: str | Path) -> PageAlign:
    """Read ``harvest/<page>.txt``:  ``L3: annotated transcription``,  ``J: 12 13`` (junk components),
    ``X: 40`` (blobs that are assigned to a symbol but also contain ink of another one)."""
    path = Path(path)
    lines: list[LineAlign] = []
    junk: set[int] = set()
    contaminated: set[int] = set()
    errors: list[str] = []
    for no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"([JX])\s*:\s*(.*)$", s)
        if m:
            target = junk if m.group(1) == "J" else contaminated
            for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", m.group(2)):
                target.update(range(int(a), int(b or a) + 1))
            continue
        m = re.match(r"L(\d+)\s*:\s*(.*)$", s)
        if not m:
            errors.append(f"{path.name}:{no}: expected 'L<n>: ...', 'J: ...' or 'X: ...'")
            continue
        try:
            clean, leaves = parse_annotated(m.group(2))
        except ParseError as e:
            errors.append(f"{path.name}:{no}: {e.message} (column {e.pos + 1})")
            continue
        lines.append(LineAlign(int(m.group(1)), m.group(2), clean, leaves, no))
    return PageAlign(path.stem, lines, junk, errors, contaminated)
