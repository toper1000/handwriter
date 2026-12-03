"""From placed ink to a photograph.

1. ``draw_page``  — every placed glyph is drawn as ink *amount* into a flat page raster, with
   the structured variation of real writing: slow drift of baseline, size, slant and pen
   pressure along the line and down the page, plus a little independent noise per glyph.
2. ``composite``  — the raster is carried onto the photo through the grid mapping (so text
   follows perspective and the curl of the paper), softened to the photo's sharpness, turned
   into per-channel transmittance and multiplied into the photo in linear light.  Shadows,
   uneven light and paper texture therefore run through the strokes, and pixels away from
   ink are not touched at all.
3. ``save_like``  — the result is encoded once, at the source size, with the source's JPEG
   quantisation tables, chroma subsampling, EXIF and colour profile.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .compose import PageLayout
from .grid import _STEP, Grid, upsample_field
from .imageio import Photo, linear_to_srgb, srgb_to_linear
from .ink import PPC, InkColour, PageRaster


@dataclass
class Variation:
    """Amounts of variation (standard deviations).  Defaults are small: real glyph instances
    already differ from each other and keep their own height above the baseline."""

    rot_deg: float = 0.9
    shear: float = 0.022
    scale: float = 0.018
    dy: float = 0.012  # cells
    word_dy: float = 0.03  # cells: how far a whole word sits above or below the line of its row
    gain: float = 0.035
    line_wander: float = 0.04  # cells: slow baseline wander inside a line
    line_scale: float = 0.02
    line_shear: float = 0.018
    line_gain: float = 0.045
    page_gain: float = 0.04
    repeat_boost: float = 1.9  # an instance used again on the page is deformed more


class _Slow:
    """A smooth random function of x (sum of a few long waves)."""

    def __init__(self, rng: np.random.Generator, sd: float, length: float):
        k = 3
        self.a = rng.normal(0, sd * np.sqrt(2.0 / k), k)
        self.f = 2 * np.pi / (length * rng.uniform(0.6, 1.8, k))
        self.p = rng.uniform(0, 2 * np.pi, k)

    def __call__(self, x: float) -> float:
        return float(np.sum(self.a * np.sin(self.f * x + self.p)))


def _stamp(canvas: np.ndarray, a: np.ndarray, ox: float, oy: float, x: float, y: float, sx: float, sy: float,
           shear: float, rot: float, gain: float, warp=None) -> None:
    """Add glyph raster ``a`` to the canvas with its reference point (ox, oy) at (x, y).
    ``warp`` (a ``deform.Field``): the glyph is bent on its way - in the same single resampling."""
    h, w = a.shape
    c, s = np.cos(rot), np.sin(rot)
    # glyph -> page: scale, then lean (x shifts with height above the baseline), then rotate
    A = np.array([[c, -s], [s, c]]) @ np.array([[1.0, -shear], [0.0, 1.0]]) @ np.diag([sx, sy])
    m = 0.0 if warp is None else float(warp.reach)  # (a bent glyph needs a little more room)
    corners = np.array([[-m, -m], [w + m, -m], [-m, h + m], [w + m, h + m]], float) - [ox, oy]
    tc = corners @ A.T
    x0, y0 = np.floor(tc.min(0) + [x, y]).astype(int) - 1
    x1, y1 = np.ceil(tc.max(0) + [x, y]).astype(int) + 2
    pw, ph = int(x1 - x0), int(y1 - y0)
    if pw <= 0 or ph <= 0:
        return
    t = np.array([x - x0, y - y0]) - A @ np.array([ox, oy])
    M = np.hstack([A, t.reshape(2, 1)]).astype(np.float32)
    if warp is None:
        patch = cv2.warpAffine(a, M, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        # the same resampling, read through the field: page pixel -> point of the glyph as written
        # (X right of its reference point, rows below it) -> where that ink is in the stored glyph
        Ai = np.linalg.inv(A)
        px, py = np.meshgrid(np.arange(pw, dtype=np.float32) + np.float32(x0 - x),
                             np.arange(ph, dtype=np.float32) + np.float32(y0 - y))
        X, down = Ai[0, 0] * px + Ai[0, 1] * py, Ai[1, 0] * px + Ai[1, 1] * py
        Xs, hs = warp.source(X, -down)
        patch = cv2.remap(a, (Xs + ox).astype(np.float32), (oy - hs).astype(np.float32), cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    H, W = canvas.shape
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = patch[cy0 - y0: cy1 - y0, cx0 - x0: cx1 - x0]
    region = canvas[cy0:cy1, cx0:cx1]
    # ink adds up where strokes cross; the brightened rim of one stroke does not erase another
    np.add(region, sub * gain, out=region, where=(sub > 0) | (region <= 0.02))


def draw_page(layout: PageLayout, bounds: tuple[float, float, float, float], rng: np.random.Generator,
              ink_peak: float = 1.8, var: Variation | None = None, shapes=None) -> PageRaster:
    """Draw all lines of a page into an ink-amount raster covering ``bounds`` (u0, v0, u1, v1 in cells).
    ``shapes`` (a ``deform.PageDeform``, on request): every glyph is bent a little as it is written -
    with a generator of its own, so ``rng`` is used exactly as without it."""
    var = var or Variation()
    u0, v0, u1, v1 = bounds
    W, H = int(round((u1 - u0) * PPC)), int(round((v1 - v0) * PPC))
    canvas = np.zeros((H, W), np.float32)
    used: dict[int, int] = {}
    page_gain = _Slow(rng, var.page_gain, 14.0 * PPC)
    for li, line in enumerate(layout.lines):
        X0 = (line.u - u0) * PPC - 0.5
        Y0 = (line.v - v0) * PPC - 0.5
        wander = _Slow(rng, var.line_wander * PPC, 5.0 * PPC)
        size = _Slow(rng, var.line_scale, 7.0 * PPC)
        lean = _Slow(rng, var.line_shear, 6.0 * PPC)
        press = _Slow(rng, var.line_gain, 6.0 * PPC)
        line_rot = float(np.arctan(line.slope))
        for ink in line.box.inks:
            g = ink.g
            n = used.get(id(g.a), 0)
            used[id(g.a)] = n + 1
            boost = var.repeat_boost if n else 1.0
            x = X0 + ink.x
            jitter = var.word_dy if g.label == "word" else var.dy
            y = Y0 + ink.y + line.slope * ink.x + wander(ink.x) + float(rng.normal(0, jitter * PPC))
            long_stroke = g.w > 2.2 * PPC or (g.asc + g.desc) > 2.6 * PPC  # bars, tall brackets: gentler
            k = 0.35 if long_stroke else 1.0
            s = float(np.exp(size(ink.x) + rng.normal(0, var.scale * boost))) if not long_stroke else 1.0
            aspect = float(np.exp(rng.normal(0, 0.012 * boost * k)))
            sh = k * (lean(ink.x) + float(rng.normal(0, var.shear * boost)))
            rot = line_rot + k * float(np.radians(rng.normal(0, var.rot_deg * boost)))
            if ink.fixed:
                # a drawing is one piece: its axes lie on the printed lines, its strokes have been
                # drawn with their own unrest - it is not shaken, leant or resized as a letter is
                y = Y0 + ink.y + line.slope * ink.x
                s, aspect, sh, rot = 1.0, 1.0, 0.0, line_rot
            peak = g.meta.get("peak", 0) or ink_peak
            # pages are normalised when the library is built; what is left is the glyph's own
            # deviation, of which a part is natural (pen pressure) and is kept
            norm = float(np.clip((ink_peak / peak) ** 0.6, 0.8, 1.35)) if peak > 0.3 else 1.0
            gain = ink.gain * norm * float(np.exp(press(ink.x) + page_gain(Y0) + rng.normal(0, var.gain)))
            if shapes is None:
                _stamp(canvas, g.a, g.ox, g.oy, x, y, s * ink.sx * aspect, s * ink.sy / aspect, sh + ink.shear,
                       rot + ink.rot, gain)
                continue
            # Bent: writing - words, letters, digits, signs.  Not what was drawn or stretched to fit
            # something else (a drawing, an underline, a fraction bar, a bracket made taller, a long
            # stroke): those have to end where they end.
            warp = None
            if not (ink.fixed or ink.soft) and abs(ink.sx - ink.sy) < 1e-6 and (g.label == "word" or not long_stroke):
                warp = shapes.field(g.a.shape[1], g.asc, g.desc, g.ox, small=bool(g.level))
            _stamp(canvas, g.a, g.ox, g.oy, x, y, s * ink.sx * aspect, s * ink.sy / aspect, sh + ink.shear,
                   rot + ink.rot, gain, warp)
    return PageRaster(canvas, float(u0), float(v0), PPC)


def _density(amount: np.ndarray, colour: InkColour) -> np.ndarray:
    """Per-channel optical density of an ink amount; slightly negative amounts (the bright rim
    phone sharpening leaves around a stroke) brighten the paper a little."""
    d = colour(np.maximum(amount, 0.0))
    neg = np.minimum(amount, 0.0)
    if neg.min() < 0:
        slope = (colour.dens[1] - colour.dens[0]) / max(float(colour.grid[1] - colour.grid[0]), 1e-6)
        d = d + neg[..., None] * slope[None, None, :]
    return d


def composite(photo_rgb: np.ndarray, grid: Grid, canvas: PageRaster, colour: InkColour,
              soften: float = 0.0, debug: dict | None = None, under: PageRaster | None = None,
              tint: np.ndarray | None = None, camera=None) -> np.ndarray:
    """Composite the page raster onto the photo. Returns uint8 RGB; untouched pixels are bit-identical
    to ``photo_rgb`` (given as float 0..1 or uint8).

    ``under``: something that lies under the ink - writing seen through the paper
    (``showthrough.through``): an optical density on the same raster as ``canvas``, times
    ``tint`` per channel.  Without it nothing of this function runs differently.
    ``camera``: the camera filter (``camera.CameraFilter``) - the ink is put through what a
    phone does to a picture.  Without it nothing of this function runs differently either."""
    src8 = photo_rgb if photo_rgb.dtype == np.uint8 else np.clip(photo_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w = src8.shape[:2]
    ch, cw = canvas.data.shape
    # footprint of the canvas in the photo
    uu = np.linspace(canvas.u0, canvas.u0 + cw / PPC, 24)
    vv = np.linspace(canvas.v0, canvas.v0 + ch / PPC, 24)
    U, V = np.meshgrid(uu, vv)
    edge = np.zeros(U.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    px, py = grid.to_px(U[edge], V[edge])
    x0, x1 = int(max(0, np.floor(px.min()) - 4)), int(min(w, np.ceil(px.max()) + 4))
    y0, y1 = int(max(0, np.floor(py.min()) - 4)), int(min(h, np.ceil(py.max()) + 4))
    if x1 <= x0 or y1 <= y0:
        return src8.copy()
    # page coordinates of every photo pixel in the footprint: the fields are smooth and known on a
    # lattice; they are upsampled by a spline (never by cv2's cubic kernel, see grid.upsample_field)
    lat_x, lat_y = grid.U.lattice_xy()
    j0, j1 = max(0, y0 // _STEP - 3), min(len(lat_y), -(-y1 // _STEP) + 4)
    i0, i1 = max(0, x0 // _STEP - 3), min(len(lat_x), -(-x1 // _STEP) + 4)
    xs, ys = np.arange(x0, x1), np.arange(y0, y1)
    Uc = upsample_field(grid.U.coarse()[j0:j1, i0:i1], lat_x[i0:i1], lat_y[j0:j1], xs, ys)
    Vc = upsample_field(grid.V.coarse()[j0:j1, i0:i1], lat_x[i0:i1], lat_y[j0:j1], xs, ys)
    mapx = ((Uc - canvas.u0) * PPC - 0.5).astype(np.float32)
    mapy = ((Vc - canvas.v0) * PPC - 0.5).astype(np.float32)
    # local size of a photo pixel in raster pixels -> anti-alias filter, plus the requested softening
    step = float(np.median(np.hypot(np.diff(mapx[::16, ::16], axis=1), np.diff(mapy[::16, ::16], axis=1)))) / 16.0
    sigma = float(np.sqrt(max(0.0, (0.42 * step) ** 2 - 0.3 ** 2) + (soften * step) ** 2))
    data = cv2.GaussianBlur(canvas.data, (0, 0), sigma) if sigma > 0.25 else canvas.data
    amount = cv2.remap(data, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    touched = np.abs(amount) > 0.004
    shade = None
    if under is not None:
        if under.data.shape != canvas.data.shape or (under.u0, under.v0) != (canvas.u0, canvas.v0):
            raise ValueError("composite: what lies under the ink must be on the raster of the ink")
        soft = cv2.GaussianBlur(under.data, (0, 0), sigma) if sigma > 0.25 else under.data
        shade = cv2.remap(soft, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        touched = touched | (shade > 0.0015)
    if debug is not None:
        debug.update(amount=amount, box=(x0, y0, x1, y1), step=step, sigma=sigma)
    out = src8.copy()
    if not touched.any():
        return out
    region = src8[y0:y1, x0:x1].astype(np.float32) / 255.0
    lin = srgb_to_linear(region)
    if camera is not None:
        # the filter: the ink a little lighter, then sharpened and coloured as the phone does it
        T = np.power(10.0, -camera.gain * _density(amount, colour))
        if shade is not None:
            w = np.ones(3, np.float32) if tint is None else np.asarray(tint, np.float32)
            T = T * np.power(10.0, -shade[..., None] * w[None, None, :])
        pitch = float(np.mean(grid.pitch_px))
        res = np.clip(camera(region, linear_to_srgb(lin * T), pitch) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        r = camera.reach(pitch)
        near = cv2.dilate(touched.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        sub = out[y0:y1, x0:x1]
        sub[near] = res[near]
        return out
    T = np.power(10.0, -_density(amount, colour))
    if shade is not None:
        w = np.ones(3, np.float32) if tint is None else np.asarray(tint, np.float32)
        T = T * np.power(10.0, -shade[..., None] * w[None, None, :])
    res = np.clip(linear_to_srgb(lin * T) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    sub = out[y0:y1, x0:x1]
    sub[touched] = res[touched]
    return out


_INVERSE = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM, 5: Image.TRANSPOSE,
            6: Image.ROTATE_90, 7: Image.TRANSVERSE, 8: Image.ROTATE_270}


def save_like(photo: Photo, rgb8: np.ndarray, path: str | Path, quality: int = 95) -> Path:
    """Encode ``rgb8`` (upright) the way the source photo was encoded. Returns the path written:
    if the target is held open by another program (an image viewer), a numbered name is used."""
    import time

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        target = path if attempt < 3 else path.with_name(f"{path.stem}-{attempt - 2}{path.suffix}")
        try:
            _encode(photo, rgb8, target, quality)
            return target
        except OSError:
            time.sleep(0.6)
    _encode(photo, rgb8, path, quality)
    return path


def exif_with_thumbnail(exif: bytes, im: Image.Image) -> bytes:
    """The EXIF block of the source photo with its embedded small picture replaced by one of ``im``.

    A phone stores a small copy of the photo (512 x 384 or so) inside the EXIF block; file
    managers and phone galleries show THAT in their lists, and a viewer shows it for the first
    moment while the photo is decoded.  Copied over unchanged it is a picture of the empty page:
    the rendered pages looked blank everywhere but at full size.  If the block cannot be read
    the small picture is cut off (programs then make their own from the photo)."""
    import io
    import struct

    head = b"Exif\x00\x00" if exif[:6] == b"Exif\x00\x00" else b""
    t = bytearray(exif[len(head):])
    try:
        e = {b"II": "<", b"MM": ">"}[bytes(t[:2])]
        ifd0 = struct.unpack(e + "I", t[4:8])[0]
        n0 = struct.unpack(e + "H", t[ifd0:ifd0 + 2])[0]
        link = ifd0 + 2 + 12 * n0  # where IFD0 says where the next directory (the small picture's) is
        ifd1 = struct.unpack(e + "I", t[link:link + 4])[0]
        if ifd1 == 0:
            return exif  # no small picture in it
        n1 = struct.unpack(e + "H", t[ifd1:ifd1 + 2])[0]
        at: dict[int, int] = {}
        val: dict[int, int] = {}
        for j in range(n1):
            p = ifd1 + 2 + 12 * j
            tag, typ, cnt = struct.unpack(e + "HHI", t[p:p + 8])
            at[tag] = p + 8
            val[tag] = struct.unpack(e + ("H" if typ == 3 else "I"), t[p + 8:p + (10 if typ == 3 else 12)])[0]
        off, length = val[0x0201], val[0x0202]
        if not (0 < off and off + length <= len(t) and t[off:off + 2] == b"\xff\xd8"):
            raise ValueError("no JPEG where the directory says")
        with Image.open(io.BytesIO(bytes(t[off:off + length]))) as old:
            size = old.size
        small = im.convert("RGB").resize(size, Image.LANCZOS)
        last = off + length == len(t)
        # as many bytes as the phone gave its own (an EXIF block holds 64 KB at most)
        room = max(length, min(12000, 65533 - len(head) - off)) if last else length
        data = b""
        for q in (90, 85, 80, 72, 64, 55, 45, 35, 25):
            buf = io.BytesIO()
            small.save(buf, "JPEG", quality=q, subsampling=2)
            if buf.tell() <= room:
                data = buf.getvalue()
                break
        if not data:
            raise ValueError("no room for the small picture")
        if last:
            del t[off:]
            t += data
        else:
            t[off:off + length] = data + bytes(length - len(data))
        struct.pack_into(e + "I", t, at[0x0202], len(data))
        return head + bytes(t)
    except (KeyError, ValueError, struct.error, OSError):
        try:
            struct.pack_into(e + "I", t, link, 0)  # the block ends after its first directory
            return head + bytes(t)
        except (NameError, struct.error):
            return exif


def _encode(photo: Photo, rgb8: np.ndarray, path: Path, quality: int) -> None:
    im = Image.fromarray(rgb8)
    if photo.orientation in _INVERSE:
        im = im.transpose(_INVERSE[photo.orientation])  # back to the sensor orientation stored in the file
    kw: dict = {}
    if photo.exif:
        kw["exif"] = exif_with_thumbnail(photo.exif, im)
    if photo.icc:
        kw["icc_profile"] = photo.icc
    if path.suffix.lower() in (".jpg", ".jpeg"):
        if photo.qtables:
            kw["qtables"] = photo.qtables
            if photo.subsampling is not None and photo.subsampling >= 0:
                kw["subsampling"] = photo.subsampling
        else:
            kw["quality"] = quality
            kw["subsampling"] = 2
        im.save(path, "JPEG", **kw)
    else:
        im.save(path, **{k: v for k, v in kw.items() if k in ("exif", "icc_profile")})
