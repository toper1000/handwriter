"""Where does the look of the ink change?  One written word shown after every stage of the pipeline.

usage: python -m tools.stage_check <word name, e.g. W1/L1/5> [--blank blank-2] [--zoom 3]
       -> out/debug/stages_<name>.png

Rows, all at the same scale (photo pixels of the blank page x zoom):
  0  the word in its own photo (untouched)
  1  its extracted ink put onto the blank photo with nothing else done (no softening, own colour)
  2  the same with the renderer's softening, gain and colour
  3  the library glyph (levelled, restored) placed without any variation
  4  the library glyph sheared upright and back (what word assembly does to every piece)
  5  ... and stamped with the renderer's variation (rotation, lean, size)
If row 1 already looks unlike row 0 the extraction is at fault; if row 3 differs from row 2 the
library build is; and so on.  The numbers printed are the same measurements for every row.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.harvest import find_photo, prepare  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from handwriter.ink import PPC, InkColour, PageRaster  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import BLUE_TRIM, INK_GAIN, SOFTEN, page_geometry  # noqa: E402
from handwriter.preview import font, lib_colour  # noqa: E402
from handwriter.render import Variation, _stamp, composite  # noqa: E402
from handwriter.wordcut import SLANT, upright  # noqa: E402


def roughness(a: np.ndarray) -> tuple[float, float, float]:
    """(variation of the ink amount along the stroke cores, raggedness of the outline, stroke width px).

    Core variation: coefficient of variation of the amount on the ridge of the strokes.  Raggedness:
    how much longer the outline is than the outline of the same shape smoothed over a pen width."""
    ink = a > 0.3
    if ink.sum() < 100:
        return 0.0, 0.0, 0.0
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6) & (dist > 2.0)
    core = a[ridge]
    width = 2.0 * float(np.median(dist[ridge])) if ridge.any() else 0.0
    cv_core = float(core.std() / max(core.mean(), 1e-6)) if core.size else 0.0

    def perimeter(mask: np.ndarray) -> float:
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return float(sum(cv2.arcLength(c, True) for c in cs))
    k = max(3, int(width) | 1)
    smooth = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 0.5 * k) > 0.5
    return cv_core, perimeter(ink) / max(perimeter(smooth), 1e-6), width


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]

    def opt(name: str, default, cast=str):
        if name in args:
            i = args.index(name)
            v = cast(args[i + 1])
            del args[i:i + 2]
            return v
        return default
    blank = opt("--blank", "blank-2")
    zoom = opt("--zoom", 3.0, float)
    origin = args[0]
    lib = Library.load(places.current().library)
    g = next(g for gs in lib.words.values() for g in gs if g.origin == origin)
    page = origin.split("/")[0]
    prep = prepare(page)
    # the word's raw ink, as extracted
    x0 = int(round((g.meta["u"] - prep.u0) * prep.ppc - 0.5)) - g.ox
    y0 = int(round((g.meta["v"] - prep.v0) * prep.ppc - 0.5)) - (g.oy - g.asc)
    h, w = g.a.shape
    support = cv2.dilate((np.abs(g.a) > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    raw = np.where(support, prep.amount[y0:y0 + h, x0:x0 + w], 0.0).astype(np.float32)
    factor = float(g.meta.get("peak", 1.75)) / max(float(np.percentile(raw[raw > 0.3], 90)), 1e-6)

    bpath = find_photo(blank)
    photo = load_photo(bpath)
    geom = page_geometry(bpath, photo)
    u_at, v_at = geom.text_left + 3.0, float(geom.first_base + 6)  # where the word is put on the blank page
    bounds = (np.floor(u_at) - 2, v_at - 4, np.floor(u_at) + 10, v_at + 3)
    W, H = int((bounds[2] - bounds[0]) * PPC), int((bounds[3] - bounds[1]) * PPC)
    X = (u_at - bounds[0]) * PPC
    Y = (v_at - bounds[1]) * PPC
    own = InkColour.from_json(lib.colour["pages"][page])
    mean = lib_colour(lib)
    mean = InkColour(mean.grid, mean.dens * np.array([1.0, 1.0, BLUE_TRIM], np.float32))
    rng = np.random.default_rng(3)
    var = Variation()

    def canvas_of(a: np.ndarray, ox: float, oy: float, vary: bool = False) -> PageRaster:
        c = np.zeros((H, W), np.float32)
        if vary:
            _stamp(c, a, ox, oy, X, Y, 1.02, 1.0, 0.03, float(np.radians(1.2)), 1.0)
        else:
            _stamp(c, a, ox, oy, X, Y, 1.0, 1.0, 0.0, 0.0, 1.0)
        return PageRaster(c, float(bounds[0]), float(bounds[1]), PPC)

    up, shift = upright(g)
    M = np.float32([[1, -SLANT, SLANT * g.oy], [0, 1, 0]])
    back = cv2.warpAffine(up, M, (up.shape[1] + int(SLANT * up.shape[0]) + 2, up.shape[0]), flags=cv2.INTER_CUBIC,
                          borderValue=0)
    bx = np.where((back > 0.3).any(0))[0]
    rows = [
        ("1 extracted ink, nothing else (own colour, no softening)", canvas_of(raw, g.ox, g.oy), own, 0.0, 1.0),
        ("2 extracted ink with the renderer's softening, gain, colour", canvas_of(raw * factor, g.ox, g.oy), mean, SOFTEN, INK_GAIN),
        ("3 library glyph, no variation", canvas_of(g.a, g.ox, g.oy), mean, SOFTEN, INK_GAIN),
        ("4 library glyph sheared upright and back", canvas_of(back, float(bx.min()) if len(bx) else 0.0, g.oy), mean, SOFTEN, INK_GAIN),
        ("5 ... and stamped with variation", canvas_of(back, float(bx.min()) if len(bx) else 0.0, g.oy, vary=True), mean, SOFTEN, INK_GAIN),
    ]
    del rng, var
    # the crop of the blank photo that holds the word
    px, py = geom.grid.to_px(np.array([u_at - 0.6, u_at + w / PPC + 0.6]), np.array([v_at - g.asc / PPC - 0.5, v_at + g.desc / PPC + 0.5]))
    cx0, cx1 = int(px.min()), int(px.max())
    cy0, cy1 = int(py.min()), int(py.max())
    cell = float(np.hypot(*np.subtract(geom.grid.to_px(u_at + 1, v_at), geom.grid.to_px(u_at, v_at))))
    tiles = []
    # row 0: the word in its own photo, scaled to the same cell size
    spath = find_photo(page)
    sphoto = load_photo(spath)
    sgeom = page_geometry(spath, sphoto)
    us, vs = g.meta["u"], g.meta["v"]
    qx, qy = sgeom.grid.to_px(np.array([us - 0.6, us + g.w / PPC + 0.6]),
                              np.array([vs - 0.5, vs + (g.asc + g.desc) / PPC + 0.5]))
    scell = float(np.hypot(*np.subtract(sgeom.grid.to_px(us + 1, vs), sgeom.grid.to_px(us, vs))))
    src8 = (np.clip(sphoto.rgb, 0, 1) * 255 + 0.5).astype(np.uint8) if sphoto.rgb.dtype != np.uint8 else sphoto.rgb
    crop0 = Image.fromarray(src8[int(qy.min()):int(qy.max()), int(qx.min()):int(qx.max())])
    k0 = zoom * cell / scell
    tiles.append(("0 the word in its own photo", crop0.resize((int(crop0.width * k0), int(crop0.height * k0)), Image.LANCZOS)))
    print(f"{g.text} [{origin}]  cell: {scell:.1f} px in its photo, {cell:.1f} px on {blank}")
    print(f"{'row':60s} core-variation  outline-raggedness  stroke-width(px at 128/cell)")
    for title, canvas, colour, soften, gain in rows:
        canvas.data *= gain
        out8 = composite(photo.rgb, geom.grid, canvas, colour, soften)
        crop = Image.fromarray(out8[cy0:cy1, cx0:cx1])
        tiles.append((title, crop.resize((int(crop.width * zoom), int(crop.height * zoom)), Image.LANCZOS)))
        cvc, rag, wd = roughness(canvas.data / max(gain, 1e-6))
        print(f"{title:60s} {cvc:8.3f} {rag:14.3f} {wd:14.1f}")
    f = font(15)
    Wd = max(t.width for _, t in tiles)
    sheet = Image.new("RGB", (Wd, sum(t.height + 24 for _, t in tiles)), (255, 255, 255))
    y = 0
    d = ImageDraw.Draw(sheet)
    for title, t in tiles:
        d.text((4, y + 3), title, fill=(0, 0, 0), font=f)
        sheet.paste(t, (0, y + 24))
        y += t.height + 24
    out = ROOT / "out" / "debug" / ("stages_" + origin.replace("/", "_") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
