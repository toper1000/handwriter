"""A place where two rows of a template page touch, very large, with a fine grid: to read the
centre lines of the strokes off it (``stroke`` lines of ``harvest/cuts.txt``) and to check them.

usage: python -m tools.seam_zoom PAGE u v [--half 0.45] [--px 1600] [--photo] [--stroke "u v u v ..."]...
       -> out/sheets/zoom_<page>_<u>_<v>.png

The picture shows the ink of the raster the blobs of the page are made on (for a page that was
aligned before 2026-11-26 that is the old raster, up to 0.04 cell beside the true one: lines have to
be read off HERE, not off the photo), a grid every 0.05 cell (numbers every 0.1), the hand cuts
(green), every ``stroke`` line as it stands in the file (thin, points ringed, the first point
ringed twice) and as it is used (thick: moved onto the middle of the ink where the stroke runs
alone; dotted: the width that was measured).  ``--photo``: the photo instead of the ink (to tell
which stroke is which; positions on it are those of the true raster).  ``--stroke``: a line to
try before it is written into the file.

A line is right when the thick line runs in the middle of its stroke on both sides of the place
and through the place where the stroke must have gone.  Then:  python -m tools.reprep PAGE,
python -m tools.seam_audit PAGE, and the close-ups show each row's ink alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import harvest as H  # noqa: E402
from handwriter.preview import font  # noqa: E402

COLOURS = [(0, 60, 220), (200, 0, 0), (150, 0, 180), (0, 140, 140), (120, 90, 0)]


def layer_of(page: str):
    """The ink layer the blobs of the page are made on."""
    tag = "layer0" if H.is_legacy(page) else "layer"
    if not (H.CACHE / f"{page}.{tag}.npz").exists():
        raise SystemExit(f"{page}: no cached ink layer ({tag}); prepare the page first (python -m tools.harvest_cli prep {page})")
    if H.is_legacy(page):
        from handwriter.grid import legacy_maps
        with legacy_maps():
            return H._extract(page, None, None, True, tag=tag)
    return H._extract(page, None, None, True, tag=tag)


def zoom(page: str, u: float, v: float, half: float, px: int, photo: bool, extra: list[list[float]]) -> Image.Image:
    layer = layer_of(page)
    rast = layer.amount
    ppc = rast.ppc
    u0, u1, v0, v1 = u - half, u + half, v - half, v + half
    x0, x1 = int(round((u0 - rast.u0) * ppc)), int(round((u1 - rast.u0) * ppc))
    y0, y1 = int(round((v0 - rast.v0) * ppc)), int(round((v1 - rast.v0) * ppc))
    size = (int((x1 - x0) * px / ppc), int((y1 - y0) * px / ppc))
    if photo:
        im = Image.fromarray(H.prepare(page).rgb[y0:y1, x0:x1]).resize(size, Image.BICUBIC)
    else:
        a = np.clip(rast.data[y0:y1, x0:x1] / 1.1, 0, 1)
        im = Image.fromarray((255 - 150 * a).astype(np.uint8)).convert("RGB").resize(size, Image.BICUBIC)
    d = ImageDraw.Draw(im)
    f = font(15)

    def X(uu: float) -> float:
        return (uu - rast.u0 - x0 / ppc) * px

    def Y(vv: float) -> float:
        return (vv - rast.v0 - y0 / ppc) * px

    for lo, hi, vertical in ((u0, u1, True), (v0, v1, False)):
        t = np.ceil(lo * 20 - 1e-9) / 20
        while t < hi:
            major = abs(t * 10 - round(t * 10)) < 1e-6
            colour = (255, 90, 0) if major else (255, 190, 120)
            if vertical:
                d.line([(X(t), 0), (X(t), size[1])], fill=colour, width=1)
                if major:
                    d.text((X(t) + 3, 2), f"{t:.1f}", fill=(200, 40, 0), font=f)
            else:
                d.line([(0, Y(t)), (size[0], Y(t))], fill=colour, width=1)
                if major:
                    d.text((2, Y(t) + 2), f"{t:.1f}", fill=(200, 40, 0), font=f)
            t += 0.05
    for c in H.hand_cuts().get(page, []):
        d.line([(X(c[0]), Y(c[1])), (X(c[2]), Y(c[3]))], fill=(0, 150, 0), width=2)
    lines = [(pts, r) for pts, r, _ in H.hand_strokes().get(page, [])]
    lines += [([(n[i], n[i + 1]) for i in range(0, len(n) - len(n) % 2, 2)], n[-1] if len(n) % 2 else None) for n in extra]
    for k, (pts, r) in enumerate(lines):
        colour = COLOURS[k % len(COLOURS)]
        xy = [(X(a_), Y(b_)) for a_, b_ in pts]
        d.line(xy, fill=colour, width=1)
        for q in xy:
            d.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], outline=colour)
        d.ellipse([xy[0][0] - 8, xy[0][1] - 8, xy[0][0] + 8, xy[0][1] + 8], outline=colour, width=2)
        raw = np.array([((a_ - rast.u0) * ppc, (b_ - rast.v0) * ppc) for a_, b_ in pts], np.float64)
        x, y, halfw = H._trace(raw, layer.body, None if r is None else r * ppc, ppc)
        d.line([(X(rast.u0 + a_ / ppc), Y(rast.v0 + b_ / ppc)) for a_, b_ in zip(x, y)], fill=colour, width=3)
        dx, dy = np.gradient(x), np.gradient(y)
        nn = np.maximum(np.hypot(dx, dy), 1e-6)
        for sgn in (-1, 1):
            ex, ey = x + sgn * halfw * (-dy / nn), y + sgn * halfw * (dx / nn)
            for a_, b_ in list(zip(ex, ey))[::2]:
                qx, qy = X(rast.u0 + a_ / ppc), Y(rast.v0 + b_ / ppc)
                d.rectangle([qx, qy, qx + 1, qy + 1], fill=colour)
    return im


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    extra = []
    while "--stroke" in args:
        i = args.index("--stroke")
        extra.append([float(t) for t in args[i + 1].split()])
        del args[i:i + 2]
    half, px = 0.45, 1600
    if "--half" in args:
        i = args.index("--half")
        half = float(args[i + 1])
        del args[i:i + 2]
    if "--px" in args:
        i = args.index("--px")
        px = int(args[i + 1])
        del args[i:i + 2]
    photo = "--photo" in args
    if photo:
        args.remove("--photo")
    if len(args) != 3:
        raise SystemExit(__doc__)
    page, u, v = args[0], float(args[1]), float(args[2])
    im = zoom(page, u, v, half, px, photo, extra)
    out = ROOT / "out" / "sheets" / f"zoom_{page}_{u:.2f}_{v:.2f}{'_photo' if photo else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(f"{out.relative_to(ROOT)} {im.size}")


if __name__ == "__main__":
    main()
