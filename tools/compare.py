"""Real page next to a render of the same text: full pages and matching line crops.

usage: python -m tools.compare <sample> <render.jpg> [--lines N]
Writes out/compare/<sample>_pages.jpg and out/compare/<sample>_lines_NN.png
(both pages are flattened with their own grid, so one cell has the same size in both).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter.harvest import find_photo  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from handwriter.ink import rectify  # noqa: E402
from handwriter.pipeline import page_geometry  # noqa: E402
from handwriter.preview import font  # noqa: E402

OUT = ROOT / "out" / "compare"
PPCV = 72  # px per cell in the comparison images (close to the photos' own scale)


def flat(path: Path, ppc: int = PPCV):
    photo = load_photo(path)
    geom = page_geometry(path if "renders" not in str(path) else path, photo)
    b = (np.floor(geom.left), np.floor(geom.top), np.ceil(geom.right), np.ceil(geom.bottom))
    img = rectify(photo.rgb, geom.grid, b, ppc=ppc, interp=cv2.INTER_AREA).data
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), geom, b


def main() -> None:
    sample = sys.argv[1]
    render = Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    a, ga, ba = flat(find_photo(sample))
    # the render shares the geometry of the blank photo it was made from: reuse that analysis
    src = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "blank-1"
    photo = load_photo(render)
    gb = page_geometry(find_photo(src))
    bb = (np.floor(gb.left), np.floor(gb.top), np.ceil(gb.right), np.ceil(gb.bottom))
    b = (np.clip(rectify(photo.rgb, gb.grid, bb, ppc=PPCV, interp=cv2.INTER_AREA).data, 0, 1) * 255).astype(np.uint8)
    h = max(a.shape[0], b.shape[0])
    canvas = Image.new("RGB", (a.shape[1] + b.shape[1] + 30, h + 30), (255, 255, 255))
    canvas.paste(Image.fromarray(a), (0, 30))
    canvas.paste(Image.fromarray(b), (a.shape[1] + 30, 30))
    d = ImageDraw.Draw(canvas)
    d.text((10, 4), f"REAL: {sample}", fill=(0, 0, 0), font=font(20))
    d.text((a.shape[1] + 40, 4), f"RENDERED: {render.name}", fill=(0, 0, 0), font=font(20))
    scale = 1900 / canvas.width
    canvas.resize((1900, int(canvas.height * scale)), Image.LANCZOS).save(OUT / f"{sample}_pages.jpg", quality=90)
    # strips: same height in cells, real above rendered
    strip_h = int(6 * PPCV)
    n = 0
    for k in range(0, min(a.shape[0], b.shape[0]) - strip_h + 1, int(5.5 * PPCV)):
        w = min(a.shape[1], b.shape[1], int(25 * PPCV))
        sa = a[k:k + strip_h, :w]
        sb = b[k:k + strip_h, b.shape[1] - w - int(0.5 * PPCV): b.shape[1] - int(0.5 * PPCV)] if gb.fold == "right" else b[k:k + strip_h, :w]
        both = np.concatenate([sa, np.full((6, w, 3), 255, np.uint8), sb], 0)
        n += 1
        Image.fromarray(both).save(OUT / f"{sample}_lines_{n:02d}.png")
    print("written", OUT / f"{sample}_pages.jpg", "and", n, "strips")


if __name__ == "__main__":
    main()
