"""Look at a part of a prepared page in page coordinates (cells), blobs outlined and numbered.

usage: python tools/study/rcrop.py <page> u0 v0 u1 v1 [--scale 3] [--out file.png]

Left: the rectified photo; right: the ink with every blob in its own colour and its number.
Ticks every 0.25 cell, labels every 0.5 — for reading off the coordinates of a hand cut
(harvest/cuts.txt) or the numbers of blobs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.harvest import prepare  # noqa: E402
from handwriter.preview import font  # noqa: E402

PALETTE = [(214, 39, 40), (31, 119, 180), (44, 160, 44), (148, 0, 211), (255, 127, 14), (0, 139, 139),
           (140, 86, 75), (227, 26, 150), (90, 90, 255), (120, 150, 0), (200, 100, 0), (0, 110, 60)]


def main() -> None:
    args = sys.argv[1:]
    scale = float(args[args.index("--scale") + 1]) if "--scale" in args else 3.0
    out = Path(args[args.index("--out") + 1]) if "--out" in args else ROOT / "out" / "debug" / "rcrop.png"
    page = args[0]
    u0, v0, u1, v1 = (float(a) for a in args[1:5])
    prep = prepare(page)
    ppc = prep.ppc
    H, W = prep.amount.shape
    x0, x1 = int(np.clip((u0 - prep.u0) * ppc, 0, W - 1)), int(np.clip((u1 - prep.u0) * ppc, 1, W))
    y0, y1 = int(np.clip((v0 - prep.v0) * ppc, 0, H - 1)), int(np.clip((v1 - prep.v0) * ppc, 1, H))
    rgb = prep.rgb[y0:y1, x0:x1]
    lab = prep.labels[y0:y1, x0:x1]
    a = prep.amount[y0:y1, x0:x1]
    strength = np.clip(a / 1.1, 0, 1)[..., None]
    lut = np.zeros((int(prep.labels.max()) + 1, 3), np.float32)
    for i in np.unique(lab):
        if i:
            lut[i] = PALETTE[int(i) % len(PALETTE)]
    ink = (255 * (1 - strength) + lut[lab] * strength)
    ink[lab == 0] = 255
    size = (int((x1 - x0) * scale * 80 / ppc), int((y1 - y0) * scale * 80 / ppc))
    left = Image.fromarray(rgb).resize(size, Image.LANCZOS)
    right = Image.fromarray(ink.astype(np.uint8)).resize(size, Image.LANCZOS)
    m = 34
    img = Image.new("RGB", (2 * size[0] + 3 * m, size[1] + 2 * m), (255, 255, 255))
    img.paste(left, (m, m))
    img.paste(right, (2 * m + size[0], m))
    d = ImageDraw.Draw(img)
    f = font(13)
    k = size[0] / (x1 - x0)
    for ox in (m, 2 * m + size[0]):
        u = np.ceil((prep.u0 + x0 / ppc) * 4) / 4
        while u <= prep.u0 + x1 / ppc:
            X = ox + ((u - prep.u0) * ppc - x0) * k
            major = abs(u * 2 - round(u * 2)) < 1e-6
            d.line([(X, m - (8 if major else 4)), (X, m)], fill=(0, 0, 0))
            if major:
                d.text((X - 10, 2), f"{u:.1f}", fill=(0, 0, 0), font=f)
            u += 0.25
        v = np.ceil((prep.v0 + y0 / ppc) * 4) / 4
        while v <= prep.v0 + y1 / ppc:
            Y = m + ((v - prep.v0) * ppc - y0) * k
            major = abs(v * 2 - round(v * 2)) < 1e-6
            d.line([(ox - (8 if major else 4), Y), (ox, Y)], fill=(0, 0, 0))
            if major and ox == m:
                d.text((0, Y - 7), f"{v:.1f}", fill=(0, 0, 0), font=f)
            v += 0.25
    for i in np.unique(lab):
        if not i:
            continue
        ys, xs = np.nonzero(lab == i)
        X = 2 * m + size[0] + xs.mean() * k
        Y = m + ys.min() * k - 14
        d.text((X - 8, max(m, Y)), str(int(i)), fill=tuple(int(c * 0.7) for c in PALETTE[int(i) % len(PALETTE)]), font=f)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(out, img.size)


if __name__ == "__main__":
    main()
