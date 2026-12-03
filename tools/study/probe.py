"""Print pixel values / densities along a short vertical or horizontal cut of a photo.

usage: probe.py <image> <x> <y0> <y1>  [v]     vertical cut at column x (averaged over 9 columns)
       probe.py <image> <y> <x0> <x1>  h       horizontal cut at row y
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.imageio import load_photo, srgb_to_linear  # noqa: E402
from tools.study.crop import find  # noqa: E402


def main() -> None:
    name = sys.argv[1]
    a, b0, b1 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else "v"
    half = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    photo = load_photo(find(name))
    rgb = photo.rgb
    if mode == "v":
        seg = rgb[b0:b1, a - half:a + half + 1].mean(1)
    else:
        seg = rgb[a - half:a + half + 1, b0:b1].mean(0)
    lin = srgb_to_linear(seg)
    paper = np.percentile(lin, 90, axis=0)
    dens = -np.log10(np.clip(lin / paper, 1e-4, 10))
    np.set_printoptions(linewidth=250, precision=2, suppress=True)
    print("paper (linear, p90):", paper.round(3), " sRGB8:", (np.percentile(seg, 90, axis=0) * 255).round(0))
    print("pos   R   G   B (sRGB 8-bit) | density R G B")
    for i in range(len(seg)):
        s = (seg[i] * 255).round(0).astype(int)
        print(f"{b0 + i:5d} {s[0]:3d} {s[1]:3d} {s[2]:3d} | {dens[i, 0]:.3f} {dens[i, 1]:.3f} {dens[i, 2]:.3f}")


if __name__ == "__main__":
    main()
