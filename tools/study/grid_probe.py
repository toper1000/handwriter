"""How well does the grid model sit on the printed lines of a photo?  An independent probe.

usage: python tools/study/grid_probe.py <photo name or path> [--every 2]

For points along the printed horizontal lines (v = integer) the photo is sampled along a short
vertical segment around the place where the model says the line is, and the centre of the dark
line is located there.  Printed: the offset of the real line from the model, in cells (positive =
the real line lies lower in the photo than the model says), as a map over the page.  Writing
placed with the model sits wrong by exactly this amount.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.grid import density  # noqa: E402
from handwriter.harvest import find_photo  # noqa: E402
from handwriter.imageio import load_photo, srgb_to_linear  # noqa: E402
from handwriter.pipeline import page_geometry  # noqa: E402


def probe(photo_rgb: np.ndarray, grid, us: np.ndarray, vs: np.ndarray, axis: str = "v") -> np.ndarray:
    """Offsets (cells) of the printed lines from the model at the points (us x vs); NaN where no line is seen.
    axis "v": horizontal lines (v integer, probed across), "u": vertical lines."""
    lin = srgb_to_linear(photo_rgb)
    dens, _ = density(np.ascontiguousarray(lin[..., 0]), 41)
    dens = cv2.GaussianBlur(dens, (0, 0), 1.0)
    h, w = dens.shape
    out = np.full((len(vs), len(us)), np.nan)
    ts = np.linspace(-0.42, 0.42, 43)  # cells across the line
    for j, v in enumerate(vs):
        for i, u in enumerate(us):
            if axis == "v":
                # average over a short stretch along the line, away from the crossing vertical lines
                uu = u + np.array([0.3, 0.4, 0.5, 0.6, 0.7])[:, None]
                px, py = grid.to_px(np.broadcast_to(uu, (5, len(ts))), np.broadcast_to(v + ts[None, :], (5, len(ts))))
            else:
                vv = v + np.array([0.3, 0.4, 0.5, 0.6, 0.7])[:, None]
                px, py = grid.to_px(np.broadcast_to(u + ts[None, :], (5, len(ts))), np.broadcast_to(vv, (5, len(ts))))
            if px.min() < 2 or py.min() < 2 or px.max() > w - 3 or py.max() > h - 3:
                continue
            prof = cv2.remap(dens, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR).mean(0)
            if prof.max() > 0.6:  # ink
                continue
            base = np.percentile(prof, 30)
            p = np.clip(prof - base, 0, None)
            k = int(np.argmax(p))
            if p[k] < 0.03 or k < 3 or k > len(ts) - 4:
                continue
            sel = slice(max(0, k - 6), min(len(ts), k + 7))
            out[j, i] = float((p[sel] * ts[sel]).sum() / p[sel].sum())
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    every = 2
    if "--every" in args:
        i = args.index("--every")
        every = int(args[i + 1])
        del args[i:i + 2]
    name = args[0]
    path = Path(name) if Path(name).exists() else find_photo(name)
    photo = load_photo(path)
    geom = page_geometry(path, photo)
    us = np.arange(np.ceil(geom.left) + 1, np.floor(geom.right) - 1, every)
    vs = np.arange(np.ceil(geom.top) + 1, np.floor(geom.bottom), every)
    for axis, label in (("v", "horizontal lines: offset down (cells)"), ("u", "vertical lines: offset right (cells)")):
        e = probe(photo.rgb, geom.grid, us, vs, axis)
        print(f"{path.name}: {label};  rms {np.sqrt(np.nanmean(e ** 2)):.3f}, worst {np.nanmax(np.abs(e)):.3f}, "
              f"seen at {np.isfinite(e).mean() * 100:.0f} % of the points")
        print("      u: " + " ".join(f"{int(u):5d}" for u in us))
        for j, v in enumerate(vs):
            print(f"v {int(v):3d}:  " + " ".join("    ." if not np.isfinite(x) else f"{x:+5.2f}" for x in e[j]))


if __name__ == "__main__":
    main()
