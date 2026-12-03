"""Dump the internal fields of the grid detector for one photo."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter import grid as G  # noqa: E402
from handwriter.imageio import load_photo, save_png  # noqa: E402
from tools.study.crop import find  # noqa: E402

OUT = ROOT / "out" / "study"


def norm(a, lo=None, hi=None):
    a = np.asarray(a, float)
    lo = np.nanpercentile(a, 1) if lo is None else lo
    hi = np.nanpercentile(a, 99) if hi is None else hi
    out = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    out[~np.isfinite(a)] = 0
    return out


def main() -> None:
    name = sys.argv[1]
    photo = load_photo(find(name))
    dbg: dict = {}
    g = G.detect_grid(photo.rgb, dbg)
    print("pitch", g.pitch_px, "rms", g.rms_px, "support", g.support.mean())
    tiles = []
    for tag in ("v", "u"):
        q = dbg[f"{tag}_quality"]
        d = dbg[f"{tag}_delta"]
        tiles.append(norm(q, 0, 1.5))
        tiles.append(norm(d, -0.2, 0.2))
        print(tag, "quality percentiles", np.percentile(q, [5, 25, 50, 75, 95]).round(2),
              "finite delta frac", np.isfinite(d).mean().round(3))
        for key in ("psi0", "inl0", "field_resid0", "q0"):
            if f"{tag}_{key}" in dbg:
                a = dbg[f"{tag}_{key}"]
                if key == "psi0":
                    tiles.append(norm(np.mod(a / (2 * np.pi), 1.0), 0, 1))
                elif key == "field_resid0":
                    tiles.append(norm(a, -1.5, 1.5))
                else:
                    tiles.append(norm(a.astype(float), 0, 1.5 if key == "q0" else 1))
    tiles.append(g.support.astype(float))
    h = max(t.shape[0] for t in tiles)
    padded = [np.pad(t, ((0, h - t.shape[0]), (0, 6)), constant_values=0.5) for t in tiles]
    gray = cv2.cvtColor(photo.rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (tiles[0].shape[1], tiles[0].shape[0]), interpolation=cv2.INTER_AREA)
    padded.append(np.pad(small, ((0, 0), (0, 6)), constant_values=0.5))
    half = (len(padded) + 1) // 2
    while len(padded) < 2 * half:
        padded.append(np.full_like(padded[0], 0.5))
    mosaic = np.concatenate([np.concatenate(padded[:half], 1), np.concatenate(padded[half:], 1)], 0)
    save_png(OUT / f"griddbg_{name}_fields.png", mosaic)
    print("tiles:", "v: quality, delta, [psi0 mod 1, inl0, resid0, q0]; u: same; support")


if __name__ == "__main__":
    main()
