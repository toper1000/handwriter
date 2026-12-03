"""Extract the ink layer of a photo and save before/after crops for inspection.

usage: ink_check.py <photo> [u0 v0 u1 v1]   (crop in cells; default: a central region)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.grid import detect_grid  # noqa: E402
from handwriter.imageio import load_photo, save_png  # noqa: E402
from handwriter.ink import extract_ink, rectify  # noqa: E402
from tools.study.crop import find  # noqa: E402

OUT = ROOT / "out" / "study"


def render_on_white(amount: np.ndarray, colour) -> np.ndarray:
    d = colour(np.maximum(amount, -0.05))
    lin = 0.78 * np.power(10.0, -d)
    return np.clip(np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - 0.055), 0, 1)


def main() -> None:
    name = sys.argv[1]
    photo = load_photo(find(name))
    t = time.time()
    g = detect_grid(photo.rgb)
    t1 = time.time()
    layer = extract_ink(photo.rgb, g, keep_grid_model=True)
    t2 = time.time()
    r = layer.amount
    print(f"grid {t1 - t:.1f}s, ink {t2 - t1:.1f}s; raster {r.data.shape}, origin u0={r.u0} v0={r.v0}")
    print("colour grid", layer.colour.grid.round(2).tolist())
    print("colour dens", layer.colour.dens.round(2).tolist())
    a = r.data
    print("amount percentiles in core:", np.percentile(a[layer.core], [5, 50, 95]).round(2),
          " matte fraction", round(float(layer.matte.mean()), 4))
    # round-trip accuracy of the grid mapping
    uu, vv = np.meshgrid(np.linspace(r.u0 + 3, r.u0 + 25, 12), np.linspace(r.v0 + 3, r.v0 + 35, 12))
    x, y = g.to_px(uu, vv)
    u2, v2 = g.to_page(x, y)
    print("round trip max error (cells):", float(np.abs(u2 - uu).max()), float(np.abs(v2 - vv).max()))
    if len(sys.argv) >= 6:
        cu0, cv0, cu1, cv1 = [float(v) for v in sys.argv[2:6]]
    else:
        cu0, cv0, cu1, cv1 = r.u0 + 8, r.v0 + 14, r.u0 + 22, r.v0 + 22
    x0, x1 = int(r.x_of_u(cu0)), int(r.x_of_u(cu1))
    y0, y1 = int(r.y_of_v(cv0)), int(r.y_of_v(cv1))
    rgb_r = rectify(photo.rgb, g, (r.u0, r.v0, r.u0 + a.shape[1] / r.ppc, r.v0 + a.shape[0] / r.ppc)).data
    before = np.clip(rgb_r[y0:y1, x0:x1], 0, 1)
    after = render_on_white(a[y0:y1, x0:x1], layer.colour)
    model = np.clip(layer.grid_model[y0:y1, x0:x1] / 0.4, 0, 1)
    model = np.dstack([1 - model] * 3)
    both = np.concatenate([before, after], 0)
    save_png(OUT / f"ink_{name}.png", both)
    save_png(OUT / f"ink_{name}_model.png", model)
    print("saved", OUT / f"ink_{name}.png", both.shape)


if __name__ == "__main__":
    main()
