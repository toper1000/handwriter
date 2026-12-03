"""Colour statistics of a photo: is the paper neutral, how coloured are grid / margin line / ink."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.imageio import load_photo  # noqa: E402
from tools.study.crop import find  # noqa: E402

np.set_printoptions(linewidth=200, precision=3, suppress=True)
for name in sys.argv[1:]:
    photo = load_photo(find(name))
    rgb8 = (photo.rgb * 255).round().astype(np.int32)
    h, w, _ = rgb8.shape
    c = rgb8[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    rg = c[..., 0] - c[..., 1]
    bg = c[..., 2] - c[..., 1]
    lum = c.mean(-1)
    print(f"== {name}: centre region")
    print("  luminance percentiles 1/5/50/95/99:", np.percentile(lum, [1, 5, 50, 95, 99]).round(1))
    print("  R-G percentiles 1/50/99:", np.percentile(rg, [1, 50, 99]), " B-G percentiles 1/50/99:", np.percentile(bg, [1, 50, 99]))
    print("  fraction of pixels with R==G==B:", float(((rg == 0) & (bg == 0)).mean().round(3)))
    lab = cv2.cvtColor((photo.rgb[h // 4: 3 * h // 4, w // 4: 3 * w // 4]).astype(np.float32), cv2.COLOR_RGB2Lab)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    print("  Lab chroma percentiles 50/90/99/99.9:", np.percentile(chroma, [50, 90, 99, 99.9]).round(2))
    dark = lum < np.percentile(lum, 50) * 0.5
    if dark.sum() > 500:
        print("  dark pixels (ink?) count", int(dark.sum()), "median RGB", np.median(c[dark], axis=0),
              "median Lab", np.median(lab[dark], axis=0).round(1))
    # whole image: where is strong red (margin line)?
    lab_all = cv2.cvtColor(photo.rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    red = (lab_all[..., 1] > 8) & (lab_all[..., 0] > 40)
    cols = red.sum(0)
    top = np.argsort(cols)[-5:]
    print("  columns with most reddish pixels:", sorted(top.tolist()), "counts", cols[np.sort(top)].tolist())
