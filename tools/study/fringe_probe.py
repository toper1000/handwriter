"""Fringe amplitude versus carrier pitch at a few points (why does the detector lose lock?)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter import grid as G  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from tools.study.crop import find  # noqa: E402

np.set_printoptions(linewidth=220, precision=3, suppress=True)
name = sys.argv[1]
pts = [(int(a), int(b)) for a, b in zip(sys.argv[2::2], sys.argv[3::2])]
photo = load_photo(find(name))
rgb = photo.rgb
h, w = rgb.shape[:2]
dens, bg, ink = G.line_darkness(rgb)
paper = bg > 0.35 * np.percentile(bg, 95)
weight = (paper & ~ink).astype(np.float32)
dark = np.clip(dens, 0, 0.30)
R = G._RED
hr, wr = h // R, w // R
w_r = cv2.resize(weight[: hr * R, : wr * R], (wr, hr), interpolation=cv2.INTER_AREA)
d_r = cv2.resize((dark * weight)[: hr * R, : wr * R], (wr, hr), interpolation=cv2.INTER_AREA) / np.maximum(w_r, 1e-3)
mean = cv2.GaussianBlur(d_r * w_r, (0, 0), 8) / np.maximum(cv2.GaussianBlur(w_r, (0, 0), 8), 1e-3)
d_r = ((d_r - mean) * (w_r > 0.2)).astype(np.float32)
w_r = np.where(w_r > 0.2, w_r, 0).astype(np.float32)
print("valid fraction (reduced):", float((w_r > 0).mean()))
pitches = np.arange(76, 112, 2.0)
for axis, label in ((1, "vertical lines (u)"), (0, "horizontal lines (v)")):
    print(label, " pitch:", pitches)
    coord = (np.arange(hr, dtype=np.float32)[:, None] if axis == 0 else np.arange(wr, dtype=np.float32)[None, :])
    rows = {p: [] for p in pts}
    for pitch in pitches:
        pr = pitch / R
        carrier = np.ascontiguousarray(np.broadcast_to(2 * np.pi * coord / pr, (hr, wr)), dtype=np.float32)
        wd = d_r * w_r
        s = 0.9 * 96 / R
        re = cv2.GaussianBlur(wd * np.cos(carrier), (0, 0), s)
        im = cv2.GaussianBlur(-wd * np.sin(carrier), (0, 0), s)
        wn = cv2.GaussianBlur(w_r, (0, 0), s)
        amp = np.hypot(re, im) / np.maximum(wn, 0.05)
        for (x, y) in pts:
            rows[(x, y)].append(float(amp[y // R, x // R]))
    for (x, y) in pts:
        a = np.array(rows[(x, y)])
        print(f"  ({x},{y}) best pitch {pitches[int(np.argmax(a))]:.0f}  amp*1000:", (a * 1000).round(1),
              " valid here:", round(float(cv2.GaussianBlur(w_r, (0, 0), 20)[y // R, x // R]), 2))
