from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.grid import density  # noqa: E402
from handwriter.imageio import load_photo, srgb_to_linear  # noqa: E402
from tools.study.crop import find  # noqa: E402

name = sys.argv[1]
photo = load_photo(find(name))
lin = srgb_to_linear(photo.rgb)
red = np.ascontiguousarray(lin[..., 0])
dens, bg = density(red, 41)
paper = bg > 0.35 * np.percentile(bg, 95)
ink = dens > 0.22
ink = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
weight = (paper & ~ink).astype(np.float32)
dark = np.clip(dens, 0, 0.22)
print("density percentiles on valid paper:", np.percentile(dens[weight > 0], [5, 25, 50, 75, 90, 95, 99]).round(3))
print("ink fraction", ink.mean().round(3), "paper fraction", paper.mean().round(3))
for axis in (0, 1):
    a = dark * weight
    wgt = weight
    if axis == 1:
        a = a.T
        wgt = wgt.T
    h, w = a.shape
    hi, lo = 240, 40
    acc = np.zeros(hi + 1)
    for x in np.linspace(0.15 * w, 0.85 * w, 24).astype(int):
        sl = slice(max(0, x - 40), min(w, x + 40))
        num = a[:, sl].sum(1)
        den = wgt[:, sl].sum(1)
        ok = den > 16
        p = np.where(ok, num / np.maximum(den, 1), 0.0)
        p = p - cv2.blur(p.reshape(-1, 1).astype(np.float32), (1, 121)).ravel()
        p[~ok] = 0
        f = np.fft.rfft(p, n=2 * len(p))
        ac = np.fft.irfft(f * np.conj(f))[: hi + 1]
        if ac[0] > 0:
            acc += ac / ac[0]
    pk, _ = find_peaks(acc, prominence=0.3)
    print("axis", axis, "peaks", [(int(i), round(float(acc[i]), 2)) for i in pk])
