"""Measure writing style on the sample pages in page (cell) coordinates.

For every sample: rectify with the detected grid, segment ink, find text lines, and report
line pitch, baseline phase relative to the printed lines, body heights, stroke width,
slant and horizontal extent.  Also saves a rectified page with a labelled cell grid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.grid import detect_grid, density  # noqa: E402
from handwriter.imageio import list_images, load_photo, save_jpeg, srgb_to_linear  # noqa: E402

OUT = ROOT / "out" / "study"
PPC = 48  # rectified pixels per cell
np.set_printoptions(linewidth=220, precision=2, suppress=True)


def ink_mask(rect_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lin = srgb_to_linear(rect_rgb)
    dens, bg = density(np.ascontiguousarray(lin[..., 0]), 2 * (PPC // 2) + 1)
    strong = dens > 0.75
    weak = (dens > 0.40).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab], dens


def label_grid(img: np.ndarray, u0: float, v0: float) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for i in range(0, int(w / PPC) + 1):
        u = int(np.ceil(u0)) + i
        x = int(round((u - u0) * PPC))
        if 0 <= x < w and u % 5 == 0:
            cv2.line(out, (x, 0), (x, h - 1), (255, 120, 0), 1)
            cv2.putText(out, str(u), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 60, 0), 1, cv2.LINE_AA)
    for j in range(0, int(h / PPC) + 1):
        v = int(np.ceil(v0)) + j
        y = int(round((v - v0) * PPC))
        if 0 <= y < h:
            cv2.line(out, (0, y), (10, y), (255, 0, 0), 1)
            if v % 2 == 0:
                cv2.putText(out, str(v), (12, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 0, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    names = sys.argv[1:]
    paths = list_images(ROOT / "input" / "samples")
    if names:
        paths = [p for p in paths if p.stem in names]
    summary = {}
    for p in paths:
        photo = load_photo(p)
        g = detect_grid(photo.rgb)
        u0, v0, u1, v1 = g.extent()
        u0, v0, u1, v1 = np.floor(u0), np.floor(v0), np.ceil(u1), np.ceil(v1)
        rect = g.rectify(photo.rgb, u0, v0, u1, v1, PPC, cv2.INTER_AREA if g.pitch_px[0] > PPC * 1.5 else cv2.INTER_LINEAR)
        ink, dens = ink_mask(rect)
        # ---- text lines from the row projection of ink --------------------------------
        prof = ink.sum(1).astype(np.float32)
        sm = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.22 * PPC).ravel()
        pk, _ = find_peaks(sm, distance=int(1.2 * PPC), prominence=0.15 * sm.max())
        line_v = v0 + pk / PPC
        # ---- components ---------------------------------------------------------------
        n, lab, stats, cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        hts = stats[1:, cv2.CC_STAT_HEIGHT] / PPC
        wds = stats[1:, cv2.CC_STAT_WIDTH] / PPC
        area = stats[1:, cv2.CC_STAT_AREA]
        big = area > 0.02 * PPC * PPC
        # ---- stroke width: 2 * mean distance-transform value on the skeleton-ish ridge ---
        dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
        ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6) & ink
        sw = 2 * dist[ridge] / PPC  # in cells
        # ---- horizontal extent of ink ----------------------------------------------------
        cols = ink.sum(0) > 0
        xs = np.where(cols)[0]
        # ---- slant: gradient orientation histogram of ink edges ---------------------------
        gray = cv2.GaussianBlur(dens, (0, 0), 1.2)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        sel = mag > np.percentile(mag[ink], 60)
        # stroke direction is perpendicular to the gradient; angle from vertical, + = leaning right
        ang = np.degrees(np.arctan2(gy[sel], gx[sel]))  # gradient direction
        stroke = (ang + 90) % 180  # 0..180, 90 = vertical stroke (image coords, y down)
        lean = 90 - stroke  # >0 leaning right for y-down coordinates? calibrate by eye
        hist, edges = np.histogram(lean, bins=np.arange(-90, 91, 5), weights=mag[sel])
        top = edges[np.argsort(hist)[-3:][::-1]]
        info = dict(
            cells=(float(u1 - u0), float(v1 - v0)),
            px_per_cell=tuple(round(float(x), 1) for x in g.pitch_px),
            line_v=[round(float(x), 2) for x in line_v],
            pitch=[round(float(x), 2) for x in np.diff(line_v)],
            comp_height_pct=[round(float(x), 2) for x in np.percentile(hts[big], [10, 25, 50, 75, 90, 97])],
            stroke_cells=[round(float(x), 3) for x in np.percentile(sw, [25, 50, 75])],
            stroke_mm=round(float(np.median(sw)) * 5, 2),
            ink_u=(round(float(u0 + xs.min() / PPC), 2), round(float(u0 + xs.max() / PPC), 2)),
            slant_bins=[float(t) for t in top],
        )
        summary[p.stem] = info
        print(p.stem, json.dumps(info))
        vis = (np.clip(rect, 0, 1) * 255).astype(np.uint8)
        vis = label_grid(vis, u0, v0)
        for lv in line_v:
            y = int(round((lv - v0) * PPC))
            cv2.line(vis, (0, y), (vis.shape[1] - 1, y), (0, 200, 0), 1)
        save_jpeg(OUT / f"rect_{p.stem}.jpg", vis, 88)
        m = np.dstack([~ink] * 3).astype(np.uint8) * 255
        save_jpeg(OUT / f"rectink_{p.stem}.jpg", m, 80)
    (OUT / "measure.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
