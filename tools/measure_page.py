"""Measure the same style statistics on real pages and on renders, from the photos alone.

usage: python -m tools.measure_page real:<photo> ... render:<photo>=<blank it was rendered on> ...

Nothing here knows how a render was made: every number is measured from the image after the
same ink extraction, so real pages and renders can be compared like with like.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter.harvest import find_photo  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from handwriter.ink import PPC, extract_ink  # noqa: E402
from handwriter.pipeline import page_geometry  # noqa: E402


def measure(path: Path, geom_src: Path) -> dict:
    photo = load_photo(path)
    geom = page_geometry(geom_src)
    box = (geom.text_left - 1.0, geom.first_base - 2.5, geom.text_right + 0.6, geom.last_base + 1.0)
    layer = extract_ink(photo.rgb, geom.grid, box)
    a = layer.amount.data
    # only well-lit ink: shadows change everything the camera does
    lit = cv2.resize(layer.light, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.7
    body = layer.body & lit
    n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 120
    body = keep[lab]
    out: dict = {}
    dist = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6) & body & (dist > 1.5)
    half = float(np.median(dist[ridge]))
    out["stroke_mm"] = 2 * half / PPC * 5
    core = a[body & (dist >= 0.75 * half)]
    out["ink_core"] = float(np.median(core))
    out["ink_p90"] = float(np.percentile(core, 90))
    c = layer.colour
    k = int(np.argmin(np.abs(c.grid - 1.0)))
    out["blue_over_red"] = float(c.dens[k, 2] / max(c.dens[k, 0], 1e-6))
    # slant of the strokes: orientation of the ink edges, weighted by their strength
    sm = cv2.GaussianBlur(a, (0, 0), 1.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    sel = body & (mag > np.percentile(mag[body], 55))
    ang = np.degrees(np.arctan2(gy[sel], gx[sel]))  # gradient direction; stroke direction is perpendicular
    lean = ((ang + 90) % 180) - 90  # 0 = vertical stroke; + = top leaning right (y axis points down)
    lean = -lean
    hist, edges = np.histogram(lean[np.abs(lean) < 60], bins=np.arange(-60, 61, 4), weights=mag[sel][np.abs(lean) < 60])
    out["slant_deg"] = float(edges[int(np.argmax(hist))] + 2)
    # sharpness of stroke edges in photo pixels
    px_per_cell = float(np.mean(geom.grid.pitch_px))
    edge = mag[cv2.dilate(body.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
    out["edge_steepness"] = float(np.percentile(edge, 90) / 8.0 / max(out["ink_p90"], 1e-6) * PPC / px_per_cell)
    # lines of writing: where the bulk of the ink sits relative to the printed lines
    prof = body.sum(1).astype(np.float32)
    sm1 = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.12 * PPC).ravel()
    pk, _ = find_peaks(sm1, distance=int(1.3 * PPC), prominence=0.12 * float(sm1.max()))
    bases = []
    for p in pk:
        lo = p
        while lo < len(sm1) - 1 and sm1[lo] > 0.4 * sm1[p]:
            lo += 1
        bases.append(layer.amount.v0 + (lo + 0.5) / PPC)
    bases = np.array(bases)
    out["lines"] = int(len(bases))
    if len(bases) >= 3:
        off = bases - np.round(bases)
        out["baseline_off_mean"] = float(np.mean(off))
        out["baseline_off_sd"] = float(np.std(off))
        d = np.diff(bases)
        out["pitch_2cell_share"] = float(np.mean(np.abs(d - 2) < 0.5))
    # how far the ink reaches left and right, per line
    cols = np.where(body.any(0))[0]
    out["left_edge"] = float(layer.amount.u0 + cols.min() / PPC - geom.text_left)
    out["right_gap"] = float(geom.text_right - (layer.amount.u0 + cols.max() / PPC))
    out["ink_share"] = float(body.mean())
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for arg in sys.argv[1:]:
        kind, _, rest = arg.partition(":")
        if kind == "real":
            p = find_photo(rest)
            rows.append((kind, rest, measure(p, p)))
        else:
            name, _, blank = rest.partition("=")
            rows.append((kind, Path(name).stem, measure(Path(name), find_photo(blank))))
    keys = ["stroke_mm", "ink_core", "ink_p90", "blue_over_red", "slant_deg", "edge_steepness", "lines",
            "baseline_off_mean", "baseline_off_sd", "pitch_2cell_share", "ink_share"]
    print(f"{'':28s}" + "".join(f"{k[:13]:>14s}" for k in keys))
    for kind, name, m in rows:
        print(f"{kind + ' ' + name:28s}" + "".join(
            f"{m.get(k, float('nan')):14.3f}" if isinstance(m.get(k), float) else f"{m.get(k, '-')!s:>14s}" for k in keys))
    for kind in ("real", "render"):
        sel = [m for k, _, m in rows if k == kind]
        if sel:
            print(f"{'MEAN ' + kind:28s}" + "".join(
                f"{np.mean([m[k] for m in sel if k in m]):14.3f}" if any(k in m for m in sel) else f"{'-':>14s}" for k in keys))


if __name__ == "__main__":
    main()
