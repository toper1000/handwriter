"""Where does the writing of a photo sit relative to the printed lines?

usage: python -m tools.line_audit real:<page>                 a real page (its extracted ink)
       python -m tools.line_audit render:<file.jpg>=<blank>   a render (ink = difference to the blank photo)

For every row of writing the height of the feet of the letters above/below the nearest printed
line is measured in a few stretches along the row (cells; positive = below the line).  A row
that follows its printed line gives the same small number in every stretch; a row that drifts
shows it here.  Every row is then described by a straight line that single stretches cannot pull
away: its level (how far the row sits from its printed line) and its tilt.  The summary gives
their spread over the rows, and how far single stretches lie from the line of their row: what a
real page of the writer does is the yardstick for a render.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter.harvest import find_photo, prepare  # noqa: E402
from handwriter.imageio import load_photo, srgb_to_linear  # noqa: E402
from handwriter.pipeline import page_geometry  # noqa: E402

BIN = 4.0  # cells per stretch along the row


def feet_profile(ink: np.ndarray, u0: float, v0: float, ppc: float) -> dict[int, dict[int, float]]:
    """ink: boolean raster in page coordinates.  -> {printed line: {stretch index: offset of the feet}}."""
    h, w = ink.shape
    prof = ink.sum(1).astype(np.float32)
    sm = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.16 * ppc).ravel()
    from scipy.signal import find_peaks
    pk, _ = find_peaks(sm, distance=int(1.4 * ppc), prominence=0.03 * float(sm.max()))
    out: dict[int, dict[int, float]] = {}
    for p in pk:
        vc = v0 + (p + 0.5) / ppc  # centre of the band of small letters
        line = int(round(vc + 0.3))
        y0, y1 = int(max(0, p - 0.75 * ppc)), int(min(h, p + 0.85 * ppc))
        res: dict[int, float] = {}
        n_bins = int(np.ceil(w / (BIN * ppc)))
        for b in range(n_bins):
            x0, x1 = int(b * BIN * ppc), int(min(w, (b + 1) * BIN * ppc))
            band = ink[y0:y1, x0:x1]
            cols = band.any(0)
            if cols.sum() < 0.25 * ppc:
                continue
            bottoms = y0 + band.shape[0] - 1 - np.argmax(band[::-1], axis=0)[cols]
            # the feet: where most columns of ink end (descenders are a minority and lie lower).
            # The window is a fixed part of a cell whatever the raster (real pages come at 128 px
            # per cell, renders at 64): a wider one takes in the rounded bottoms and the joining
            # strokes above the line and reads the same writing higher.
            q = max(2, int(round(0.047 * ppc)))
            hist, edges = np.histogram(bottoms, bins=np.arange(bottoms.min() - 2, bottoms.max() + q + 2, q))
            k = int(np.argmax(hist))
            sel = bottoms[(bottoms >= edges[k] - q) & (bottoms <= edges[k + 1] + q)]
            foot = v0 + (float(np.median(sel)) + 1.0) / ppc
            res[int((u0 + x0 / ppc) // BIN)] = foot - line
        if res:
            out[line] = res
    return out


def ink_of_real(page: str):
    prep = prepare(page)
    ink = (prep.amount > 0.3) & (prep.labels > 0)
    return ink, prep.u0, prep.v0, float(prep.ppc)


def ink_of_render(path: Path, blank: str):
    """Ink of a render in page coordinates of the blank photo: where it is darker than the blank."""
    bpath = find_photo(blank)
    photo, out = load_photo(bpath), load_photo(path)
    geom = page_geometry(bpath, photo)
    a = srgb_to_linear(photo.rgb).mean(-1)
    b = srgb_to_linear(out.rgb).mean(-1)
    dens = -np.log10(np.clip(b / np.maximum(a, 1e-4), 0.01, 2.0))
    ppc = 128.0  # as the real pages are examined
    u0, v0 = np.floor(geom.left), np.floor(geom.top)
    u1, v1 = np.ceil(geom.right), np.ceil(geom.bottom)
    r = geom.grid.rectify(dens.astype(np.float32), u0, v0, u1, v1, ppc, cv2.INTER_LINEAR)
    return r > 0.25, float(u0), float(v0), ppc


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for arg in sys.argv[1:]:
        kind, _, rest = arg.partition(":")
        if kind == "real":
            ink, u0, v0, ppc = ink_of_real(rest)
            name = rest
        else:
            f, _, blank = rest.partition("=")
            ink, u0, v0, ppc = ink_of_render(Path(f), blank or "blank-1")
            name = Path(f).name
        prof = feet_profile(ink, u0, v0, ppc)
        bins = sorted({b for r in prof.values() for b in r})
        print(f"{name}: feet of the letters relative to the printed line (cells, + = below), per stretch of {BIN:g} cells")
        print("   line  " + " ".join(f"u{int(b * BIN):>3d}+" for b in bins) + "   level   tilt (over 20 cells)")
        levels, tilts, resid = [], [], []
        for line in sorted(prof):
            r = prof[line]
            xs = np.array([b for b in bins if b in r], float) * BIN
            vals = np.array([r[b] for b in bins if b in r])
            level = float(np.median(vals))
            tilt = float("nan")
            if len(vals) >= 4:
                # the row as a straight line that single stretches cannot pull away (a stretch full of
                # descenders or commas reads half a cell low): median of the slopes between all pairs
                i, j = np.triu_indices(len(vals), 1)
                tilt = float(np.median((vals[j] - vals[i]) / (xs[j] - xs[i])))
                mid = float(np.median(vals - tilt * (xs - xs.mean())))
                resid += list(vals - mid - tilt * (xs - xs.mean()))
                level = mid
                tilts.append(tilt * 20.0)
                levels.append(level)
            print(f"   v{line:3d}  " + " ".join("    ." if b not in r else f"{r[b]:+5.2f}" for b in bins)
                  + f"   {level:+.2f}" + ("" if tilt != tilt else f"   {tilt * 20.0:+.2f}"))
        if levels:
            rb = lambda a: 1.4826 * float(np.median(np.abs(np.asarray(a) - np.median(a))))
            print(f"   rows: level median {np.median(levels):+.3f}, spread {rb(levels):.3f}, extremes {min(levels):+.2f} .. {max(levels):+.2f};  "
                  f"tilt over 20 cells: median {np.median(tilts):+.3f}, spread {rb(tilts):.3f}, extremes {min(tilts):+.2f} .. {max(tilts):+.2f};  "
                  f"stretches around their row: spread {rb(resid):.3f}   (spread = 1.48 x median absolute deviation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
