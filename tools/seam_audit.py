"""Where the rows of a template page touch, and whose the ink is there.

usage: python -m tools.seam_audit [--scale 1.25] [page ...]      (default: every template page that is aligned)

A template page is written on every second line; a long descender reaches the tall letters of
the row below.  The rows are divided by a seam (``rows.split_rows``) that has to pass through
ink at such places, and by the hand cuts of ``harvest/cuts.txt``.  Every such place is listed
and drawn (``out/sheets/seams_<page>.png``): left the photo, right the ink of the prepared page -
blue: the upper row, red: the lower row, green: ink that belongs to both (``PagePrep.also``),
black: where the seam or the cut passes.  Next to it (``seams_<page>_close_N.png``) the place
itself, large: the photo, the ink of the upper row ALONE and the ink of the lower row ALONE - as
the words will be cut out.  That is where a stub shows: a piece of the other row's stroke that a
word got along with its own ink (the arrowhead under a «д», a dash over an «є»).

Look at every place after a page is prepared: a seam that crosses a letter anywhere but at the
point of contact has cut it in two (the tail of a «д» open at the bottom, a foreign stroke on
top of the word below).  The cure is a hand cut at the point of contact (the seam then passes
there) - ``harvest/cuts.txt``, then ``python -m tools.reprep <page>``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter import harvest as H  # noqa: E402
from handwriter.preview import font  # noqa: E402


def places(name: str):
    """(u, v, kind, ink pixels crossed) of every place where a seam or a hand cut passes through ink,
    and the v of the row centres.  Found on the raster the page was segmented on."""
    tag = "layer0" if H.is_legacy(name) else "layer"
    if not (H.CACHE / f"{name}.{tag}.npz").exists():
        raise SystemExit(f"{name}: no cached ink layer ({tag}); prepare the page first (python -m tools.harvest_cli prep {name})")
    if H.is_legacy(name):
        from handwriter.grid import legacy_maps
        with legacy_maps():
            layer = H._extract(name, None, None, True, tag=tag)
            _, rows, band, reach, crossed = H.divide_rows(name, layer)
    else:
        layer = H._extract(name, None, None, True, tag=tag)
        _, rows, band, reach, crossed = H.divide_rows(name, layer)
    rast = layer.amount
    ppc = rast.ppc
    hit = (reach > 0).astype(np.uint8)
    # the two strokes of one loop are one place
    merged = cv2.dilate(hit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.7 * ppc) | 1, int(0.5 * ppc) | 1)))
    n, cl, stats, cent = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out = []
    for i in range(1, n):
        m = (cl == i) & (hit > 0)
        ys, xs = np.nonzero(m)
        kind = "seam" if crossed[m].any() else "cut"
        if crossed[m].any() and (~crossed[m]).any():
            kind = "seam+cut"
        row = int(band[int(ys.min()) - 2 if ys.min() >= 2 else 0, int(xs.mean())])
        out.append((rast.u0 + float(xs.mean()) / ppc, rast.v0 + float(ys.mean()) / ppc, kind, int(m.sum()), row))
    out.sort(key=lambda t: (t[4], t[0]))
    return out, [rast.v0 + float(r.y(rast.data.shape[1] / 2.0)) / ppc for r in rows]


def tile(prep: H.PagePrep, u: float, v: float, row_v: tuple[float, float], scale: float, title: str) -> Image.Image:
    ppc = prep.ppc
    Hh, Ww = prep.amount.shape
    x0 = int(np.clip((u - 1.7 - prep.u0) * ppc, 0, Ww - 1))
    x1 = int(np.clip((u + 1.7 - prep.u0) * ppc, 1, Ww))
    y0 = int(np.clip((row_v[0] - 0.9 - prep.v0) * ppc, 0, Hh - 1))
    y1 = int(np.clip((row_v[1] + 0.8 - prep.v0) * ppc, 1, Hh))
    lab = prep.labels[y0:y1, x0:x1]
    also = prep.also[y0:y1, x0:x1] if prep.also is not None else np.zeros_like(lab)
    a = np.clip(prep.amount[y0:y1, x0:x1] / 1.1, 0, 1)[..., None]
    line_of = np.zeros(int(prep.labels.max()) + 1, np.int32)
    for c in prep.comps.values():
        line_of[c.id] = c.line
    rows_here = line_of[lab]
    ids = lab[lab > 0]
    top_row = int(np.min(line_of[ids])) if len(ids) else 0
    # the row whose band holds the place: the blobs of that row are "upper"
    seam_y = int(np.clip((v - prep.v0) * ppc - y0, 0, lab.shape[0] - 1))
    upper_rows = np.unique(rows_here[:seam_y][lab[:seam_y] > 0]) if seam_y > 0 else []
    cut_row = int(np.median(rows_here[:seam_y][lab[:seam_y] > 0])) if len(upper_rows) else top_row
    col = np.zeros(lab.shape + (3,), np.float32)
    col[(lab > 0) & (rows_here <= cut_row)] = (30, 60, 200)
    col[(lab > 0) & (rows_here > cut_row)] = (200, 40, 30)
    col[also > 0] = (0, 150, 0)
    ink = (255 * (1 - a) + col * a).astype(np.uint8)
    size = (int((x1 - x0) * scale), int((y1 - y0) * scale))
    left = Image.fromarray(prep.rgb[y0:y1, x0:x1]).resize(size, Image.LANCZOS)
    right = Image.fromarray(ink).resize(size, Image.LANCZOS)
    out = Image.new("RGB", (2 * size[0] + 18, size[1] + 44), (255, 255, 255))
    out.paste(left, (4, 40))
    out.paste(right, (size[0] + 12, 40))
    d = ImageDraw.Draw(out)
    d.text((6, 2), title, fill=(0, 0, 120), font=font(15))
    # ruler in cells along the top of both panels
    f = font(11)
    for ox in (4, size[0] + 12):
        uu = np.ceil((prep.u0 + x0 / ppc) * 2) / 2
        while uu < prep.u0 + x1 / ppc:
            X = ox + (uu - prep.u0 - x0 / ppc) * ppc * scale
            d.line([(X, 32), (X, 40)], fill=(0, 0, 0))
            d.text((X + 2, 22), f"{uu:g}", fill=(90, 90, 90), font=f)
            uu += 0.5
        vv = np.ceil((prep.v0 + y0 / ppc) * 2) / 2
        while vv < prep.v0 + y1 / ppc:
            Y = 40 + (vv - prep.v0 - y0 / ppc) * ppc * scale
            d.line([(ox, Y), (ox + 8, Y)], fill=(0, 0, 0))
            d.text((ox + 10, Y - 6), f"{vv:g}", fill=(90, 90, 90), font=f)
            vv += 0.5
    # the place itself
    for ox in (4, size[0] + 12):
        X = ox + (u - prep.u0 - x0 / ppc) * ppc * scale
        Y = 40 + (v - prep.v0 - y0 / ppc) * ppc * scale
        d.ellipse([X - 16, Y - 16, X + 16, Y + 16], outline=(0, 0, 0))
    return out


def close_up(prep: H.PagePrep, u: float, v: float, title: str, zoom: float = 4.0) -> Image.Image:
    """The place itself, large: photo | ink of the upper row alone | ink of the lower row alone."""
    ppc = prep.ppc
    Hh, Ww = prep.amount.shape
    x0 = int(np.clip((u - 0.6 - prep.u0) * ppc, 0, Ww - 1))
    x1 = int(np.clip((u + 0.6 - prep.u0) * ppc, 1, Ww))
    y0 = int(np.clip((v - 0.55 - prep.v0) * ppc, 0, Hh - 1))
    y1 = int(np.clip((v + 0.55 - prep.v0) * ppc, 1, Hh))
    lab = prep.labels[y0:y1, x0:x1]
    also = prep.also[y0:y1, x0:x1] if prep.also is not None else np.zeros_like(lab)
    line_of = np.zeros(int(max(prep.labels.max(), prep.also.max() if prep.also is not None else 0)) + 1, np.int32)
    for c in prep.comps.values():
        line_of[c.id] = c.line
    # the rows that meet here: of the blobs around the place, the upper and the lower row
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    near = (lab > 0) & (np.hypot(yy - (v - prep.v0) * ppc + y0, xx - (u - prep.u0) * ppc + x0) < 0.3 * ppc)
    rows_near = np.unique(np.r_[line_of[lab[near]], line_of[also[near & (also > 0)]]])
    cut_row = int(rows_near.min()) if len(rows_near) else 0
    upper = ((lab > 0) & (line_of[lab] <= cut_row)) | ((also > 0) & (line_of[also] <= cut_row))
    lower = ((lab > 0) & (line_of[lab] > cut_row)) | ((also > 0) & (line_of[also] > cut_row))
    a = np.clip(prep.amount[y0:y1, x0:x1] / 1.1, 0, 1)
    size = (int((x1 - x0) * zoom), int((y1 - y0) * zoom))
    panels = [Image.fromarray(prep.rgb[y0:y1, x0:x1]).resize(size, Image.LANCZOS)]
    for m, colour in ((upper, (30, 60, 200)), (lower, (200, 40, 30))):
        am = (a * m)[..., None]
        panels.append(Image.fromarray((255 * (1 - am) + np.array(colour, np.float32) * am).astype(np.uint8))
                      .resize(size, Image.LANCZOS))
    out = Image.new("RGB", (3 * (size[0] + 8) + 4, size[1] + 30), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((6, 4), title + "   photo | upper row alone | lower row alone", fill=(0, 0, 120), font=font(15))
    for k, im in enumerate(panels):
        out.paste(im, (4 + k * (size[0] + 8), 26))
        d.rectangle([4 + k * (size[0] + 8), 26, 4 + k * (size[0] + 8) + size[0] - 1, 26 + size[1] - 1], outline=(170, 170, 170))
    return out


def shared_places(prep: H.PagePrep, found: list) -> list:
    """Places where ink belongs to two blobs away from every place a seam or a cut passes through
    ink (strokes followed by hand, ``stroke`` lines: the seam may pass far above the contact)."""
    if prep.also is None:
        return []
    ppc = prep.ppc
    hit = (prep.also > 0).astype(np.uint8)
    merged = cv2.dilate(hit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.7 * ppc) | 1, int(0.5 * ppc) | 1)))
    n, cl, _, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero((cl == i) & (hit > 0))
        u, v = prep.u0 + float(xs.mean()) / ppc, prep.v0 + float(ys.mean()) / ppc
        if all(np.hypot(u - f[0], v - f[1]) > 0.35 for f in found):
            out.append((u, v, "shared", int(len(xs)), 0))
    return out


def audit(name: str, scale: float) -> int:
    found, row_v = places(name)
    prep = H.prepare(name)
    found = sorted(found + shared_places(prep, found), key=lambda t: (t[1], t[0]))
    shared = int((prep.also > 0).sum()) if prep.also is not None else 0
    print(f"{name}: {len(found)} place(s) where rows touch; {shared} px of ink belong to two blobs")
    tiles = []
    closes = []
    for k, (u, v, kind, px, row) in enumerate(found):
        above = [r for r in row_v if r <= v] or row_v[:1]
        below = [r for r in row_v if r > v] or row_v[-1:]
        depth = v - (above[-1] + 0.31)
        print(f"   {k}: u {u:5.2f} v {v:5.2f}  {kind:8s} {px:3d} px of ink  ({depth:+.2f} cell under the baseline of the row above)")
        tiles.append(tile(prep, u, v, (above[-1], below[0]), scale, f"{name} #{k}: u {u:.2f} v {v:.2f} ({kind}, {px} px, {depth:+.2f} under the line)"))
        closes.append(close_up(prep, u, v, f"{name} #{k}: u {u:.2f} v {v:.2f}"))
    if not tiles:
        return 0
    cols = 2
    tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * (tw + 8), ((len(tiles) + cols - 1) // cols) * (th + 8)), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (tw + 8), (k // cols) * (th + 8)))
    out = ROOT / "out" / "sheets" / f"seams_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"   -> {out.relative_to(ROOT)} {sheet.size}")
    for old in out.parent.glob(f"seams_{name}_close_*.png"):
        old.unlink()
    per = 3
    for n in range(0, len(closes), per):
        part = closes[n:n + per]
        sheet = Image.new("RGB", (max(t.width for t in part), sum(t.height + 8 for t in part)), (255, 255, 255))
        y = 0
        for t in part:
            sheet.paste(t, (0, y))
            y += t.height + 8
        f = out.parent / f"seams_{name}_close_{n // per + 1}.png"
        sheet.save(f)
        print(f"   -> {f.relative_to(ROOT)} {sheet.size}")
    return len(found)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    scale = 1.25
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    pages = args or sorted(p for p in H.template_photos() if (places.current().harvest / f"{p}.txt").exists())
    for name in pages:
        audit(name, scale)


if __name__ == "__main__":
    main()
