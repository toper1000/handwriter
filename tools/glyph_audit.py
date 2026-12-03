"""Glyphs that are much smaller than the other instances of their symbol, or stand at another height.

    python -m tools.glyph_audit [label ...] [--sheet]        -> a list; with --sheet out/sheets/glyph_audit.png
    python -m tools.glyph_audit [label ...] --context        -> each of them in its place on the page it was
                                                                written on: out/sheets/glyph_context_N.png
    python -m tools.glyph_audit --context --origin A2/L2/4 [--origin ...]   -> the same for given glyphs

A «4» half the size of the others reads as an index, a bracket half a row up as a stray stroke, a
comma that hangs a cell under the line belongs to the next line.  For every symbol with at least
five instances at a size (main / index) the audit compares each instance with the median of the
others: the height of its ink, where its ink begins and ends against the baseline.  Listed are the
instances that differ and why; the sheet shows each of them (red) beside three ordinary ones, on a
line that marks the baseline.

Unusual is not wrong: a glyph he wrote small or high IS his writing and stays in the library
(decision 152).  ``--context`` is for telling the two apart: the photo around the glyph (a red
tick under it, the row's line in grey).  Left out by the build are only glyphs that are not what
their label says at that size - an index or exponent taken as a symbol of the main line
(`build.is_index`) - and what is excluded by hand in `harvest/exclude.txt`.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from handwriter.build import misfit
from handwriter.ink import PPC
from handwriter.library import Library
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--origin", action="append", default=[])
    a = ap.parse_args(argv)
    lib = Library.load(places.current().library)
    groups: dict[tuple[str, int], list] = defaultdict(list)
    for g in lib.glyphs:
        if g.label != "word" and not g.label.startswith("pair:") and g.source != "synth":
            groups[(g.label, g.level)].append(g)
    rows = []
    for (label, level), gs in sorted(groups.items()):
        if a.labels and label not in a.labels:
            continue
        for g, why in misfit(label, gs):
            rows.append((label, level, g, why, gs))
            print(f"{label:<10} level {level}  {g.origin:<18} {g.source:<8} {why}")
    print(len(rows), "glyph(s) in the library differ from the other instances of their symbol")
    if a.context:
        if a.origin:
            picked = [(g.label, g.level, g, "given", []) for g in lib.glyphs if g.origin in a.origin]
        else:
            picked = rows
        context_sheets(picked)
    left_out = lib.stats.get("dropped_misfits", [])
    if left_out:
        print(f"left out by the last build ({len(left_out)}):")
        for name in left_out:
            if not a.labels or name.split("@")[0] in a.labels:
                print("  ", name)
    if a.sheet and rows:
        tiles = []
        for label, level, g, why, gs in rows:
            others = [o for o in gs if o is not g and not any(o is r[2] for r in rows)][:3]
            hh = int(3.4 * PPC)
            tile = np.full((hh, int(1.6 * PPC) * 4, 3), 255, np.uint8)
            base = int(2.2 * PPC)
            tile[base, :] = (170, 170, 170)
            for k, o in enumerate([g] + others):
                x0 = k * int(1.6 * PPC) + 20
                y0 = base - o.oy
                aa = np.clip(o.a / 1.5, 0, 1)
                ys, xs = max(0, -y0), max(0, 0)
                h = min(aa.shape[0] - ys, hh - max(y0, 0))
                w = min(aa.shape[1], tile.shape[1] - x0)
                if h <= 0 or w <= 0:
                    continue
                reg = tile[max(y0, 0): max(y0, 0) + h, x0: x0 + w].astype(np.float32)
                col = np.array((200, 0, 0) if k == 0 else (30, 30, 110), np.float32)
                al = aa[ys: ys + h, :w, None]
                tile[max(y0, 0): max(y0, 0) + h, x0: x0 + w] = (reg * (1 - al) + col * al).astype(np.uint8)
            im = Image.fromarray(tile).resize((tile.shape[1] // 2, tile.shape[0] // 2), Image.LANCZOS)
            ImageDraw.Draw(im).text((3, 2), f"{label}/{level} {g.origin}: {why}", fill=(0, 0, 0))
            tiles.append(im)
        cols = 4
        w, h = tiles[0].size
        sheet = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * w, (i // cols) * h))
        out = ROOT / "out" / "sheets" / "glyph_audit.png"
        sheet.save(out)
        print(out, sheet.size)
    return 0


def context_sheets(rows: list, per: int = 36, cols: int = 3) -> None:
    """Every glyph of ``rows`` where it was written: the photo of its page around it."""
    from handwriter.harvest import prepare

    preps: dict = {}
    tiles = []
    wu, up, down, sc = 3.4, 1.6, 1.0, 0.5
    for label, level, g, why, _ in sorted(rows, key=lambda r: (r[2].meta.get("page", ""), r[2].origin)):
        page = g.meta.get("page")
        if not page or "u" not in g.meta:
            continue
        if page not in preps:
            preps[page] = prepare(page)
        prep = preps[page]
        ppc = prep.ppc
        H, W = prep.amount.shape
        u, v = float(g.meta["u"]), float(g.meta["v"])
        x0, x1 = int((u - wu - prep.u0) * ppc), int((u + wu + 0.6 - prep.u0) * ppc)
        y0, y1 = int((v - up - prep.v0) * ppc), int((v + down - prep.v0) * ppc)
        tile = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if sx1 > sx0 and sy1 > sy0:
            tile[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = prep.rgb[sy0:sy1, sx0:sx1]
        im = Image.fromarray(tile).resize((int(tile.shape[1] * sc), int(tile.shape[0] * sc)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        gx0 = (u - prep.u0) * ppc - x0
        gx1 = gx0 + g.w
        by = (v - prep.v0) * ppc - y0
        d.line([(gx0 * sc, (by + 0.42 * ppc) * sc), (gx1 * sc, (by + 0.42 * ppc) * sc)], fill=(230, 0, 0), width=3)
        d.line([(0, by * sc), (10, by * sc)], fill=(230, 0, 0), width=2)
        d.rectangle([0, 0, im.width, 13], fill=(255, 255, 255))
        d.text((3, 1), f"{label}/{level} {g.origin}: {why}"[:88], fill=(0, 0, 0))
        tiles.append(im)
    if not tiles:
        return
    w, h = max(t.width for t in tiles), max(t.height for t in tiles)
    for n in range(0, len(tiles), per):
        part = tiles[n:n + per]
        sheet = Image.new("RGB", (cols * (w + 6), ((len(part) + cols - 1) // cols) * (h + 6)), (120, 120, 120))
        for i, t in enumerate(part):
            sheet.paste(t, ((i % cols) * (w + 6), (i // cols) * (h + 6)))
        out = ROOT / "out" / "sheets" / f"glyph_context_{n // per + 1}.png"
        sheet.save(out)
        print(out, sheet.size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
