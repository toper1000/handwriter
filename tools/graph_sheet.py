"""All drawings of a solution file on one sheet, on a grid of cells - to look at them before a
page is rendered:

    python -m tools.graph_sheet FILE [--seed N] [--scale 0.5]      -> out/sheets/graphs_<name>.png

Every ``[graph]`` block is drawn as the renderer draws it (same strokes, same labels), on white
paper with the cell lines in grey; its line number in the file stands above it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from handwriter.compose import PageLayout, PlacedLine
from handwriter.document import Graph, load_document
from handwriter.graph import graph_box
from handwriter.ink import PPC
from handwriter.library import Library
from handwriter.pipeline import make_hand
from handwriter.render import draw_page
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args(argv)
    doc = load_document(a.file)
    for p in doc.problems:
        print(p)
    graphs = [b for b in doc.blocks if isinstance(b, Graph)]
    if not graphs:
        print("no [graph] block in", a.file)
        return 1
    lib = Library.load(places.current().library)
    rng = np.random.default_rng(a.seed)
    hand = make_hand(lib, rng)
    tiles = []
    for b in graphs:
        box, cross = graph_box(hand, b.spec, rng)
        asc, desc, w = box.asc / PPC, box.desc / PPC, box.w / PPC
        u = float(np.ceil(1.0 + cross)) - cross
        v = float(np.ceil(1.0 + asc))
        lay = PageLayout()
        lay.lines.append(PlacedLine(box, u, v, 0.0, "graph", b.line))
        cols, rows = int(np.ceil(u + w + 1)), int(np.ceil(v + desc + 1))
        ink = draw_page(lay, (0.0, 0.0, float(cols), float(rows)), rng).data
        grey = np.full(ink.shape, 255.0, np.float32)
        grey[::PPC, :] = 205
        grey[:, ::PPC] = 205
        rgb = np.stack([grey - np.clip(ink / 1.6, 0, 1) * (grey - c) for c in (40, 45, 120)], -1).astype(np.uint8)
        im = Image.fromarray(rgb).resize((int(rgb.shape[1] * a.scale), int(rgb.shape[0] * a.scale)), Image.LANCZOS)
        ImageDraw.Draw(im).text((4, 2), f"line {b.line}", fill=(200, 0, 0))
        tiles.append(im)
    per_row = 2 if len(tiles) > 1 else 1
    wmax, hmax = max(t.width for t in tiles), max(t.height for t in tiles)
    nrows = (len(tiles) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * wmax + 10, nrows * hmax + 10), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % per_row) * wmax + 5, (i // per_row) * hmax + 5))
    out = ROOT / "out" / "sheets" / f"graphs_{a.file.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
