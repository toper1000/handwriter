"""Digits and signs that the line above writes into.

    python -m tools.tail_audit FILE --seed N [--pages K] [--first B] [--depth 0.15]

The document is laid out exactly as ``render`` does it (same seed; K pages offered: blank-1 /
blank-2 in turn, or with ``--first B`` the blank pages B, B+1, ... of the 28 in order, as
``out/render_v4.sh`` takes them) and every symbol of a formula - a digit, a sign, a letter of a formula - is tested
against the ink of the line above it: how far does that ink (the loop of a «у», a «д», the foot of
a bracket) reach down into the symbol's own box?  Among the letters of two lines of writing this
is how he writes; through a digit it makes another digit («720» read as «820»).  Listed: page,
source line, the symbol, how deep (cells) and what reaches into it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from handwriter.compose import Composer
from handwriter.document import load_document
from handwriter.harvest import find_photo
from handwriter.ink import PPC
from handwriter.library import Library
from handwriter.pipeline import area_of, make_hand, page_geometry
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def ink_box(line, k) -> tuple[float, float, float, float] | None:
    """Ink of one placed glyph on the page, in cells: left, top, right, bottom."""
    g = k.g
    rows = np.where((g.a > 0.3).any(1))[0]
    cols = np.where((g.a > 0.3).any(0))[0]
    if not len(rows) or not len(cols):
        return None
    x0 = line.u + (k.x + (cols.min() - g.ox) * k.sx) / PPC
    x1 = line.u + (k.x + (cols.max() - g.ox) * k.sx) / PPC
    y0 = line.v + (k.y + (rows.min() - g.oy) * k.sy) / PPC
    y1 = line.v + (k.y + (rows.max() - g.oy) * k.sy) / PPC
    return x0, y0, x1, y1


def reach(line, k, box: tuple[float, float, float, float]) -> float:
    """How far below ``box``'s top the ink of glyph ``k`` of ``line`` goes inside its columns (cells)."""
    g = k.g
    x0, y0, x1, y1 = box
    c0 = int(np.floor(((x0 - line.u) * PPC - k.x) / k.sx + g.ox))
    c1 = int(np.ceil(((x1 - line.u) * PPC - k.x) / k.sx + g.ox))
    c0, c1 = max(c0, 0), min(c1, g.a.shape[1] - 1)
    if c1 < c0:
        return 0.0
    rows = np.where((g.a[:, c0: c1 + 1] > 0.3).any(1))[0]
    if not len(rows):
        return 0.0
    low = line.v + (k.y + (rows.max() - g.oy) * k.sy) / PPC
    high = line.v + (k.y + (rows.min() - g.oy) * k.sy) / PPC
    if high > y1:
        return 0.0
    return max(0.0, min(low, y1) - y0)


def audit(file: Path, seed: int, pages: int, depth: float, first: int | None = None) -> list[str]:
    lib = Library.load(places.current().library)
    doc = load_document(file)
    rng = np.random.default_rng(seed)
    if first is None:
        photos = [find_photo("blank-1" if i % 2 == 0 else "blank-2") for i in range(pages)]
    else:
        photos = [find_photo(f"blank-{(first - 1 + i) % 28 + 1}") for i in range(pages)]
    geoms = [page_geometry(p) for p in photos]  # (cached by the content of the photo)
    comp = Composer(make_hand(lib, rng), rng)
    layouts, _ = comp.compose(doc, [area_of(g) for g in geoms])
    found: list[str] = []
    for pi, lay in enumerate(layouts):
        lines = sorted(lay.lines, key=lambda ln: ln.v)
        for i, line in enumerate(lines[1:], 1):
            above = [ln for ln in lines[:i] if 0.5 < line.v - ln.v < 4.5]
            for k in line.box.inks:
                g = k.g
                if g.label == "word" or g.text or k.soft or (g.asc + g.desc) * k.sy > 2.6 * PPC or g.w * k.sx > 2.2 * PPC:
                    continue  # writing; bars and tall brackets
                box = ink_box(line, k)
                if box is None:
                    continue
                for ln in above:
                    for q in ln.box.inks:
                        if q.soft:
                            continue
                        d = reach(ln, q, box)
                        if d > depth:
                            found.append(f"p{pi + 1} line {line.src_line}: «{g.label}» at u {box[0]:.1f} v {line.v:.1f}: "
                                         f"{d:.2f} deep, from «{q.g.text or q.g.label}» of line {ln.src_line}")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pages", type=int, default=14)
    ap.add_argument("--first", type=int, default=None, help="take the blank pages FIRST, FIRST+1, ... of the 28 in order")
    ap.add_argument("--depth", type=float, default=0.15)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    found = audit(a.file, a.seed, a.pages, a.depth, a.first)
    for f in found:
        print(f)
    print(f"{a.file.name}: {len(found)} symbol(s) of a formula written into from the line above")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
