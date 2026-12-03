"""Letters of assembled words that a stroke should join and that stand apart.

    python -m tools.join_audit FILE --page PHOTO [--page PHOTO2 ...] [--seed N] [--air 2.5] [--sheet NAME]

The document is composed exactly as ``handwriter render`` composes it (same seed and photos: the
same words from the same pieces).  Every assembled word knows, for each place where two of its
pieces meet, how the two were put together (``join``: two strokes cut and joined, ``touch``: a
stroke runs into the next letter, ``lead``: the pen was lifted and the next piece brings the
stroke that leads to it, ``gap``: the pen was lifted, no stroke) and how much air is between
their ink.  Listed are the places where a stroke should connect two letters (join, touch, lead)
and more than ``--air`` pixels of paper are between them (128 px = 5 mm): «По гля...».
With ``--sheet`` the listed words are drawn large with their pieces: out/sheets/joins_NAME.png.

A lifted pen (``gap``) is no defect: he lifts it in about one place of sixteen.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.compose import Composer  # noqa: E402
from handwriter.document import load_document  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import area_of, make_hand, page_geometry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--page", action="append", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--air", type=float, default=2.5)
    ap.add_argument("--sheet", default="")
    a = ap.parse_args(argv)
    lib = Library.load(places.current().library)
    doc = load_document(Path(a.file))
    rng = np.random.default_rng(a.seed)
    from handwriter.imageio import load_photo
    photos = [Path(p) for p in a.page]
    geoms = [page_geometry(p, ph) for p, ph in zip(photos, [load_photo(p) for p in photos])]
    hand = make_hand(lib, rng)
    pages, _ = Composer(hand, rng).compose(doc, [area_of(g) for g in geoms])
    seams: Counter = Counter()
    apart: Counter = Counter()
    found = []
    words = 0
    for pi, lay in enumerate(pages):
        for line in lay.lines:
            for ink in sorted(line.box.inks, key=lambda q: q.x):
                g = ink.g
                if not g.meta.get("assembled"):
                    continue
                words += 1
                for k, (mode, d) in enumerate(zip(g.meta.get("seams", []), g.meta.get("air", []))):
                    seams[mode] += 1
                    if mode in ("join", "touch", "lead") and d > a.air:
                        apart[mode] += 1
                        units = g.meta["units"]
                        left, right = units[k], units[k + 1]
                        found.append((pi + 1, line.src_line, g, mode, d, left, right))
    for page, src, g, mode, d, left, right in found:
        print(f"p{page} line {src}: «{g.text}» {mode}: {d:.0f} px of air between "
              f"«{left[0][left[2]:left[3]]}» ({left[0]} {left[1]}) and «{right[0][right[2]:right[3]]}» ({right[0]} {right[1]})")
    print(f"{words} assembled words; places where pieces meet: " + ", ".join(f"{m} {n}" for m, n in sorted(seams.items()))
          + f"; apart where a stroke should join them: {sum(apart.values())}"
          + (" (" + ", ".join(f"{m} {n}" for m, n in sorted(apart.items())) + ")" if apart else ""))
    if a.sheet and found:
        from handwriter.preview import lib_colour, pack_tiles, word_tile
        from handwriter.wordsynth import describe_pieces
        colour = lib_colour(lib)
        tiles = [word_tile(g, colour, 1.0, f"p{page} {g.text} ({mode} {d:.0f})", describe_pieces(g))
                 for page, src, g, mode, d, left, right in found[:60]]
        out = ROOT / "out" / "sheets" / f"joins_{a.sheet}.png"
        pack_tiles(tiles).save(out)
        print(out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
