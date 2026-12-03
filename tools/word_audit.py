"""Assembled words of a document that came out with a defect a reader sees:

    python -m tools.word_audit FILE --first B --pages K [--seed N] [--sheet NAME]
    python -m tools.word_audit FILE --page PHOTO [--page PHOTO2 ...] [--seed N] [--sheet NAME]

The document is composed exactly as ``handwriter render`` composes it (same seed and photos: the
same words from the same pieces; ``--first B --pages K``: the blank pages B, B+1, ... of the 28,
as ``out/render_v4.sh`` takes them).  Listed, with page and source line:

  speck   a bit of ink that stands apart low in the word or behind it: a full stop or a comma
          to the reader («перевищує.»)
  bar     a word ending in в, ь, б with a stroke that leads on behind the bowl («телевізорів»)
  apart   two pieces that a stroke should join with paper between them (as tools.join_audit)

Every one of these is a class that had a cause in ``handwriter/wordsynth.py`` (decisions 155,
168); the audit is there so that a new cause of the same kind is seen on all pages at once.
With ``--sheet`` the listed words are drawn large with their pieces: out/sheets/words_NAME.png.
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
from handwriter.harvest import find_photo  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import area_of, make_hand, page_geometry  # noqa: E402
from handwriter.wordcut import XH  # noqa: E402


def defects(g, air: float = 2.5) -> list[str]:
    """What is wrong with an assembled word (``g.meta`` as ``WordSynth.assemble`` leaves it)."""
    m = g.meta
    out = []
    if m.get("specks", 0):
        out.append(f"speck x{m['specks']}")
    if m.get("end_bar", 0.0) > 0.25 * XH:
        out.append(f"bar {m['end_bar']:.0f} px")
    for mode, d in zip(m.get("seams", []), m.get("air", [])):
        if mode in ("join", "touch", "lead") and d > air:
            out.append(f"apart {mode} {d:.0f} px")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--page", action="append", default=[])
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--air", type=float, default=2.5)
    ap.add_argument("--sheet", default="")
    a = ap.parse_args(argv)
    if a.first is not None:
        photos = [find_photo(f"blank-{(a.first - 1 + i) % 28 + 1}") for i in range(a.pages)]
    elif a.page:
        photos = [Path(p) for p in a.page]
    else:
        ap.error("give --page PHOTO ... or --first B --pages K")
    lib = Library.load(places.current().library)
    doc = load_document(Path(a.file))
    rng = np.random.default_rng(a.seed)
    hand = make_hand(lib, rng)
    pages, _ = Composer(hand, rng).compose(doc, [area_of(page_geometry(p)) for p in photos])
    kinds: Counter = Counter()
    found = []
    words = 0
    for pi, lay in enumerate(pages):
        for line in lay.lines:
            for ink in sorted(line.box.inks, key=lambda q: q.x):
                g = ink.g
                if not g.meta.get("assembled"):
                    continue
                words += 1
                what = defects(g, a.air)
                if what:
                    found.append((pi + 1, line.src_line, g, what))
                    for w in what:
                        kinds[w.split()[0]] += 1
    from handwriter.wordsynth import describe_pieces
    for page, src, g, what in found:
        print(f"p{page} line {src}: «{g.text}»: {'; '.join(what)}   [{describe_pieces(g)}]")
    print(f"{Path(a.file).name}: {words} assembled words; with a defect: {len(found)}"
          + (" (" + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) + ")" if kinds else ""))
    if a.sheet and found:
        from handwriter.preview import lib_colour, pack_tiles, word_tile
        colour = lib_colour(lib)
        tiles = [word_tile(g, colour, 1.0, f"p{page} {g.text}: {'; '.join(what)}", describe_pieces(g))
                 for page, src, g, what in found[:80]]
        out = ROOT / "out" / "sheets" / f"words_{a.sheet}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        pack_tiles(tiles).save(out)
        print(out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
