"""Every word of a document as it will be written, large, with what it should read.

usage: python -m tools.word_proof FILE --page PHOTO [--page PHOTO2 ...] [--seed N] [--name X]
                                  [--per 12] [--scale 1.0] [--all]

The document is composed exactly as ``handwriter render`` composes it (same seed, same photos:
same words, same pieces), but instead of pages the WORDS are drawn, in reading order, twelve to
a sheet: ``out/proof/<name>_NN.png``.  Under every word stands its text, where it is on the pages
(page, row) and what it was made of ("written" = an instance he wrote whole).  ``--all`` also
draws the written words (default: assembled words only - a written word is his own ink as it is).

For hunting defects of single letters that reading a whole page does not show: a tail cut off,
a stroke of an old neighbour left in front of a letter, two letters that do not meet or lie on
top of each other.  Meant for a reader who sees only these sheets (a fresh subagent), with every
finding looked at again at full size before anything is changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.compose import Composer  # noqa: E402
from handwriter.document import load_document  # noqa: E402
from handwriter.harvest import find_photo  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import area_of, make_hand, page_geometry  # noqa: E402
from handwriter.preview import lib_colour, pack_tiles, word_tile  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]

    def opt(name: str, default, cast):
        if name in args:
            i = args.index(name)
            v = cast(args[i + 1])
            del args[i:i + 2]
            return v
        return default

    seed = opt("--seed", 1, int)
    name = opt("--name", None, str)
    per = opt("--per", 12, int)
    scale = opt("--scale", 1.0, float)
    everything = "--all" in args
    if everything:
        args.remove("--all")
    photos = []
    while "--page" in args:
        i = args.index("--page")
        photos.append(Path(args[i + 1]))
        del args[i:i + 2]
    if len(args) != 1 or not photos:
        raise SystemExit(__doc__)
    file = Path(args[0])
    name = name or file.stem
    lib = Library.load(places.current().library)
    doc = load_document(file)
    rng = np.random.default_rng(seed)
    paths = [p if p.exists() else find_photo(str(p)) for p in photos]
    geoms = [page_geometry(p, load_photo(p)) for p in paths]
    hand = make_hand(lib, rng)
    comp = Composer(hand, rng)
    pages, overflow = comp.compose(doc, [area_of(g) for g in geoms])
    colour = lib_colour(lib)
    tiles, lines = [], []
    n = 0
    for pi, page in enumerate(pages):
        for line in page.lines:
            for k in line.box.inks:
                g = k.g
                if g.label != "word" or len(g.text) < 2:
                    continue
                made = bool(g.meta.get("assembled"))
                if not made and not everything:
                    continue
                n += 1
                units = g.meta.get("units") or []
                what = " + ".join(f"{t}[{a}:{b}]" for t, _, a, b in units) if made else f"written {g.origin}"
                title = f"{n}. {g.text}"
                tiles.append(word_tile(g, colour, scale, title, f"p{pi + 1} row {round(line.v)} | {what}"))
                lines.append(f"{n}\t{g.text}\tp{pi + 1}\trow {round(line.v)}\t{what}\t"
                             + ("; ".join(f"{t} {o} [{a}:{b}]" for t, o, a, b in units) if made else g.origin))
    out = ROOT / "out" / "proof"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{name}_[0-9]*.png"):
        old.unlink()
    sheets = 0
    for i in range(0, len(tiles), per):
        sheets += 1
        pack_tiles(tiles[i:i + per], width=1900).save(out / f"{name}_{sheets:02d}.png")
    (out / f"{name}_index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{n} words on {sheets} sheets -> out/proof/{name}_NN.png (index: out/proof/{name}_index.txt)"
          + (f"; did not fit: {overflow}" if overflow else ""))


if __name__ == "__main__":
    main()
