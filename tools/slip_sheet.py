"""Slips of the pen, to look at before a page is rendered:

    python -m tools.slip_sheet [FILE] [--seed N] [--every 5] [--level few|more] [--rows 40]
        -> out/sheets/slips_<name>.png  (+ the list of what was added, printed)
    python -m tools.slip_sheet FILE --level more --proof [--seed N]
        -> out/sheets/slips_<name>_proof.png: EVERY crossing of the whole document, each with
           what stands before and after it

The beginning of a solution file (default: the story) is laid out as the renderer lays it out,
on white paper with the cell lines in grey, with a slip at about every ``--every``-th word,
number and symbol - far more than any page gets - so that struck words, struck numbers and
retraced letters can be compared with his own (``out/debug/crossed_*.png``).  With ``--level``
the real rates of that level are used instead (what one page would look like).

``--proof`` is the check of content: a crossing must read as a crossing (not as a digit, a
letter or a sign), its stroke must not touch what stands beside it, and the right word or
number must follow.  Look at every tile.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from handwriter.compose import Area, Composer
from handwriter.document import load_document
from handwriter.ink import PPC
from handwriter.library import Library
from handwriter.pipeline import make_hand
from handwriter.preview import pack_tiles
from handwriter.render import draw_page
from handwriter.slips import Rates, Slips
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def on_paper(ink: np.ndarray) -> np.ndarray:
    """Ink amount -> a picture: blue ink on white paper with the cell lines."""
    grey = np.full(ink.shape, 255.0, np.float32)
    grey[::PPC, :] = 205
    grey[:, ::PPC] = 205
    return np.stack([grey - np.clip(ink / 1.6, 0, 1) * (grey - c) for c in (40, 45, 120)], -1).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path, nargs="?", default=ROOT / "input" / "solutions" / "story.txt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--level", choices=("few", "more"), default=None)
    ap.add_argument("--rows", type=int, default=40, help="printed lines of the sheet")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--name", default=None)
    ap.add_argument("--proof", action="store_true", help="every crossing of the whole document, one tile each")
    a = ap.parse_args(argv)
    doc = load_document(a.file)
    lib = Library.load(places.current().library)
    rng = np.random.default_rng(a.seed)
    hand = make_hand(lib, rng)
    comp = Composer(hand, rng)
    rates = None if a.level else Rates(a.every, a.every, a.every, 2.0 * a.every)
    comp.slips = Slips(a.level or "more", a.seed, hand, rates)
    cols = 30
    area = Area(2.0, cols - 2.0, 3, a.rows - 2, 3)
    pages, _ = comp.compose(doc, [area] * (60 if a.proof else 1))
    out = ROOT / "out" / "sheets" / f"slips_{a.name or a.file.stem}{'_proof' if a.proof else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.proof:
        tiles = []
        for n, page in enumerate(pages):
            marks = [(line.u + k.x / PPC, line.u + (k.x + k.g.w) / PPC, line.v + (k.y - k.g.asc / 2 + k.g.desc / 2) / PPC)
                     for line in page.lines for k in line.box.inks if k.g.label == "strike"]
            if not marks:
                continue
            rgb = on_paper(draw_page(page, (0.0, 0.0, float(cols), float(a.rows)), rng, lib.stats.get("ink_peak", 1.8)).data)
            for u0, u1, v in marks:
                x0, x1 = int(max(0.0, u0 - 2.5) * PPC), int(min(cols, u1 + 3.0) * PPC)
                y0, y1 = int(max(0.0, v - 1.3) * PPC), int(min(a.rows, v + 1.3) * PPC)
                t = Image.fromarray(rgb[y0:y1, x0:x1])
                tiles.append(t.resize((int(t.width * a.scale), int(t.height * a.scale)), Image.LANCZOS))
        if not tiles:
            print("no crossing in", a.file)
            return 1
        im = pack_tiles(tiles, width=1900)
    else:
        rgb = on_paper(draw_page(pages[0], (0.0, 0.0, float(cols), float(a.rows)), rng, lib.stats.get("ink_peak", 1.8)).data)
        im = Image.fromarray(rgb).resize((int(rgb.shape[1] * a.scale), int(rgb.shape[0] * a.scale)), Image.LANCZOS)
    im.save(out)
    for line in comp.slips.done:
        if not a.proof or "struck" in line:
            print(line)
    print(comp.slips.summary())
    print(out, im.size)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
