"""Contact sheets of synthesized symbols next to real ones.

usage: python -m tools.synth_sheets [label ...]      -> out/sheets/synth_NN.png

Each row: the symbol's name, three real glyphs for scale (x, 2, M), then the variants built
by the recipe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.preview import contact_sheets, lib_colour  # noqa: E402
from handwriter.symbols import BY_LABEL  # noqa: E402
from handwriter.synth import Synth  # noqa: E402
from handwriter.wordsynth import WordSynth  # noqa: E402

OUT = ROOT / "out" / "sheets"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    lib = Library.load(places.current().library)
    rng = np.random.default_rng(11)
    ws = WordSynth(lib, rng)
    syn = Synth(lib, rng, ws, variants=5)
    labels = sys.argv[1:] or [l for l in Synth.RECIPES if not lib.has(l, 0)]
    refs = [lib.by_label[(k, 0)][i] for k, i in (("x", 3), ("2", 5), ("M", 1))]
    groups = []
    for label in labels:
        vs = syn.variants(label, 0)
        if not vs:
            print("FAILED", label, syn.failed.get(label))
            continue
        name = BY_LABEL[label].name if label in BY_LABEL else label
        groups.append((f"{label}  ({name[:16]})", refs + vs))
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("synth_*.png"):
        old.unlink()
    from PIL import Image
    colour = lib_colour(lib)
    rows = []
    for title, gs in groups:
        rows += contact_sheets([(title, gs)], colour, scale=0.42, width=640, max_height=4000, show_ids=False)
    cols, W, H = 3, 640, 1560
    sheets, cur, x, y = [], Image.new("RGB", (cols * W, H), (232, 232, 232)), 0, 0
    for r in rows:
        if y + r.height > H:
            x, y = x + 1, 0
            if x == cols:
                sheets.append(cur)
                cur, x = Image.new("RGB", (cols * W, H), (232, 232, 232)), 0
        cur.paste(r, (x * W, y))
        y += r.height
    sheets.append(cur)
    for i, s_ in enumerate(sheets, 1):
        s_.save(OUT / f"synth_{i:02d}.png")
    print(len(groups), "symbols on", len(sheets), "sheets; failed:", list(syn.failed))


if __name__ == "__main__":
    main()
