"""Contact sheets of the glyph library: every instance of every symbol, grouped by label.

usage: python -m tools.contact_sheets [library folder] [--words] [--only LABEL ...]
Output: out/sheets/harvest_NN.png (symbols) and out/sheets/words_NN.png
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.preview import contact_sheets, lib_colour  # noqa: E402
from handwriter.symbols import SYMBOLS  # noqa: E402

OUT = ROOT / "out" / "sheets"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1:])
        args = [a for a in args if a not in only]
    lib = Library.load(args[0] if args else places.current().library)
    colour = lib_colour(lib)
    OUT.mkdir(parents=True, exist_ok=True)
    order = {s.label: i for i, s in enumerate(SYMBOLS)}
    keys = sorted(lib.by_label, key=lambda k: (order.get(k[0], 10 ** 6), k[0], k[1]))
    groups = []
    for label, level in keys:
        gs = lib.by_label[(label, level)]
        if not gs or (only and label not in only):
            continue
        gs = sorted(gs, key=lambda g: g.origin)
        src = "/".join(sorted({g.source for g in gs}))
        groups.append((f"{label} {'idx' if level else ''} ×{len(gs)} {src if src != 'sample' else ''}", gs))
    for old in OUT.glob("harvest_*.png"):
        old.unlink()
    sheets = contact_sheets(groups, colour)
    for i, s in enumerate(sheets, 1):
        s.save(OUT / f"harvest_{i:02d}.png")
    print(f"{len(sheets)} symbol sheets in {OUT}")
    if "--words" in sys.argv or only is None:
        for old in OUT.glob("words_*.png"):
            old.unlink()
        wgroups = [(w, gs) for w, gs in sorted(lib.words.items(), key=lambda kv: kv[0].lower())]
        ws = contact_sheets(wgroups, colour, scale=0.36)
        for i, s in enumerate(ws, 1):
            s.save(OUT / f"words_{i:02d}.png")
        print(f"{len(ws)} word sheets")


if __name__ == "__main__":
    main()
