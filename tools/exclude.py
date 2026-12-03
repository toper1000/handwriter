"""Add glyphs to harvest/exclude.txt by their id in the current library (stored by origin, which is stable).

usage: python -m tools.exclude <id> [<id> ...] [-m "reason"]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = sys.argv[1:]
    reason = ""
    if "-m" in args:
        i = args.index("-m")
        reason = args[i + 1]
        args = args[:i] + args[i + 2:]
    data = json.loads((places.current().library / "index.json").read_text(encoding="utf-8"))
    by_id = {g["id"]: g for g in data["glyphs"]}
    f = places.current().harvest / "exclude.txt"
    have = f.read_text(encoding="utf-8") if f.exists() else (
        "# Glyphs that must not enter the library, by origin (page/line/item). One per line; # starts a comment.\n")
    out = [have.rstrip("\n")]
    for a in args:
        g = by_id.get(int(a))
        if g is None:
            print("no glyph", a)
            continue
        if g["origin"] in have:
            continue
        what = g["text"] if g["label"] == "word" else g["label"]
        out.append(f"{g['origin']}  # {what}{' idx' if g['level'] else ''}: {reason}")
        print("excluded", g["origin"], what)
    f.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
