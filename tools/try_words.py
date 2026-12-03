"""Look at assembled words.

usage: python -m tools.try_words [--seed N] [--scale 0.6] [--out FILE] [--real] [--without W1,W2] word [word ...]

``--without`` leaves the words of the given pages out as sources (how would it come out if that
page had not been written?).

Every word is assembled from pieces of the writer's words (even when he wrote the word itself:
that instance is then not used, so the result can be compared with it) and drawn as it will be
written, with the pieces it was made of underneath.  ``--real`` draws the written instance of a
word next to the assembled one where there is one.  Without words a standard list is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.preview import lib_colour, pack_tiles, word_tile  # noqa: E402
from handwriter.wordsynth import WordSynth, describe_pieces  # noqa: E402

DEFAULT = ("кіт зошит ручку стіл стрибнув рудий заплющив очі посунься ласка поворухнувся хвилину нарешті позіхнув "
           "потягнувся кухню сторінку посередині залишився відбиток лапи замість підпису подумав дописав "
           "Уранці Тільки-но Довелося Нехай Посунься розв'язок п'ять").split()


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
    scale = opt("--scale", 0.6, float)
    out = Path(opt("--out", str(ROOT / "out" / "sheets" / "try_words.png"), str))
    without = tuple(p for p in opt("--without", "", str).split(",") if p)
    real = "--real" in args
    if real:
        args.remove("--real")
    words = args or list(DEFAULT)
    lib = Library.load(places.current().library)
    colour = lib_colour(lib)
    ws = WordSynth(lib, np.random.default_rng(seed), without=without)
    tiles = []
    for w in words:
        own = [g for g in lib.words.get(w, []) if not g.meta.get("assembled")]
        g, notes = ws.make(w, avoid=own[0] if own else None)
        if g is None:
            print(f"{w}: {'; '.join(notes)}")
            continue
        pieces = describe_pieces(g)
        print(f"{w} = {pieces}   seams: {' '.join(g.meta.get('seams', []))}")
        tiles.append(word_tile(g, colour, scale, w, pieces))
        if real and own:
            tiles.append(word_tile(own[0], colour, scale, f"{w} (written)", own[0].origin))
    sheet = pack_tiles(tiles)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
