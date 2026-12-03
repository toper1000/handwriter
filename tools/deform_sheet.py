"""What the option "no two the same" (handwriter/deform.py) does to a glyph, to look at:

    python -m tools.deform_sheet [--strength 1.0] [--copies 5] [--seed N] [--name X] [--no-overlay] word|label ...

For every word (a written word of the library, else assembled from pieces) or symbol label
("5", "x", "eq" ...) one row: the glyph as it is stored, then ``--copies`` copies each bent by a
field of its own - nothing else is varied here (no size, lean or place of the page), so what
differs IS the deformation - and at the end two of the copies laid on each other, one red and
one blue: where both have ink it is dark, where only one has, its colour shows.

    -> out/sheets/deform_<name>.png

To judge: (1) every copy reads as the same word in the same hand, none looks pulled or squashed;
(2) no two copies coincide (the overlay shows colour all along the word); (3) every join that is
closed in the stored glyph is closed in every copy, every dot is over its letter; (4) the
strokes are as crisp as in the stored glyph (the field rides in the one resampling of the stamp).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.deform import Deform  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.preview import font  # noqa: E402
from handwriter.render import _stamp  # noqa: E402


def glyph_for(lib: Library, ws, name: str):
    if name in lib.words and lib.words[name]:
        return lib.words[name][0], "written"
    for level in (0, 1):
        gs = lib.by_label.get((name, level))
        if gs:
            return gs[0], "symbol"
    g, _ = ws.make(name)
    return g, "assembled"


def stamped(g, warp=None, pad: int = 60) -> np.ndarray:
    """The glyph alone on a canvas, upright and at its size, through ``warp`` if given."""
    h, w = g.a.shape
    canvas = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    _stamp(canvas, g.a, g.ox, g.oy, pad + g.ox, pad + g.oy, 1.0, 1.0, 0.0, 0.0, 1.0, warp)
    return canvas


def steepness(a: np.ndarray) -> float:
    """How steep the edges of the strokes are: the upper end of the gradient of the ink."""
    gy, gx = np.gradient(a)
    g = np.hypot(gx, gy)
    return float(np.percentile(g[g > 0.02], 90)) if (g > 0.02).any() else 0.0


def parts(a: np.ndarray) -> int:
    """In how many pieces the ink is (as ``WordSynth._parts``): a join that opens adds one."""
    from handwriter.wordsynth import WordSynth
    return WordSynth._parts(a)


def grey(a: np.ndarray) -> np.ndarray:
    v = 255.0 * (1.0 - np.clip(a / 1.4, 0, 1))
    return np.stack([v, v, v], -1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--copies", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="")
    ap.add_argument("--no-overlay", action="store_true", help="leave out the red and blue tile (sheets for a reader)")
    a = ap.parse_args(argv)
    from handwriter.wordsynth import WordSynth
    lib = Library.load(places.current().library)
    ws = WordSynth(lib, np.random.default_rng(a.seed))
    page = Deform(a.strength, a.seed).page(0)
    rows = []
    for name in a.names:
        g, how = glyph_for(lib, ws, name)
        if g is None:
            print(f"{name}: cannot be written")
            continue
        plain = stamped(g)
        copies = [stamped(g, page.field(g.a.shape[1], g.asc, g.desc, g.ox, small=bool(g.level))) for _ in range(a.copies)]
        one, two = (np.clip(c / 1.4, 0, 1) for c in copies[:2])
        over = np.stack([255 * (1 - two), 255 * (1 - np.maximum(one, two)), 255 * (1 - one)], -1)  # one red, two blue
        tiles = [grey(plain)] + [grey(c) for c in copies] + ([] if a.no_overlay else [over])
        gap = np.full((plain.shape[0], 6, 3), 235.0)
        per = max(1, 1900 // (plain.shape[1] + 6))  # tiles in a line of the sheet
        lines = []
        for i in range(0, len(tiles), per):
            line = np.concatenate([p for t in tiles[i:i + per] for p in (t, gap)][:-1], 1)
            lines.append(np.pad(line, ((0, 0), (0, per * (plain.shape[1] + 6) - 6 - line.shape[1]), (0, 0)), constant_values=255.0))
        strip = np.concatenate(lines, 0).astype(np.uint8)
        diff = [float(np.abs(c - plain)[(c > 0.3) | (plain > 0.3)].mean()) for c in copies]
        print(f"{name} ({how}, {g.a.shape[1]} px): mean change of ink where there is ink {np.mean(diff):.2f} "
              f"(0 = identical); edges {np.mean([steepness(c) for c in copies]) / max(steepness(plain), 1e-6):.3f} "
              f"as steep as in the stored glyph; pieces of ink {parts(plain)} -> {[parts(c) for c in copies]}")
        im = Image.fromarray(strip)
        t = Image.new("RGB", (im.width, im.height + 18), "white")
        t.paste(im, (0, 18))
        ImageDraw.Draw(t).text((2, 1), f"{name} ({how}): stored | {a.copies} copies at strength {a.strength:g}" + ("" if a.no_overlay else " | two of them, red and blue"),
                               fill=(0, 0, 0), font=font(13))
        rows.append(t)
    if not rows:
        return 1
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    out = ROOT / "out" / "sheets" / f"deform_{a.name or a.names[0]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
