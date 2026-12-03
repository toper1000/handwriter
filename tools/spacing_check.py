"""Re-synthesis measurement of spacing: lay out the text of real lines and compare widths.

For every aligned formula line of the sample pages the real width (extent of its ink) is
compared with the width the layout engine gives the same text, and the gaps between
neighbouring symbols are compared pair by pair (real gap vs laid-out gap).

usage: python -m tools.spacing_check [page ...]
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.build import _items  # noqa: E402
from handwriter.compose import Composer  # noqa: E402
from handwriter.harvest import load_alignment, prepare  # noqa: E402
from handwriter.inline import parse_inline  # noqa: E402
from handwriter.layout import C, assemble  # noqa: E402
from handwriter.library import Library, row_key  # noqa: E402
from handwriter.pipeline import make_hand  # noqa: E402


def clean_text(src: str) -> str:
    """The transcriptions put a space between all tokens; in text that would mean a word space.
    Write punctuation the way an input file does: attached to what precedes it."""
    import re

    return re.sub(r"\s+([,.;:)])", r"\1", src)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = sys.argv[1:] or ["sample-7", "sample-4", "sample-5", "sample-8", "sample-6"]
    lib = Library.load(places.current().library)
    hand = make_hand(lib, np.random.default_rng(0))
    comp = Composer(hand, hand.rng)
    rows = []
    real_gap: dict[str, list[float]] = defaultdict(list)
    mine_gap: dict[str, list[float]] = defaultdict(list)
    for page in pages:
        prep = prepare(page)
        al = load_alignment(places.current().harvest / f"{page}.txt")
        usage: dict[int, int] = defaultdict(int)
        for ln in al.lines:
            for leaf in ln.leaves:
                for c in set(leaf.comps or []):
                    usage[c] += 1
        for ln in al.lines:
            if any(l.label == "word" for l in ln.leaves) or len(ln.leaves) < 6:
                continue
            if sum(not l.comps for l in ln.leaves) > 0.12 * len(ln.leaves):
                continue
            items = _items(prep, ln, usage, al.contaminated)
            if len(items) < 5:
                continue
            real_w = (max(i.x1 for i in items) - min(i.x0 for i in items)) / C
            # real gaps between neighbours on the main row
            main = [i for i in items if row_key(i.leaf.path) == ()]
            for a, b in zip(main, main[1:]):
                real_gap[f"{a.leaf.label}>{b.leaf.label}"].append((b.x0 - a.x1) / C)
            widths = []
            for seed in range(3):
                hand.rng = comp.rng = np.random.default_rng(seed)
                hand.recent.clear()
                try:
                    atoms = comp.inline_atoms(parse_inline(clean_text(ln.clean)).segs)
                    box = assemble(hand, atoms)
                except Exception:  # noqa: BLE001
                    widths = []
                    break
                widths.append((max(k.x + k.g.w for k in box.inks) - min(k.x for k in box.inks)) / C)
                # laid-out gaps between consecutive top-level single glyphs
                singles = [a for a in atoms if a.box is not None and len(a.box.inks) == 1]
                pos = {}
                x = 0.0
                for k in box.inks:
                    pos[id(k.g)] = (k.x, k.x + k.g.w)
                for a, b in zip(atoms, atoms[1:]):
                    if a.box is None or b.box is None or len(a.box.inks) != 1 or len(b.box.inks) != 1:
                        continue
                    ga, gb = a.box.inks[0].g, b.box.inks[0].g
                    if id(ga) in pos and id(gb) in pos:
                        mine_gap[f"{a.last[0]}>{b.first[0]}"].append((pos[id(gb)][0] - pos[id(ga)][1]) / C)
            if widths:
                rows.append((page, ln.line, real_w, float(np.mean(widths)), len(ln.leaves)))
    ratio = np.array([r[3] / r[2] for r in rows])
    print(f"{len(rows)} lines; rendered width / real width: median {np.median(ratio):.3f}, mean {ratio.mean():.3f}, "
          f"10th-90th percentile {np.percentile(ratio, 10):.2f}-{np.percentile(ratio, 90):.2f}")
    for r in sorted(rows, key=lambda r: -r[3] / r[2])[:6]:
        print(f"   widest: {r[0]} L{r[1]}: real {r[2]:.1f}, rendered {r[3]:.1f} ({r[3] / r[2]:.2f})")
    print("pairs (n real, real median gap, laid-out median gap, difference):")
    out = []
    for key, rv in real_gap.items():
        mv = mine_gap.get(key)
        if mv and len(rv) >= 6 and len(mv) >= 6:
            out.append((len(rv), key, float(np.median(rv)), float(np.median(mv))))
    for n, key, r, m in sorted(out, key=lambda t: -(t[3] - t[2]) * t[0])[:22]:
        print(f"   {key:22s} n={n:3d}  real {r:+.2f}  mine {m:+.2f}  diff {m - r:+.2f}")
    tot_r = sum(np.median(real_gap[k]) * len(real_gap[k]) for _, k, _, _ in out)
    tot_m = sum(m * n for n, _, _, m in out)
    print(f"sum over these pairs: real {tot_r:.1f} cells, laid out {tot_m:.1f} cells")


if __name__ == "__main__":
    main()
