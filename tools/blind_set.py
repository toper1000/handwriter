"""Build a blind-test set: crops of real ink and of rendered ink on the same blank paper.

The "real" crops are whole ink layers of real pages (extracted once, untouched: the writer's
own layout, spacing and shapes) composited onto a blank photo by the same compositor that
writes the renders.  Paper, grid, light and camera are therefore identical in both classes and
only the writing itself differs.

usage: python -m tools.blind_set [seed]         formulas -> out/blind/NN.png and out/blind/key.json
       python -m tools.blind_set prose [seed]   running text (the template's page W1 against renders
                                                of a story) -> out/blind_prose/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.harvest import find_photo, prepare, template_photos  # noqa: E402
from handwriter.imageio import load_photo  # noqa: E402
from handwriter.ink import PPC, InkColour, PageRaster  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import page_geometry  # noqa: E402
from handwriter.preview import lib_colour  # noqa: E402
from handwriter.render import composite, save_like  # noqa: E402

OUT = ROOT / "out" / "blind"
W, H = 1500, 460  # crop size in photo pixels


def transplant(sample: str, blank: str, lib: Library) -> Path:
    """The ink layer of a real page on a blank photo, saved like a render."""
    target = OUT / "full" / f"real_{sample}_on_{blank}.jpg"
    made_from = places.current().cache / f"{sample}.prep.npz"
    # (kept between runs, but never older than the prepared page or the code that writes it: a
    # transplant made before a fix of the extraction or of the compositor would be judged as "real")
    newest = max([made_from.stat().st_mtime if made_from.exists() else 0.0]
                 + [(ROOT / "handwriter" / f).stat().st_mtime for f in ("render.py", "grid.py", "ink.py")])
    if target.exists() and target.stat().st_mtime > newest:
        return target
    prep = prepare(sample)
    bpath = find_photo(blank)
    photo = load_photo(bpath)
    geom = page_geometry(bpath, photo)
    amount = prep.amount  # exactly as extracted from the real photo: no rescaling, no sharpening
    if sample in template_photos():
        # a template page is photographed with its fold and edges: only what was recognised as
        # writing is carried over, and not the page code in its first row
        code = [c.id for c in prep.comps.values() if c.line == 0]
        amount = np.where((prep.labels > 0) & ~np.isin(prep.labels, code), amount, 0.0)
    # the sample's writing area starts at its own left edge; put it at the blank's
    cols = np.where((amount > 0.6).sum(0) > 4)[0]
    left_u = prep.u0 + cols.min() / PPC
    rows = np.where((amount > 0.6).sum(1) > 4)[0]
    top_v = prep.v0 + rows.min() / PPC
    du = geom.text_left - left_u + 0.2
    dv = round(geom.first_base - 1.0 - top_v)
    canvas = PageRaster(amount.astype(np.float32), prep.u0 + du, prep.v0 + dv, PPC)
    colour = InkColour.from_json(lib.colour["pages"][sample])  # the colour this ink had in its own photo
    out8 = composite(photo.rgb, geom.grid, canvas, colour, soften=0.0)
    save_like(photo, out8, target)
    return target


def crops_of(path: Path, blank: str, rows: list[float]) -> list[Image.Image]:
    """Crops of a full page image centred on the given page rows (v, cells)."""
    geom = page_geometry(find_photo(blank))
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    out = []
    for v in rows:
        x, y = geom.grid.to_px(0.5 * (geom.text_left + geom.text_right) - 4.0, v)
        x, y = int(x), int(y)
        out.append(im.crop((x - W // 2, y - H // 2, x + W // 2, y + H // 2)))
    return out


def main() -> None:
    global OUT
    args = sys.argv[1:]
    prose = bool(args) and args[0] == "prose"
    if prose:
        args = args[1:]
        OUT = ROOT / "out" / "blind_prose"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "full").mkdir(exist_ok=True)
    lib = Library.load(places.current().library)
    rng = np.random.default_rng(int(args[0]) if args else 2026)
    items: list[tuple[str, str, Image.Image]] = []
    if prose:
        # running text: the writer's own page of prose (W1) against renders of another text
        # (out/show/story.jpg on blank-1 and out/show/story-2.jpg on blank-2, made beforehand)
        real = [("W1", "blank-1", [8.0, 14.0, 24.0]), ("W1", "blank-2", [10.0, 18.0, 26.0])]
        rendered = [("story.jpg", "blank-1", [9.0, 17.0, 27.0]), ("story-2.jpg", "blank-2", [11.0, 21.0, 29.0])]
    else:
        real = [("sample-7", "blank-1", [9.0, 27.0]), ("sample-4", "blank-2", [9.0, 21.0]),
                ("sample-5", "blank-1", [15.0]), ("sample-6", "blank-2", [11.0])]
        rendered = [("calculus-A.jpg", "blank-1", [9.0, 27.0]), ("calculus-B.jpg", "blank-2", [13.0, 21.0]),
                    ("probability_p1.jpg", "blank-2", [24.0]), ("constructs_p1.jpg", "blank-1", [19.0])]
    missing = [name for name, _, _ in rendered if not (ROOT / "out" / "show" / name).exists()]
    if missing:
        # (out/show was cleared on 2026-12-01: it holds Variant 4 only)
        raise SystemExit("the renders this test compares with are not in out/show: " + ", ".join(missing)
                         + "\nmake them first:  bash out/render_a.sh   (calculus-A/B, constructs, probability)"
                         + "\n  and  python -m handwriter render input/solutions/story.txt --page input/blank/blank-1.jpg"
                           " --seed 11 --name story --out out/show   (and the same text with --page input/blank/blank-2.jpg --seed 5 --name story-2)")
    for sample, blank, rows in real:
        p = transplant(sample, blank, lib)
        for c in crops_of(p, blank, rows):
            items.append(("real", f"{sample} on {blank}", c))
    for name, blank, rows in rendered:
        for c in crops_of(ROOT / "out" / "show" / name, blank, rows):
            items.append(("rendered", name, c))
    order = rng.permutation(len(items))
    key = {}
    for old in OUT.glob("[0-9][0-9].png"):
        old.unlink()
    for n, i in enumerate(order, 1):
        kind, src, img = items[int(i)]
        img.save(OUT / f"{n:02d}.png")
        key[f"{n:02d}"] = {"kind": kind, "source": src}
    (OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(len(items), "crops;", sum(k["kind"] == "real" for k in key.values()), "real")


if __name__ == "__main__":
    main()
