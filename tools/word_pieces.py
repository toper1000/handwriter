"""Which ink belongs to which letter of a written word, as the word assembly sees it.

usage: python -m tools.word_pieces [--scale 1.0] [--ruler] [--out FILE] word-or-origin [...]

Every instance of the given words is drawn upright with each letter's ink in its own colour
(dots and apostrophes take the colour of their letter; grey = an apostrophe), the baseline, and
under every boundary how the two letters meet there: J = one joining stroke (its extent is
drawn as a bar at its height), L = pen lifted, F = fused.  A crossed-out letter is one that
will not be reused (a dotted letter written without its dot).

``--ruler``: for moving a letter cut by hand.  A ruler along the top counts pixels from the left
end of the word's ink - the unit of ``harvest/wordcuts.txt`` - and every cut of the word is drawn
as a dotted line with its present value.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.preview import font  # noqa: E402
from handwriter.wordsynth import Source  # noqa: E402

PALETTE = [(214, 39, 40), (31, 119, 180), (44, 160, 44), (148, 0, 211), (255, 127, 14), (0, 139, 139),
           (140, 86, 75), (227, 26, 150)]


def tile(s: Source, scale: float, ruler: bool = False) -> Image.Image:
    s.load()
    lab = s.labels()
    H, W = s.up.shape
    strength = np.clip(s.up / 1.1, 0.0, 1.0)[..., None]
    col = np.full((H, W, 3), 150, np.float32)
    for k in range(s.n):
        col[lab == k] = PALETTE[k % len(PALETTE)]
    img = (255 * (1 - strength) + col * strength).astype(np.uint8)
    rows = np.where((s.up > 0.25).any(1))[0]
    r0, r1 = max(0, int(rows.min()) - 8), min(H, int(rows.max()) + 9)
    im = Image.fromarray(img[r0:r1]).resize((int(W * scale), int((r1 - r0) * scale)), Image.LANCZOS)
    f, fs = font(16), font(11)
    title = f"{s.text}  [{s.g.origin}]  q={s.g.quality:.2f}"
    out = Image.new("RGB", (max(im.width + 12, int(9 * len(title))), im.height + 62), (255, 255, 255))
    out.paste(im, (6, 22))
    d = ImageDraw.Draw(out)
    d.text((6, 2), title, fill=(0, 0, 120), font=f)
    y_of = lambda y: 22 + (y - r0) * scale
    x_of = lambda x: 6 + x * scale
    d.line([(x_of(s.edges[0]), y_of(s.base_at(s.edges[0]))), (x_of(s.edges[-1]), y_of(s.base_at(s.edges[-1])))],
           fill=(120, 120, 120))
    for k in range(1, s.n):
        b = s.bounds[k]
        X = x_of(b.cut)
        d.line([(X, 22 + im.height), (X, 30 + im.height)], fill=(0, 0, 0))
        d.text((X - 4, 30 + im.height), b.kind[0].upper() + ("'" if k in s.apos else ""), fill=(0, 0, 0), font=fs)
        if b.kind == "join":
            ya = y_of(s.base_at(b.xa) - b.ys[0])
            yb = y_of(s.base_at(b.xb) - b.ys[-1])
            d.line([(x_of(b.xa), ya), (x_of(b.xb), yb)], fill=(0, 0, 0), width=1)
            d.ellipse([x_of(b.xa) - 2, ya - 2, x_of(b.xa) + 2, ya + 2], outline=(0, 0, 0))
            d.ellipse([x_of(b.xb) - 2, yb - 2, x_of(b.xb) + 2, yb + 2], outline=(0, 0, 0))
        elif b.kind == "lift" and b.xb > b.xa:
            d.text((X + 6, 30 + im.height), str(b.xb - b.xa), fill=(120, 120, 120), font=fs)
    for k, ch in enumerate(s.chars):
        X = x_of(0.5 * (s.edges[k] + s.edges[k + 1]))
        d.text((X - 5, 42 + im.height), ch, fill=PALETTE[k % len(PALETTE)], font=f)
        if k in s.bad:
            d.line([(X - 8, 44 + im.height), (X + 10, 60 + im.height)], fill=(0, 0, 0), width=2)
    if ruler:
        from handwriter.wordcut import cuts_from, ink_span
        x0, x1 = cuts_from(s.g, s.up), ink_span(s.up)[1]
        for c in range(0, x1 - x0 + 1, 10):
            X = x_of(x0 + c)
            d.line([(X, 22), (X, 22 + (9 if c % 50 == 0 else 4))], fill=(0, 0, 0))
            if c % 50 == 0:
                d.text((X + 2, 22), str(c), fill=(0, 0, 0), font=fs)
        for c in s.g.cuts:
            X = x_of(x0 + c)
            for yy in range(34, 22 + im.height, 6):
                d.line([(X, yy), (X, yy + 2)], fill=(0, 0, 0))
            d.text((X + 2, 34), str(c), fill=(200, 0, 0), font=fs)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    scale = 1.0
    out = ROOT / "out" / "sheets" / "word_pieces.png"
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    if "--out" in args:
        i = args.index("--out")
        out = Path(args[i + 1])
        del args[i:i + 2]
    ruler = "--ruler" in args
    if ruler:
        args.remove("--ruler")
    lib = Library.load(places.current().library)
    tiles = []
    for gs in lib.words.values():
        for g in gs:
            if g.text in args or g.origin in args:
                s = Source(g, 0)
                if not s.ok:
                    print(g.text, g.origin, "is not cut into letters")
                    continue
                tiles.append(tile(s, scale, ruler))
    if not tiles:
        print("no such words")
        return
    W = 1800
    x = y = row_h = 0
    spots = []
    for t in tiles:
        if x + t.width > W:
            x, y, row_h = 0, y + row_h + 10, 0
        spots.append((x, y))
        x += t.width + 14
        row_h = max(row_h, t.height)
    sheet = Image.new("RGB", (W, y + row_h + 4), (255, 255, 255))
    for t, p in zip(tiles, spots):
        sheet.paste(t, p)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
