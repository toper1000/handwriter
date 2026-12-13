"""Review sheets for the letter cuts inside harvested words.

usage: python -m tools.word_sheets [options] [word or origin ...]      -> out/sheets/cuts_NN.png

  --page W3          only words of one page
  --flag             only words with a letter that fits its template badly
  --scale 0.55       size of the drawing (1.0 = raster pixels)
  --out DIR          where to write the sheets (default out/sheets)
  --per-sheet N      at most N words on a sheet
  --overrides FILE   draw the cuts listed in FILE (same format as harvest/wordcuts.txt) instead of the stored ones
  --listed           only the words listed in the overrides file
  --recut            compute the cuts again with the current code instead of using the stored ones
  --index            also write index.txt: which words are on which sheet

Every word is drawn upright (its slant removed) with its cuts (red), the letter each piece is
taken for (green) and a ruler in raster pixels measured from the left end of the ink.  A letter
whose piece does not look like the other instances of that letter has its mismatch printed in red.

To correct a word add a line to harvest/wordcuts.txt (then rebuild):

    W3/L4/2: 132 210 305 ...      (cut positions, pixels from the left end of the ink; one fewer
                                    than the word has letters, apostrophes not counted)
    sample-1/L15/0: -1            (the word must not be cut up: use it only as a whole)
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
from handwriter.preview import font, ink_to_rgb, lib_colour  # noqa: E402
from handwriter.wordcut import FIT_FLAG as FLAG  # noqa: E402
from handwriter.wordcut import cut_words, cuts_from, footprint, ink_span, upright  # noqa: E402


def read_overrides(path: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#")[0].strip()
        if not line or ":" not in line:
            continue
        key, vals = line.rsplit(":", 1)
        try:
            out[key.strip()] = [int(v) for v in vals.split() if v != "exact"]  # ("exact": set in the window)
        except ValueError:
            print(f"cannot read the line: {line}")
    return out


def tile_of(g, colour, scale: float, f, fs, over: dict[str, list[int]]) -> Image.Image:
    up, _ = upright(g)
    x0, x1 = cuts_from(g, up), ink_span(up)[1]
    rows = np.where((up > 0.3).any(1))[0]
    r0, r1 = max(0, int(rows.min()) - 6), min(up.shape[0], int(rows.max()) + 7)
    img = Image.fromarray(ink_to_rgb(up[r0:r1], colour))
    w, h = img.size
    img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    chars = [g.text[i] for i in footprint(g.text)]
    cuts = list(g.cuts) if len(g.cuts) == len(chars) - 1 else []
    source = g.meta.get("cuts", "")
    fit = g.meta.get("fit") or []
    note = ""
    if g.origin in over:
        new = over[g.origin]
        if new == [-1]:
            cuts, source, fit = [], "NOT TO BE CUT", []
        elif len(new) == len(chars) - 1 and all(b > a for a, b in zip(new, new[1:])):
            cuts, source, fit = list(new), "proposed", []
        else:
            note = f"  !! {len(new)} cuts given, {len(chars) - 1} needed, ascending"
    title = f"{g.text}  [{g.origin}] {source}{note}"
    tile = Image.new("RGB", (max(img.width + 16, int(9.5 * len(title)) + 16), img.height + 66), (255, 255, 255))
    tile.paste(img, (8, 36))
    d = ImageDraw.Draw(tile)
    d.text((8, 1), title, fill=(200, 0, 0) if note else (0, 0, 120), font=f)
    for x in range(0, (x1 - x0) + 30, 20):
        X = 8 + (x0 + x) * scale
        d.line([(X, 24), (X, 28 if x % 100 else 35)], fill=(110, 110, 110))
        if x % 100 == 0:
            d.text((X + 2, 20), str(x), fill=(110, 110, 110), font=fs)
    edges = [x0] + [x0 + c for c in cuts] + [x1]
    for c in cuts:
        X = 8 + (x0 + c) * scale
        d.line([(X, 36), (X, 36 + img.height)], fill=(235, 0, 0), width=1)
        d.text((X - 8, 37 + img.height), str(c), fill=(200, 0, 0), font=fs)
    if cuts or len(chars) == 1:
        for k, ch in enumerate(chars):
            X = 8 + 0.5 * (edges[k] + edges[k + 1]) * scale
            bad = k < len(fit) and fit[k] >= FLAG
            d.text((X - 5, 47 + img.height), ch, fill=(0, 120, 0), font=f)
            if bad:
                d.text((X + 6, 51 + img.height), f"{fit[k]:.1f}", fill=(230, 0, 0), font=fs)
    elif len(chars) > 1:
        d.text((8, 47 + img.height), "NOT CUT", fill=(230, 0, 0), font=f)
    return tile


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]

    def opt(name: str, default, cast=str):
        if name in args:
            i = args.index(name)
            v = cast(args[i + 1])
            del args[i:i + 2]
            return v
        return default

    def flag(name: str) -> bool:
        if name in args:
            args.remove(name)
            return True
        return False

    page = opt("--page", None)
    scale = opt("--scale", 0.55, float)
    out = Path(opt("--out", str(ROOT / "out" / "sheets")))
    per_sheet = opt("--per-sheet", 10 ** 6, int)
    over_file = opt("--overrides", None)
    recut, only_flagged, listed, index = flag("--recut"), flag("--flag"), flag("--listed"), flag("--index")
    only = set(args)
    over = read_overrides(Path(over_file)) if over_file else {}
    lib = Library.load(places.current().library)
    if recut:
        log: list[str] = []
        cut_words(lib, log=log)
        print("\n".join(log))
    colour = lib_colour(lib)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("cuts_*.png"):
        old.unlink()
    words = sorted((g for gs in lib.words.values() for g in gs if len(footprint(g.text)) > 1),
                   key=lambda g: (g.origin.split("/")[0], int(g.origin.split("/")[1][1:]), int(g.origin.split("/")[2])))
    if page:
        words = [g for g in words if g.origin.startswith(page + "/")]
    if only:
        words = [g for g in words if g.text in only or g.origin in only]
    if only_flagged:
        words = [g for g in words if max(g.meta.get("fit") or [0]) >= FLAG]
    if listed:
        known = {g.origin for g in words}
        for key in over:
            if key not in known:
                print(f"!! {key}: there is no such word (check the name)")
        words = [g for g in words if g.origin in over]
    f, fs = font(17), font(11)
    W, H = 1900, 1480
    sheets: list[tuple[Image.Image, list]] = []
    cur, names, x, y, row_h = Image.new("RGB", (W, H), (255, 255, 255)), [], 0, 0, 0

    def close() -> None:
        nonlocal cur, names, x, y, row_h
        if names:
            sheets.append((cur.crop((0, 0, W, y + row_h)), names))
        cur, names, x, y, row_h = Image.new("RGB", (W, H), (255, 255, 255)), [], 0, 0, 0

    for g in words:
        t = tile_of(g, colour, scale, f, fs, over)
        if x + t.width > W:
            x, y, row_h = 0, y + row_h + 8, 0
        if y + t.height > H or len(names) >= per_sheet:
            close()
        cur.paste(t, (x, y))
        names.append(g)
        x += t.width + 14
        row_h = max(row_h, t.height)
    close()
    lines = []
    for i, (s, gs) in enumerate(sheets, 1):
        s.save(out / f"cuts_{i:02d}.png")
        lines.append(f"cuts_{i:02d}.png")
        lines += [f"  {g.origin}  {g.text}  ({len(footprint(g.text))} letters, {len(footprint(g.text)) - 1} cuts)" for g in gs]
    if index:
        (out / "index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(words), "words on", len(sheets), "sheets in", out)


if __name__ == "__main__":
    main()
