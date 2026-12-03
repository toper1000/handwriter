"""Letters of the written words that are unlike the other instances of their letter - before
they are cut out and used in other words:

    python -m tools.letter_audit [--sheet] [letter ...]     -> list (and out/sheets/letters_N.png)
    python -m tools.letter_audit --bars [ORIGIN:k ...]      -> out/sheets/bars_N.png

A written word is taken apart into its letters (``Source.labels``: which ink is whose).  A
letter that reads well inside its word may be no letter outside it: an «с» that hangs under the
bar of the «в» before it and is only a hook («помилився» -> «пострілу» without its «с»), an «а»
closed like an «о» because the pen was lifted («Харків» -> «меншо»), a «б» whose flag was given
to the next letter, an «ь» that carries the stem of a «к».  Such letters are found here by
measuring every instance against the others of the same letter:

  small   less than half the ink of a usual instance (a fragment)
  large   more than twice the ink (it carries a neighbour's stroke)
  low     its top stands half a letter lower than usual (a tall letter without its top)
  high    its top stands half a letter higher than usual (a stroke of a tall neighbour)

Listed with the word and its name; with ``--sheet`` every listed letter is drawn in red inside
its word.  What to do with one: look at it; if it is no letter on its own, strike it off or tie
it to its neighbour in ``harvest/badletters.txt`` (the word itself stays).  Not measured:
letters struck off or tied already, letters of words with bad cuts, and letters he wrote on
their own (the alphabet rows: a letter alone is written half as large again).

``--bars``: every в, ь, б inside a written word from which ``WordSynth._cut_bar`` takes the
stroke that ran on to the top of the next letter: as written | as it is used at a word end, what
was taken in red.  Look at ALL of them after any change of that rule - nothing of a letter may be
red (a version of the rule that followed the stroke into the bowl opened a dozen bowls and took
the stem of a leaning «ь»; no number showed it).  With ``ORIGIN:k`` only those, four times as large.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.preview import font  # noqa: E402
from handwriter.wordcut import XH  # noqa: E402
from handwriter.wordsynth import WordSynth  # noqa: E402

LEAST = 5  # instances of a letter needed to say what is usual


def measure(sources) -> dict[str, list[tuple]]:
    """letter -> [(ink, top over the line, source, index)] for every usable letter of every written word."""
    out: dict[str, list[tuple]] = defaultdict(list)
    for s in sources:
        try:
            s.load()
        except Exception:  # noqa: BLE001
            continue
        if not s.ok:
            continue
        lab = s.labels()
        for k in range(s.n):
            if k in s.bad or k in s.tied or k + 1 in s.tied or s.n == 1:
                continue
            own = (lab == k) & s.ink
            if s.marks is not None:
                own &= s.marks == 0  # (dots and breves apart: they come and go with the hand)
            area = int(own.sum())
            rows = np.flatnonzero(own.any(1))
            cols = np.flatnonzero(own.any(0))
            if not len(rows):
                out[s.chars[k]].append((0, 0.0, s, k))
                continue
            top = float(s.base_at(float(cols.mean())) - rows.min())
            out[s.chars[k]].append((area, top, s, k))
    return out


def outliers(table: dict[str, list[tuple]]) -> list[tuple]:
    found = []
    for ch, rows in table.items():
        if len(rows) < LEAST:
            continue
        area = np.array([r[0] for r in rows], float)
        top = np.array([r[1] for r in rows], float)
        ma, mt = float(np.median(area)), float(np.median(top))
        for a, t, s, k in rows:
            why = []
            if a < 0.5 * ma:
                why.append(f"small ({a / max(ma, 1):.2f} of the usual ink)")
            elif a > 2.0 * ma:
                why.append(f"large ({a / max(ma, 1):.2f} of the usual ink)")
            if t < mt - 0.5 * XH:
                why.append(f"low (top {t / XH:.2f} against {mt / XH:.2f} x-heights)")
            elif t > mt + 0.5 * XH and k > 0:  # (the first letter of a word is often written large)
                why.append(f"high (top {t / XH:.2f} against {mt / XH:.2f} x-heights)")
            if why:
                sev = max(abs(np.log(max(a, 1) / max(ma, 1))), abs(t - mt) / XH)
                found.append((sev, ch, s, k, "; ".join(why)))
    found.sort(key=lambda r: -r[0])
    return found


def tile(s, k: int, title: str) -> Image.Image:
    lab = s.labels()
    ink = np.clip(s.up / 1.3, 0, 1)
    rgb = np.full(ink.shape + (3,), 255.0, np.float32)
    grey = np.where(lab != k, ink, 0)[..., None]
    red = np.where(lab == k, ink, 0)[..., None]
    rgb = rgb * (1 - grey) + np.array([150, 150, 150], np.float32) * grey
    rgb = rgb * (1 - red) + np.array([200, 20, 20], np.float32) * red
    cols = np.flatnonzero((s.up > 0.05).any(0))
    rows = np.flatnonzero((s.up > 0.05).any(1))
    im = Image.fromarray(rgb[max(0, rows.min() - 6):rows.max() + 7, max(0, cols.min() - 6):cols.max() + 7].astype(np.uint8))
    out = Image.new("RGB", (max(im.width, 420), im.height + 34), "white")
    out.paste(im, (0, 34))
    d = ImageDraw.Draw(out)
    d.text((2, 2), title, fill=(0, 0, 0), font=font(13))
    return out


def bars(sources, only: set[str]) -> list[Image.Image]:
    """Before | after tiles of every bowl letter that loses a bar (``only``: "ORIGIN:k" names)."""
    from handwriter.wordsynth import BOWL, Unit
    zoom = 4 if only else 2
    tiles = []
    seen = 0
    for s in sources:
        try:
            s.load()
        except Exception:  # noqa: BLE001
            continue
        if not s.ok:
            continue
        for k in range(s.n - 1):
            if s.chars[k] not in BOWL or (only and f"{s.g.origin}:{k}" not in only):
                continue
            u = Unit(s, k, k + 1)
            if u.right is None or u.right.open:
                continue
            seen += 1
            img = s.piece(k, k + 1)
            before = img.copy()
            if WordSynth._cut_bar(img, s, u) is None:
                continue
            x0, x1 = int(max(0, s.edges[k] - 10)), int(min(img.shape[1], s.edges[k + 1] + 60))
            rows = np.flatnonzero((before[:, x0:x1] > 0.1).any(1))
            y0, y1 = max(0, int(rows.min()) - 8), int(rows.max()) + 9
            a = np.clip(before[y0:y1, x0:x1] / 1.3, 0, 1)
            b = np.clip(img[y0:y1, x0:x1] / 1.3, 0, 1)
            gone = np.clip(a - b, 0, 1)[..., None]
            rgb = np.full(a.shape + (3,), 255.0, np.float32)
            rgb = rgb * (1 - b[..., None]) + np.array([30, 30, 30], np.float32) * b[..., None]
            rgb = rgb * (1 - gone) + np.array([230, 60, 60], np.float32) * gone
            both = np.concatenate([255 * (1 - np.repeat(a[..., None], 3, 2)),
                                   np.full((a.shape[0], 8, 3), 200.0, np.float32), rgb], 1).astype(np.uint8)
            im = Image.fromarray(both)
            im = im.resize((im.width * zoom, im.height * zoom), Image.NEAREST)
            t = Image.new("RGB", (max(im.width, 300), im.height + 20), "white")
            t.paste(im, (0, 20))
            ImageDraw.Draw(t).text((2, 2), f"{s.chars[k]}[{k}] {s.text} {s.g.origin} {u.right.kind}"[:48],
                                   fill=(0, 0, 0), font=font(12))
            tiles.append(t)
            taken = int((before > 0.15).sum() - (img > 0.15).sum())
            print(f"«{s.chars[k]}» of «{s.text}» [{k}]  {s.g.origin}: {u.right.kind}, {taken} px taken")
    print(f"{seen} bowl letters inside written words; a bar taken from {len(tiles)}")
    return tiles


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--bars" in args:
        from handwriter.preview import pack_tiles
        lib = Library.load(places.current().library)
        ws = WordSynth(lib, np.random.default_rng(1))
        tiles = bars(ws.sources, {a for a in args if not a.startswith("--")})
        out_dir = ROOT / "out" / "sheets"
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in range(0, len(tiles), 12):
            f = out_dir / f"bars_{n // 12 + 1}.png"
            pack_tiles(tiles[n:n + 12], width=1900).save(f)
            print(f)
        return 0
    sheet = "--sheet" in args
    want = {a for a in args if not a.startswith("--")}
    lib = Library.load(places.current().library)
    ws = WordSynth(lib, np.random.default_rng(1))
    table = measure(ws.sources)
    found = [r for r in outliers(table) if not want or r[1] in want]
    for sev, ch, s, k, why in found:
        print(f"«{ch}» of «{s.text}» [{k}]  {s.g.origin}: {why}")
    letters = sum(len(v) for v in table.values())
    print(f"{letters} letters of {len(ws.sources)} written words measured; unlike the others of their letter: {len(found)}")
    if sheet and found:
        from handwriter.preview import pack_tiles
        out_dir = ROOT / "out" / "sheets"
        out_dir.mkdir(parents=True, exist_ok=True)
        tiles = [tile(s, k, f"{ch} [{k}] {s.text} {s.g.origin}: {why}"[:86]) for sev, ch, s, k, why in found]
        for n in range(0, len(tiles), 24):
            f = out_dir / f"letters_{n // 24 + 1}.png"
            pack_tiles(tiles[n:n + 24], width=1900).save(f)
            print(f)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
