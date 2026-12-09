"""Alignment of a written template page with its known text.

  python -m tools.template_align propose W2 [W3 ...]   harvest/hints/<page>.txt + prepared page -> harvest/<page>.txt
  python -m tools.template_align sheet   W2 [W3 ...]   harvest/<page>.txt -> out/harvest/<page>/align_*.png
  python -m tools.template_align lint    W2 [W3 ...]   assignments that deserve a second look

On a template page the text of every row is known, so the blobs of ink do not have to be read:
they only have to be distributed over the words and marks of the row.  ``propose`` does that
(blobs are ordered along the row in an upright frame, split into the row's space-separated chunks
by widths and gaps, and inside a chunk the marks take their blobs from the ends).  The result is
an ordinary alignment file (see harvest/README.md) that is then checked by eye on the sheets of
``sheet`` and corrected by hand; after that it is the truth and ``propose`` is not run again
(it refuses to overwrite an existing file unless ``--force`` is given).

Hints (``harvest/hints/<page>.txt``): ``L<k>: text of the row as written``; ``~`` stands for
something crossed out (one or more blobs, they become junk).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.harvest import PagePrep, load_alignment, prepare  # noqa: E402
from handwriter.wordcut import SLANT, WIDTH  # noqa: E402

from tools.harvest_cli import PALETTE, font, show_label  # noqa: E402

_CHUNK_TOK = re.compile(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*|.", re.S)
UNIT = 0.85  # cells: width of the letter "и" in this hand (recalibrated per page)
MARK_W = {",": 0.2, ".": 0.15, ":": 0.2, ";": 0.25, "!": 0.3, "?": 0.5, "(": 0.35, ")": 0.35, "…": 0.7, "«": 0.4,
          "»": 0.4, "—": 0.9, "–": 0.9, "№": 1.3}


def tokens_of(chunk: str) -> list[str]:
    return [m.group(0) for m in _CHUNK_TOK.finditer(chunk)]


def is_word(tok: str) -> bool:
    return tok[0].isalpha()


def expected_width(chunk: str, unit: float) -> float:
    w = 0.0
    for tok in tokens_of(chunk):
        if is_word(tok):
            w += sum(WIDTH.get(ch.lower(), 1.0) * (1.3 if ch.isupper() else 1.0) for ch in tok) * unit
        elif tok.isdigit():
            w += 0.55
        else:
            w += MARK_W.get(tok, 0.3) + 0.08
    return w


class Blob:
    def __init__(self, prep: PagePrep, cid: int, base: float):
        c = prep.comps[cid]
        self.id = cid
        sub = prep.labels[c.y0:c.y1, c.x0:c.x1] == cid
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            ys, xs = np.array([0]), np.array([0])
        xu = (xs + c.x0) + SLANT * ((ys + c.y0) - base)  # ink above the baseline moves left
        ppc = prep.ppc
        self.l = float(xu.min()) / ppc
        self.r = float(xu.max() + 1) / ppc
        self.c = float(xu.mean()) / ppc
        self.top = (c.y0 - base) / ppc  # cells relative to the baseline (negative = above)
        self.bot = (c.y1 - base) / ppc
        self.h = (c.y1 - c.y0) / ppc
        self.area = c.area
        self.peak = c.peak
        # a thin upright line is not handwriting (this hand leans): it is a piece of the fold
        # (or of the edge of the sheet)
        self.fold = ((c.x1 - c.x0) < 0.14 * ppc and self.h > 0.5) or ((c.x1 - c.x0) < 0.25 * ppc and self.h > 0.9)

    @property
    def body(self) -> bool:
        """Does it stand in the band of small letters (and is not a dot, an accent or a comma)?"""
        return self.top < -0.25 and self.bot > -0.35 and self.h > 0.3


def row_blobs(prep: PagePrep, line: int) -> list[Blob]:
    base = (prep.lines[line] - prep.v0) * prep.ppc + 0.3 * prep.ppc
    bl = [Blob(prep, c.id, base) for c in prep.comps.values() if c.line == line]
    bl.sort(key=lambda b: b.c)
    return bl


def split_row(blobs: list[Blob], chunks: list[str], unit: float) -> list[tuple[int, int]] | None:
    """Distribute consecutive blobs over the chunks: (first, last + 1) per chunk."""
    n, m = len(blobs), len(chunks)
    if n < m:
        return None
    INF = 1e9
    exp = [None if ch == "~" else expected_width(ch, unit) for ch in chunks]
    # span and internal gaps of blobs i..j-1
    def piece(i: int, j: int) -> tuple[float, float, float]:
        bs = blobs[i:j]
        left = min(b.l for b in bs)
        right = max(b.r for b in bs)
        gap = 0.0
        reach = None
        for b in sorted((b for b in bs if b.body), key=lambda b: b.l):
            if reach is not None:
                gap = max(gap, b.l - reach)
            reach = b.r if reach is None else max(reach, b.r)
        return left, right, gap
    cache: dict[tuple[int, int], tuple[float, float, float]] = {}
    best = np.full((m + 1, n + 1), INF)
    back = np.zeros((m + 1, n + 1), int)
    best[0, 0] = 0.0
    for j in range(1, m + 1):
        for i1 in range(j, n - (m - j) + 1):
            for i0 in range(j - 1, i1):
                if best[j - 1, i0] >= INF or i1 - i0 > 14:
                    continue
                key = (i0, i1)
                if key not in cache:
                    cache[key] = piece(i0, i1)
                left, right, gap = cache[key]
                cost = 0.0
                e = exp[j - 1]
                if e is None:
                    cost += 0.4
                else:
                    cost += ((right - left - e) / (0.3 * e + 0.5)) ** 2
                    if gap > 0.4:
                        cost += 4.0 * (gap - 0.4) / 0.3
                if j > 1:
                    pl, pr, _ = cache[(back[j - 1, i0], i0)]
                    between = left - pr
                    if between < 0.3:
                        cost += 2.0 + 8.0 * (0.3 - between)
                c = best[j - 1, i0] + cost
                if c < best[j, i1]:
                    best[j, i1] = c
                    back[j, i1] = i0
    if best[m, n] >= INF:
        return None
    out = []
    i1 = n
    for j in range(m, 0, -1):
        i0 = int(back[j, i1])
        out.append((i0, i1))
        i1 = i0
    return out[::-1]


def split_chunk(blobs: list[Blob], chunk: str) -> list[tuple[str, list[int]]]:
    """Blobs of one chunk -> (token, blob ids) in reading order."""
    toks = tokens_of(chunk)
    rest = list(blobs)
    got: dict[int, list[int]] = {}

    # what the strokes of a mark look like (cells; top / bot are relative to the baseline, negative = above)
    def low(b: Blob) -> bool:  # comma, full stop, a stroke of an opening (low) quotation mark
        return b.h < 0.5 and b.top > -0.38 and (b.r - b.l) < 0.6

    def mid(b: Blob) -> bool:  # the upper dot of a colon or semicolon
        return b.h < 0.32 and -0.85 < 0.5 * (b.top + b.bot) < -0.2 and (b.r - b.l) < 0.5

    def high(b: Blob) -> bool:  # a stroke of a closing (high) quotation mark
        return b.h < 0.6 and b.bot < -0.45 and (b.r - b.l) < 0.6

    def tall(b: Blob) -> bool:  # bracket, the stem of ! or ?
        return b.h > 0.55 and (b.r - b.l) < 0.75

    def flat(b: Blob) -> bool:  # dash
        return b.h < 0.35 and (b.r - b.l) > 0.45

    def anything(b: Blob) -> bool:
        return True

    # mark -> (what each of its strokes looks like, how many of them may be missing because they ran together)
    shapes = {",": ([low], 0), ".": ([low], 0), "…": ([low, low, low], 2), ":": ([low, mid], 1), ";": ([low, mid], 1),
              "»": ([high, high], 1), "«": ([low, low], 1), "!": ([tall, low], 1), "?": ([tall, low], 1),
              "(": ([tall], 0), ")": ([tall], 0), "—": ([flat], 0), "–": ([flat], 0)}

    def take(k: int, tok: str, from_left: bool) -> None:
        want, optional = shapes.get(tok, ([anything], 0))
        keep = 1 if any(is_word(t) or t == "№" for t in toks) else 0  # blobs that must be left for the word
        window = rest[:5] if from_left else rest[-5:][::-1]  # nearest to the edge first
        chosen: list[Blob] = []
        for pred in want:
            if len(rest) - len(chosen) <= keep:
                break
            hit = next((b for b in window if b not in chosen and pred(b)), None)
            if hit is not None:
                chosen.append(hit)
        if len(chosen) < len(want) - optional or not chosen:
            # nothing looks right: fall back to the blob at the edge
            chosen = [b for b in window[:max(1, len(want) - optional)]][:max(len(rest) - keep, 0)] or chosen
        got[k] = [b.id for b in chosen]
        for b in chosen:
            rest.remove(b)

    flex = [k for k, t in enumerate(toks) if is_word(t)] or [k for k, t in enumerate(toks) if t == "№"]
    if not flex:
        # marks and digits only: fixed numbers from the left, the last token takes what is left
        for k, t in enumerate(toks[:-1]):
            take(k, t, True)
        got[len(toks) - 1] = [b.id for b in rest]
        return [(t, got.get(k, [])) for k, t in enumerate(toks)]
    f = flex[0]
    for k in range(len(toks) - 1, f, -1):
        take(k, toks[k], False)
    for k in range(0, f):
        take(k, toks[k], True)
    got[f] = [b.id for b in rest]
    return [(t, got.get(k, [])) for k, t in enumerate(toks)]


def read_hints(page: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for raw in (places.current().harvest / "hints" / f"{page}.txt").read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"L(\d+)\s*:\s*(.*)$", raw.strip())
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def propose(page: str, force: bool = False) -> list[str] | None:
    """Writes the alignment of the page; returns what deserves a look ("L7: ...") - None if the
    file exists and was left alone."""
    dst = places.current().harvest / f"{page}.txt"
    if dst.exists() and not force:
        print(f"{dst.name} exists: it is corrected by hand and is not overwritten (use --force to start over)")
        return None
    prep = prepare(page)
    hints = read_hints(page)
    unit = UNIT
    # Rows of the template that were not found on the photo (two rows taken for one, a row not
    # written, the foot of the page not in the picture): said in words - the rows that are there
    # are dealt out all the same, and the page can be put right in the window.  (Asking for a row
    # that is not there ended the analysis with "list index out of range".)
    found = len(prep.lines) - 1  # (row 0 is the page code)
    absent = [k for k in sorted(hints) if not 0 <= k < len(prep.lines)]
    missing = ([f"{found} rows of writing were found on the photo under the page code, the template has {max(hints)}: "
                f"rows from the first place where they differ are taken for the row before or after them - "
                f"look at the rows from the top and say what each of them holds"] if absent else [])
    hints = {k: v for k, v in hints.items() if k not in absent}
    rows = {k: row_blobs(prep, k) for k in sorted(hints)}
    # where the rows start: what lies clearly to the left of that is the fold, not writing
    starts = [min(b.l for b in bl if b.area >= 600 and not b.fold) for bl in rows.values()
              if any(b.area >= 600 and not b.fold for b in bl)]
    page_left = float(np.median(starts)) if starts else -1e9
    for attempt in range(2):
        lines, junk, ratios, notes = [], [], [], []
        for k in sorted(hints):
            chunks = hints[k].split()
            blobs = rows[k]
            big = [b for b in blobs if b.area >= 300 and not b.fold]

            def lonely(b: Blob) -> bool:
                """A speck far from any writing."""
                return b.area < 150 and all(max(o.l - b.r, b.l - o.r) > 1.2 for o in big)
            dust = [b for b in blobs if (b.area < 55 and b.peak < 0.9) or b.fold or b.r < page_left - 0.8
                    or b.bot < -1.6 or lonely(b)]
            blobs = [b for b in blobs if b not in dust]
            junk += [b.id for b in dust]
            seg = split_row(blobs, chunks, unit)
            if seg is None:
                notes.append(f"L{k}: {len(blobs)} blobs cannot be distributed over {len(chunks)} chunks")
                continue
            parts = []
            for ch, (i0, i1) in zip(chunks, seg):
                bs = blobs[i0:i1]
                if ch == "~":
                    junk += [b.id for b in bs]
                    continue
                w = max(b.r for b in bs) - min(b.l for b in bs)
                e = expected_width(ch, unit)
                if len(ch) >= 4:
                    ratios.append(w / e)
                if not (0.6 < w / e < 1.6):
                    notes.append(f"L{k}: {ch!r} is {w:.1f} cells wide, expected {e:.1f}")
                for tok, ids in split_chunk(bs, ch):
                    if not ids:
                        notes.append(f"L{k}: no blob left for {tok!r} in {ch!r}")
                    parts.append(f"{tok}@{'+'.join(map(str, sorted(ids))) if ids else '-'}")
            lines.append(f"L{k}: " + " ".join(parts))
        if ratios and attempt == 0:
            unit = UNIT * float(np.median(ratios))
    notes = missing + notes
    head = [f"# {page}: proposed by tools/template_align.py from harvest/hints/{page}.txt, then checked and corrected by hand",
            f"# (letter unit {unit:.2f} cells)"]
    text = "\n".join(head + lines + (["J: " + " ".join(map(str, sorted(junk)))] if junk else [])) + "\n"
    dst.write_text(text, encoding="utf-8", newline="\n")
    print(f"{page}: {len(lines)} rows written to {dst.name}; letter unit {unit:.2f} cells; {len(junk)} junk blobs")
    for nmsg in notes:
        print("  NOTE", nmsg)
    return notes


def sheet(page: str, rows_per_image: int = 7, view: float = 48 / 128) -> None:
    """All aligned rows of a page, every token in its own colour with its text underneath."""
    prep = prepare(page)
    al = load_alignment(places.current().harvest / f"{page}.txt")
    out_dir = places.current().work / page
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("align_*.png"):
        old.unlink()
    ppc = prep.ppc
    H, W = prep.amount.shape
    f = font(15)
    tiles = []
    for ln in al.lines:
        vc = prep.lines[ln.line]
        y0 = int(np.clip((vc - 1.75 - prep.v0) * ppc, 0, H - 1))
        y1 = int(np.clip((vc + 1.55 - prep.v0) * ppc, y0 + 1, H))
        colour_of: dict[int, tuple] = {}
        texts = []
        for k, leaf in enumerate(ln.leaves):
            col = PALETTE[k % len(PALETTE)]
            ids = [c for c in (leaf.comps or []) if c in prep.comps]
            for c in ids:
                colour_of[c] = col if c not in colour_of else (0, 0, 0)
            if ids:
                x = min(prep.comps[c].x0 for c in ids)
                texts.append((x, show_label(leaf), col))
        lab = prep.labels[y0:y1]
        a = prep.amount[y0:y1]
        strength = np.clip(a / 1.1, 0.0, 1.0)[..., None]
        lut = np.full((int(prep.labels.max()) + 1, 3), 150, np.float32)
        for c in prep.comps.values():
            if c.id in colour_of:
                lut[c.id] = colour_of[c.id]
            elif c.id in al.junk:
                lut[c.id] = (205, 205, 205)
            elif c.line == ln.line:
                lut[c.id] = (255, 0, 0)
        img = (255 * (1 - strength) + lut[lab] * strength)
        img[lab == 0] = 255
        tile = Image.fromarray(img.astype(np.uint8)).resize((int(W * view), int((y1 - y0) * view)), Image.LANCZOS)
        full = Image.new("RGB", (tile.width, tile.height + 22), (255, 255, 255))
        full.paste(tile, (0, 0))
        d = ImageDraw.Draw(full)
        d.text((2, 2), f"L{ln.line}", fill=(120, 120, 120), font=f)
        last_x = -100
        for x, text, col in sorted(texts):
            X = max(int(x * view), last_x + 4)
            d.text((X, tile.height + 1), text, fill=col, font=f)
            last_x = X + int(d.textlength(text, font=f))
        tiles.append(full)
    for i in range(0, len(tiles), rows_per_image):
        part = tiles[i:i + rows_per_image]
        img = Image.new("RGB", (max(t.width for t in part), sum(t.height for t in part)), (255, 255, 255))
        y = 0
        for t in part:
            img.paste(t, (0, y))
            y += t.height
        fn = out_dir / f"align_{i // rows_per_image + 1}.png"
        img.save(fn)
        print(fn)


def lint(page: str) -> int:
    """Assignments that deserve a second look: a speck inside a word, a word with more or fewer
    dots than its letters have, a punctuation mark of an unlikely size."""
    prep = prepare(page)
    al = load_alignment(places.current().harvest / f"{page}.txt")
    ppc = prep.ppc
    n = 0
    tiles: list[Image.Image] = []
    for ln in al.lines:
        base = (prep.lines[ln.line] - prep.v0) * ppc + 0.3 * ppc
        for leaf in ln.leaves:
            cs = [prep.comps[c] for c in (leaf.comps or []) if c in prep.comps]
            if not cs:
                continue
            said = []
            if leaf.label == "word":
                big = max(c.area for c in cs)
                marks = [c for c in cs if c.y1 <= base - 0.5 * ppc and c.area < 0.3 * big]
                specks = [c for c in cs if c not in marks and c.area < 160]
                want = sum({"і": 1, "й": 1, "Й": 1, "ї": 2, "Ї": 2}.get(ch, 0) for ch in leaf.text) \
                    + sum(leaf.text.count(a) for a in "'ʼ’")
                least = want - leaf.text.count("ї") - leaf.text.count("Ї")  # two dots may be one blob
                most = want + sum(leaf.text.count(ch) for ch in "ІбБГҐТП")  # letters with a detached stroke on top
                if specks:
                    said.append("small blob(s) low in the word: " + " ".join(str(c.id) for c in specks))
                if not (least <= len(marks) <= most):
                    said.append(f"{len(marks)} blob(s) above the letters, {least}..{most} expected: "
                                + " ".join(str(c.id) for c in marks))
            else:
                w = (max(c.x1 for c in cs) - min(c.x0 for c in cs)) / ppc
                h = (max(c.y1 for c in cs) - min(c.y0 for c in cs)) / ppc
                limits = {"comma": (0.6, 0.9), "period": (0.35, 0.35), "colon": (0.5, 0.9), "semicolon": (0.6, 1.1),
                          "ldots": (1.2, 0.4), "dash": (1.6, 0.4), "hyphen": (0.9, 0.4)}.get(leaf.label)
                if limits and (w > limits[0] or h > limits[1]):
                    said.append(f"{w:.2f} x {h:.2f} cells is large for it: " + " ".join(str(c.id) for c in cs))
            for s in said:
                n += 1
                print(f"{page} L{ln.line} {show_label(leaf)!r}: {s}")
            if said:
                flagged = {int(t) for s in said for t in s.split(":")[-1].split()}
                tiles.append(_lint_tile(prep, ln.line, leaf, cs, flagged))
    print(f"{page}: {n} thing(s) to look at")
    if tiles:
        W = 1800
        x = y = row_h = 0
        places = []
        for t in tiles:
            if x + t.width > W:
                x, y, row_h = 0, y + row_h + 6, 0
            places.append((x, y))
            x += t.width + 10
            row_h = max(row_h, t.height)
        img = Image.new("RGB", (W, y + row_h), (255, 255, 255))
        for t, p in zip(tiles, places):
            img.paste(t, p)
        fn = places.current().work / page / "lint.png"
        img.save(fn)
        print(fn)
    return n


def _lint_tile(prep: PagePrep, line: int, leaf, cs, flagged: set[int]) -> Image.Image:
    """The photo of a leaf next to its blobs: flagged ones red, its other blobs blue, the rest grey."""
    ppc = prep.ppc
    H, W = prep.amount.shape
    pad = int(0.7 * ppc)
    x0, x1 = max(0, min(c.x0 for c in cs) - pad), min(W, max(c.x1 for c in cs) + pad)
    y0, y1 = max(0, min(c.y0 for c in cs) - pad), min(H, max(c.y1 for c in cs) + pad)
    lab = prep.labels[y0:y1, x0:x1]
    a = prep.amount[y0:y1, x0:x1]
    strength = np.clip(a / 1.1, 0.0, 1.0)[..., None]
    lut = np.full((int(prep.labels.max()) + 1, 3), 170, np.float32)
    for c in cs:
        lut[c.id] = (230, 0, 0) if c.id in flagged else (40, 90, 220)
    ink = 255 * (1 - strength) + lut[lab] * strength
    ink[lab == 0] = 255
    k = 0.75
    size = (max(1, int((x1 - x0) * k)), max(1, int((y1 - y0) * k)))
    photo = Image.fromarray(prep.rgb[y0:y1, x0:x1]).resize(size, Image.LANCZOS)
    inked = Image.fromarray(ink.astype(np.uint8)).resize(size, Image.LANCZOS)
    title = f"L{line} {show_label(leaf)}  red: {' '.join(map(str, sorted(flagged))) or '-'}"
    tile = Image.new("RGB", (max(2 * size[0] + 6, 9 * len(title)), size[1] + 22), (255, 255, 255))
    tile.paste(photo, (0, 20))
    tile.paste(inked, (size[0] + 6, 20))
    ImageDraw.Draw(tile).text((2, 1), title, fill=(0, 0, 0), font=font(15))
    return tile


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2 or args[0] not in ("propose", "sheet", "lint"):
        print(__doc__)
        return 2
    for page in args[1:]:
        if args[0] == "propose":
            propose(page, force="--force" in sys.argv)
        elif args[0] == "lint":
            lint(page)
        else:
            sheet(page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
