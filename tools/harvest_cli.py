"""Tools for aligning a real page with its transcription.

  python -m tools.harvest_cli prep  <page>      cut the page into numbered line panels  -> out/harvest/<page>/
  python -m tools.harvest_cli check <page>      validate harvest/<page>.txt, draw what was assigned
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.harvest import Leaf, PagePrep, load_alignment, prepare  # noqa: E402
from handwriter.symbols import BY_LABEL  # noqa: E402



class _Out:
    """The work folder of the current library (was the constant out/harvest)."""

    def __truediv__(self, other):
        return places.current().work / other

    def __fspath__(self):
        return str(places.current().work)

    def __str__(self):
        return str(places.current().work)


OUT = _Out()
PALETTE = [(214, 39, 40), (31, 119, 180), (44, 160, 44), (148, 0, 211), (255, 127, 14), (0, 139, 139),
           (140, 86, 75), (227, 26, 150), (90, 90, 255), (120, 150, 0), (200, 100, 0), (0, 110, 60)]
SEG_CELLS = 27.0  # one panel per line where the line fits
OVERLAP = 1.5
VIEW = 80 / 128  # panels are drawn at 80 px per cell: a whole line fits one image


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def segments(prep: PagePrep, line: int) -> list[tuple[float, float]]:
    cs = [c for c in prep.comps.values() if c.line == line and c.area >= 150]
    if not cs:
        cs = [c for c in prep.comps.values() if c.line == line]
    if not cs:
        return []
    ua = float(prep.u(min(c.x0 for c in cs))) - 0.8
    ub = float(prep.u(max(c.x1 for c in cs))) + 0.8
    if ub - ua <= SEG_CELLS + 1.0:
        return [(ua, ub)]
    n = int(np.ceil((ub - ua - OVERLAP) / (SEG_CELLS - OVERLAP)))
    step = (ub - ua - OVERLAP) / n
    return [(ua + i * step, ua + i * step + step + OVERLAP) for i in range(n)]


def band(prep: PagePrep, line: int, ua: float, ub: float):
    vc = prep.lines[line]
    h, w = prep.amount.shape
    x0 = int(np.clip((ua - prep.u0) * prep.ppc, 0, w - 1))
    x1 = int(np.clip((ub - prep.u0) * prep.ppc, x0 + 1, w))
    y0 = int(np.clip((vc - 2.1 - prep.v0) * prep.ppc, 0, h - 1))
    y1 = int(np.clip((vc + 1.9 - prep.v0) * prep.ppc, y0 + 1, h))
    return x0, y0, x1, y1


def tinted(prep: PagePrep, box, colour_of) -> np.ndarray:
    """White panel with every component drawn in its colour (None -> grey)."""
    x0, y0, x1, y1 = box
    a = prep.amount[y0:y1, x0:x1]
    lab = prep.labels[y0:y1, x0:x1]
    strength = np.clip(a / 1.1, 0.0, 1.0)[..., None]
    img = np.full(a.shape + (3,), 255, np.float32)
    ids = np.unique(lab)
    col = np.zeros((int(ids.max()) + 1, 3), np.float32)
    for i in ids:
        if i == 0:
            continue
        c = colour_of(int(i))
        col[i] = c if c is not None else (150, 150, 150)
    paint = col[lab]
    img = img * (1 - strength) + paint * strength
    img[lab == 0] = 255
    return img.astype(np.uint8)


def place_labels(img: Image.Image, prep: PagePrep, box, texts: dict[int, tuple[str, tuple]], size: int = 15):
    """Write a short text next to each component without covering ink or other texts."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(img)
    f = font(size)
    W, H = img.size
    occ = np.asarray(Image.fromarray(((prep.labels[y0:y1, x0:x1] > 0) * 255).astype(np.uint8)).resize(
        (W, H), Image.BILINEAR)) > 40
    order = sorted(texts, key=lambda i: (prep.comps[i].x0, prep.comps[i].y0))
    for i in order:
        text, colour = texts[i]
        c = prep.comps[i]
        bx0, by0, bx1, by1 = (int(round(v * VIEW)) for v in (c.x0 - x0, c.y0 - y0, c.x1 - x0, c.y1 - y0))
        tw = int(draw.textlength(text, font=f)) + 2
        th = size + 2
        cx = (bx0 + bx1) // 2
        cands = [(cx - tw // 2, by0 - th - 2), (cx - tw // 2, by1 + 2), (bx1 + 2, by0), (bx0 - tw - 2, by0),
                 (cx - tw // 2, by0 - 2 * th - 4), (cx - tw // 2, by1 + th + 4), (bx1 + 2, by1 - th),
                 (bx0 - tw - 2, by1 - th), (bx1 + 2, (by0 + by1) // 2 - th // 2), (cx - tw // 2, by0 - 3 * th - 6),
                 (cx - tw // 2, by1 + 2 * th + 6)]
        best, best_cost = None, 1e9
        for (tx, ty) in cands:
            tx = int(np.clip(tx, 0, max(0, W - tw)))
            ty = int(np.clip(ty, 0, max(0, H - th)))
            cost = float(occ[ty:ty + th, tx:tx + tw].sum())
            if cost < best_cost:
                best, best_cost = (tx, ty), cost
            if cost == 0:
                break
        tx, ty = best
        occ[ty:ty + th, tx:tx + tw] = True
        # leader from the text to the component when the text had to move away
        draw.rectangle([tx - 1, ty, tx + tw - 1, ty + th - 1], fill=(255, 255, 255))
        draw.text((tx, ty), text, fill=colour, font=f)
        tcx, tcy = tx + tw // 2, ty + th // 2
        ncx, ncy = int(np.clip(tcx, bx0, bx1)), int(np.clip(tcy, by0, by1))
        if abs(tcx - ncx) + abs(tcy - ncy) > th + 6:
            draw.line([(tcx, ty if tcy > ncy else ty + th), (ncx, ncy)], fill=colour, width=1)


def compose(prep: PagePrep, line: int, seg: tuple[float, float], texts, colour_of, title: str) -> Image.Image:
    box = band(prep, line, *seg)
    x0, y0, x1, y1 = box
    size = (max(1, int(round((x1 - x0) * VIEW))), max(1, int(round((y1 - y0) * VIEW))))
    clean = Image.fromarray(prep.rgb[y0:y1, x0:x1]).resize(size, Image.LANCZOS)
    lab = Image.fromarray(tinted(prep, box, colour_of)).resize(size, Image.LANCZOS)
    place_labels(lab, prep, box, texts)
    w, h = clean.size
    out = Image.new("RGB", (w, 2 * h + 26), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((4, 3), title, fill=(0, 0, 0), font=font(16))
    out.paste(clean, (0, 24))
    out.paste(lab, (0, 26 + h))
    d.line([(0, 25 + h), (w, 25 + h)], fill=(0, 0, 0))
    return out


def cmd_prep(name: str) -> None:
    prep = prepare(name)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("L*_s*.png"):
        old.unlink()
    index = [f"# {name}: {len(prep.lines)} lines, {len(prep.comps)} components",
             "# line  v_centre  components (numbered left to right)  panels"]
    for k in range(len(prep.lines)):
        mine = sorted(c.id for c in prep.comps.values() if c.line == k)
        segs = segments(prep, k)
        files = []
        for j, seg in enumerate(segs, 1):
            x0, y0, x1, y1 = band(prep, k, *seg)
            ids = np.unique(prep.labels[y0:y1, x0:x1])
            texts = {}
            for i in ids:
                if i == 0:
                    continue
                c = prep.comps[int(i)]
                colour = PALETTE[c.id % len(PALETTE)] if c.line == k else (120, 120, 120)
                texts[int(i)] = (str(c.id), colour)
            img = compose(prep, k, seg, texts,
                          lambda i: PALETTE[i % len(PALETTE)] if prep.comps[i].line == k else None,
                          f"{name}  L{k}  panel {j}/{len(segs)}   (coloured = this line, grey = neighbours)")
            fn = f"L{k:02d}_s{j}.png"
            img.save(out / fn)
            files.append(fn)
        rng = f"{mine[0]}-{mine[-1]}" if mine else "-"
        index.append(f"L{k}  v={prep.lines[k]:.1f}  n={len(mine)}  ids {rng}  {' '.join(files)}")
    (out / "index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    comps = [dict(id=c.id, line=c.line, u0=round(float(prep.u(c.x0)), 3), v0=round(float(prep.v(c.y0)), 3),
                  u1=round(float(prep.u(c.x1)), 3), v1=round(float(prep.v(c.y1)), 3), area=c.area)
             for c in prep.comps.values()]
    (out / "components.json").write_text(json.dumps(comps), encoding="utf-8")
    print("\n".join(index))


def show_label(leaf) -> str:
    if leaf.label == "word":
        return leaf.text
    s = BY_LABEL.get(leaf.label)
    txt = leaf.label[3:] if leaf.label.startswith("fn:") else leaf.label
    if s is not None and len(s.latex[0]) == 1 and s.latex[0].isascii():
        txt = s.latex[0]
    mark = {"sup": "^", "sub": "_", "lim_lo": "_", "lim_hi": "^", "index": "^"}.get(leaf.role, "")
    return mark + txt


def cmd_check(name: str) -> int:
    prep = prepare(name)
    path = places.current().harvest / f"{name}.txt"
    if not path.exists():
        print(f"missing {path}")
        return 1
    al = load_alignment(path)
    problems = list(al.errors)
    assigned: dict[int, list] = {}
    n_leaves = n_missing = n_skipped = 0
    for ln in al.lines:
        if not (0 <= ln.line < len(prep.lines)):
            problems.append(f"{path.name}:{ln.file_line}: there is no line L{ln.line}")
            continue
        prev: set[int] = set()
        for leaf in ln.leaves:
            n_leaves += 1
            if leaf.comps is None:
                n_skipped += 1
                prev = set()
                # a function name that is unusable as a whole may still have usable letters
                for ch, cs in leaf.letters:
                    for c in (cs or []):
                        if c in prep.comps:
                            assigned.setdefault(c, []).append((ln.line, Leaf(ch, [c], leaf.level, leaf.role)))
                            prev.add(c)  # the next symbol may touch the last letter
                continue
            if not leaf.comps:
                n_missing += 1
                problems.append(f"{path.name}:{ln.file_line}: L{ln.line}: symbol {show_label(leaf)!r} has no @ annotation")
                prev = set()
                continue
            for c in leaf.comps:
                if c not in prep.comps:
                    problems.append(f"{path.name}:{ln.file_line}: L{ln.line}: component {c} does not exist")
                    continue
                if c in assigned and c not in prev:
                    other = assigned[c][0]
                    problems.append(f"{path.name}:{ln.file_line}: L{ln.line}: component {c} is used for "
                                    f"{show_label(leaf)!r} and also for {show_label(other[1])!r} in L{other[0]} "
                                    f"(only neighbouring symbols may share a component)")
                assigned.setdefault(c, []).append((ln.line, leaf))
            for extra in leaf.letters:
                for c in (extra[1] or []):
                    if c not in prep.comps:
                        problems.append(f"{path.name}:{ln.file_line}: L{ln.line}: component {c} does not exist")
            prev = set(leaf.comps)
    done_lines = {ln.line for ln in al.lines}
    unassigned = [c for c in prep.comps.values() if c.id not in assigned and c.id not in al.junk
                  and c.line in done_lines and c.area >= 40]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("check_L*.png"):
        old.unlink()
    for ln in al.lines:
        if not (0 <= ln.line < len(prep.lines)):
            continue
        for j, seg in enumerate(segments(prep, ln.line), 1):
            x0, y0, x1, y1 = band(prep, ln.line, *seg)
            ids = [int(i) for i in np.unique(prep.labels[y0:y1, x0:x1]) if i]
            texts, colours = {}, {}
            for i in ids:
                if i in assigned:
                    here = assigned[i]
                    txt = "|".join(show_label(leaf) for _, leaf in here)
                    col = PALETTE[hash(txt) % len(PALETTE)] if len(here) == 1 else (0, 0, 0)
                    if here[0][0] != ln.line:
                        col = (120, 120, 120)
                    texts[i] = (txt, col)
                    colours[i] = col
                elif i in al.junk:
                    colours[i] = (190, 190, 190)
                elif prep.comps[i].line == ln.line and prep.comps[i].area >= 40:
                    texts[i] = (f"?{i}", (255, 0, 0))
                    colours[i] = (255, 0, 0)
                else:
                    colours[i] = (170, 170, 170)
            img = compose(prep, ln.line, seg, texts, lambda i: colours.get(i),
                          f"CHECK {name} L{ln.line} panel {j}:  {ln.clean[:110]}")
            img.save(out / f"check_L{ln.line:02d}_s{j}.png")
    counts = Counter(show_label(leaf) for ln in al.lines for leaf in ln.leaves if leaf.comps)
    print(f"{name}: {len(al.lines)}/{len(prep.lines)} lines aligned, {n_leaves} symbols "
          f"({n_missing} without annotation, {n_skipped} marked unusable), {len(assigned)} components assigned")
    todo = sorted(set(range(len(prep.lines))) - done_lines)
    if todo:
        print("lines without a transcription:", " ".join(f"L{k}" for k in todo))
    if unassigned:
        by_line: dict[int, list[int]] = {}
        for c in unassigned:
            by_line.setdefault(c.line, []).append(c.id)
        print("components of aligned lines that are neither assigned nor listed as junk (J:):")
        for k in sorted(by_line):
            print(f"  L{k}: {' '.join(map(str, by_line[k]))}")
    for p in problems:
        print("ERROR", p)
    print("most frequent:", ", ".join(f"{k}×{v}" for k, v in counts.most_common(25)))
    print(f"overlays: {out}\\check_L*.png")
    return 1 if (problems or unassigned) else 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 3 or sys.argv[1] not in ("prep", "check"):
        print(__doc__)
        return 2
    if sys.argv[1] == "prep":
        for name in sys.argv[2:]:
            cmd_prep(name)
        return 0
    return max(cmd_check(name) for name in sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
