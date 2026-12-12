"""Build the glyph library from aligned pages (``harvest/<page>.txt``).

For every aligned line the baseline of each row of writing (main line, numerator, exponent,
limit, …) is fitted to the symbols that sit on it; every glyph is stored relative to the
baseline of its own row.  The same pass collects the measurements the layout engine draws
from: gaps between neighbours, how far exponents are raised, how fraction bars overshoot,
how baselines float around the printed lines.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .harvest import Leaf, LineAlign, PagePrep, load_alignment, prepare
from .ink import PPC
from .layout import cls_of
from .library import SIT, Glyph, Library, is_main_row, row_key
from . import places
from .symbols import BY_LABEL

ROOT = Path(__file__).resolve().parents[1]
MAX_SLOPE = 0.07
DESCENDERS = set("рудзфцщРУДЗФЦЩ")  # letters of this hand that reach below the line
TRAILING = {"period", "comma", "semicolon", "colon", "excl", "question"}  # marks written at the foot of the word before them


@dataclass
class Item:
    """A leaf with its ink: bounding box of the stroke bodies in raster pixels."""

    leaf: Leaf
    comps: tuple[int, ...]
    x0: int
    y0: int
    x1: int
    y1: int
    shared: bool = False
    bad: bool = False  # the blob also holds ink of another symbol (X: line)
    partners: int = 0  # how many other leaves use one of this item's components
    base: float | None = None  # baseline y at the item's centre, once known
    wobble: float | None = None  # for a word: its own feet below (+) the line of its row, cells

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)


def label_class(label: str) -> str:
    if label == "word":
        return "word"
    if label.startswith("fn:"):
        return "op"
    s = BY_LABEL.get(label)
    return s.cls if s else "ord"


def _items(prep: PagePrep, line: LineAlign, usage: dict[int, int], contaminated: set[int]) -> list[Item]:
    """``usage`` counts, over the whole page, how many leaves use each component."""
    out: list[Item] = []
    for leaf in line.leaves:
        cs = tuple(c for c in (leaf.comps or []) if c in prep.comps)
        if not cs:
            continue
        boxes = [prep.comps[c] for c in cs]
        out.append(Item(leaf, cs, min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                        max(b.x1 for b in boxes), max(b.y1 for b in boxes),
                        shared=any(usage[c] > 1 for c in cs), bad=any(c in contaminated for c in cs),
                        partners=max(usage[c] for c in cs) - 1))
    return out


def word_baseline(prep: PagePrep, it: Item) -> float:
    """Baseline of a cursive word: where most columns of ink end (descenders are a minority)."""
    from .glyphops import feet_row
    mask, (bx0, by0, bx1, by1) = prep.mask(it.comps)
    row = feet_row(mask & (prep.amount[by0:by1, bx0:bx1] > 0.3))
    return float(it.y1) if row is None else row + by0


def letter_base(prep: PagePrep, it: Item) -> float:
    """Baseline of a letter written on its own that does not reach below the line: where its ink ends."""
    mask, (bx0, by0, bx1, by1) = prep.mask(it.comps)
    body = mask & (prep.amount[by0:by1, bx0:bx1] > 0.3)
    cols = np.where(body.any(0))[0]
    if len(cols) < 4:
        return float(it.y1)
    bottoms = np.array([np.where(body[:, c])[0].max() for c in cols]) + by0
    return float(np.percentile(bottoms, 92)) + 1.0


def own_baseline(text: str) -> bool:
    """Can the baseline of this word be read off the word itself?  (Not for a short word that
    hangs below the line: «у», «з», «ду».)"""
    return len(text) >= 3 or not (set(text) & DESCENDERS)


def _fit(points: list[tuple[float, float]], slope_hint: float = 0.0) -> tuple[float, float] | None:
    """Robust line y = a + b x through (x, y) points (Theil-Sen); None without points."""
    if not points:
        return None
    xs = np.array([p[0] for p in points], float)
    ys = np.array([p[1] for p in points], float)
    b = slope_hint
    if len(points) >= 3 and xs.max() - xs.min() > 1.5 * PPC:
        sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))
              if abs(xs[j] - xs[i]) > 0.7 * PPC]
        if sl:
            b = float(np.clip(np.median(sl), -MAX_SLOPE, MAX_SLOPE))
    a = float(np.median(ys - b * xs))
    return a, b


def assign_baselines(prep: PagePrep, items: list[Item], fits: dict | None = None) -> tuple[float, float] | None:
    """Fit a baseline to every row of writing in the line; returns the main row's (a, b).
    ``fits`` (if given) receives the fitted line of every row key."""
    rows: dict[tuple, list[Item]] = defaultdict(list)
    for it in items:
        rows[row_key(it.leaf.path)].append(it)

    def sit_points(group: list[Item]) -> list[tuple[float, float]]:
        pts = []
        for it in group:
            if it.shared:
                continue
            if it.leaf.label == "word" and own_baseline(it.leaf.text):
                # (a letter written on its own says where the line is unless it hangs below it)
                pts.append((it.cx, word_baseline(prep, it)))
            elif it.leaf.label in SIT:
                pts.append((it.cx, float(it.y1)))
        return pts

    main = _fit(sit_points(rows.get((), [])))
    slope = main[1] if main else 0.0
    for key, group in rows.items():
        pts = sit_points(group)
        fit = main if key == () else _fit(pts, slope)
        if fit is None:
            continue
        if fits is not None:
            fits[key] = fit
        drift = _local_drift(pts, fit)
        for it in group:
            it.base = fit[0] + fit[1] * it.cx + drift(it.cx)
            if it.leaf.label == "word" and not it.shared and own_baseline(it.leaf.text):
                # a word stands on its own feet; how far those lie from the line of its row is the
                # natural wobble of the writing (measured here, added again by the renderer)
                own = word_baseline(prep, it)
                it.wobble = (own - it.base) / PPC
                it.base = own
        # A full stop, a comma ... written straight after a word is put at the foot of THAT word, not
        # on the straight line of the row (a word sits up to 0.1 cell off it): measured against the
        # row, the same full stop came out up to 0.27 cell under the line when it was used again.
        prev: Item | None = None
        for it in sorted(group, key=lambda i: i.x0):
            if it.leaf.label == "word":
                prev = it if (not it.shared and own_baseline(it.leaf.text)) else None
            elif it.leaf.label in TRAILING and prev is not None and it.x0 - prev.x1 < 0.8 * PPC and not it.shared:
                it.base = prev.base
            else:
                prev = None
    return main


def _local_drift(pts: list[tuple[float, float]], fit: tuple[float, float], radius: float = 2.5 * PPC):
    """How far the writing runs above or below its fitted straight baseline around x.

    A real line wanders slowly; neighbouring symbols wander together.  Measuring every glyph
    against the straight line would turn that shared wander into per-glyph jitter when the
    glyphs are reused one by one, so the wander is taken out here (the renderer adds its own)."""
    if len(pts) < 5:
        return lambda x: 0.0
    xs = np.array([p[0] for p in pts], float)
    res = np.array([p[1] - (fit[0] + fit[1] * p[0]) for p in pts], float)

    def drift(x: float) -> float:
        near = np.abs(xs - x) <= radius
        return float(np.median(res[near])) if near.sum() >= 3 else 0.0
    return drift


_TEMPLATE_PAGES: set[str] | None = None


def source_of(page: str) -> str:
    """``template`` for pages of the handwritten template, ``sample`` for other real pages."""
    global _TEMPLATE_PAGES
    if _TEMPLATE_PAGES is None:
        from .harvest import template_photos
        _TEMPLATE_PAGES = set(template_photos())
    return "template" if page in _TEMPLATE_PAGES else "sample"


_PROSE_PAGES: set[str] | None = None


def _forget() -> None:
    """Another library: other pages are its template pages."""
    global _TEMPLATE_PAGES, _PROSE_PAGES
    _TEMPLATE_PAGES = _PROSE_PAGES = None


places.when_changed(_forget)


def natural_spacing(page: str) -> bool:
    """Is the room between words on this page the writer's own?  Not on the word lists of the
    template, where he was asked to leave about a cell: only its pages of running text count."""
    global _PROSE_PAGES
    if source_of(page) != "template":
        return True
    if _PROSE_PAGES is None:
        from .template import load_manifest
        try:
            pages = load_manifest(ROOT / "template" / "manifest.txt")
            _PROSE_PAGES = {p.id for p in pages if p.rows and all(r.kind == "para" for r in p.rows)}
        except Exception:  # noqa: BLE001  (no manifest: nothing is known about the pages)
            _PROSE_PAGES = set()
    return page in _PROSE_PAGES


def _crop(prep: PagePrep, it: Item) -> tuple[np.ndarray, int, int]:
    mask, (bx0, by0, bx1, by1) = prep.mask(it.comps)
    a = np.where(mask, prep.amount[by0:by1, bx0:bx1], 0).astype(np.float32)
    return a, bx0, by0


def _quality(prep: PagePrep, comps) -> float:
    light = min(prep.comps[c].light for c in comps)
    return float(np.clip((light - 0.35) / 0.35, 0.05, 1.0))


def _make(prep: PagePrep, it: Item, label: str, level: int, origin: str, text: str = "") -> Glyph:
    a, bx0, by0 = _crop(prep, it)
    base = it.base if it.base is not None else float("nan")
    oy = int(round(base - by0)) if it.base is not None else -10 ** 6
    return Glyph(0, label, min(level, 1), source_of(prep.name), origin, it.x0 - bx0, oy, it.x1 - it.x0,
                 int(round(base - it.y0)) if it.base is not None else 0,
                 int(round(it.y1 - base)) if it.base is not None else 0,
                 _quality(prep, it.comps), text, it.leaf.role, a=a,
                 meta={"page": prep.name, "u": round(float(prep.u(it.x0)), 2), "v": round(float(prep.v(it.y0)), 2),
                       "peak": round(float(np.percentile(a[a > 0.3], 90)) if (a > 0.3).any() else 0.0, 3)})


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------

class Stats:
    def __init__(self) -> None:
        self.gaps: dict[str, list[float]] = defaultdict(list)  # "cls>cls" and "label>label" -> gaps (cells)
        self.scripts: list[dict] = []
        self.fracs: list[dict] = []
        self.limits: list[dict] = []
        self.lines: list[dict] = []
        self.radicals: list[dict] = []
        self.word_wobble: list[float] = []  # feet of words below (+) / above (-) the line of their row, cells

    def to_json(self) -> dict:
        return {"gaps": {k: [round(x, 3) for x in v] for k, v in self.gaps.items()}, "scripts": self.scripts,
                "fracs": self.fracs, "limits": self.limits, "lines": self.lines, "radicals": self.radicals,
                "word_wobble": [round(x, 3) for x in self.word_wobble]}


def _group_box(items: list[Item]):
    return (min(i.x0 for i in items), min(i.y0 for i in items), max(i.x1 for i in items), max(i.y1 for i in items))


def _struct_id(path: tuple, kind: str) -> list[tuple[str, str]]:
    """(structure id, part) for every enclosing structure of the given kind, innermost last."""
    out = []
    for p in path:
        sid, _, part = p.partition(":")
        if sid.startswith(kind):
            out.append((sid, part))
    return out


def collect_stats(prep: PagePrep, line: LineAlign, items: list[Item], main, stats: Stats) -> None:
    c = PPC
    # ---- neighbours in the same row ------------------------------------------------------
    leaf_index = {id(l): k for k, l in enumerate(line.leaves)}
    # spacing class of every leaf in its context: a sign at the start of a row, or after another
    # sign, a bracket or a comma, is a unary sign and is written tight
    eff: dict[int, str] = {}
    last_in_row: dict[tuple, str] = {}
    names: dict[int, str] = {}  # leaves that count under another name than their label
    for leaf in line.leaves:
        k = cls_of(leaf.label)
        key = row_key(leaf.path)
        prev = last_in_row.get(key)
        if k == "bin" and (prev is None or prev in ("bin", "un", "rel", "open", "punct", "pin", "op")):
            k = "un"
        if k == "punct" and any(p.startswith("delim") and p.endswith(":body") for p in leaf.path):
            k = "pin"
        if leaf.label == "comma" and line.clean[max(0, leaf.pos - 1):leaf.pos + 2] == "{,}":
            # a decimal comma (typed {,}) is not a comma between two things: he writes «0,3» tight
            # and «a, b» with room.  Counted together, the room after a list comma went into
            # every decimal number («0, 038»).
            k = "dec"
            names[id(leaf)] = "decimal"
        eff[id(leaf)] = k
        last_in_row[key] = k
    # a row of single letters written a cell apart (template) says nothing about the gaps of real writing
    letter_row = len(line.leaves) >= 6 and all(l.label == "word" and len(l.text) == 1 for l in line.leaves)
    listed = not natural_spacing(prep.name)
    for a, b in zip(items, items[1:]):
        if a.shared or b.shared or a.bad or b.bad or letter_row:
            continue
        if listed and a.leaf.label == "word" and b.leaf.label == "word":
            continue
        if listed and "$" in line.clean[a.leaf.pos:b.leaf.pos]:
            # two items of a template row (``0   1   2 ...``): he was asked to leave a cell between
            # them - the room inside an item (``x^2``, ``P(A|B)``, ``0,25``) is his own
            continue
        if leaf_index[id(b.leaf)] != leaf_index[id(a.leaf)] + 1:
            continue
        if row_key(a.leaf.path) != row_key(b.leaf.path):
            continue
        gap = (b.x0 - a.x1) / c
        if not (-0.6 < gap < 3.0):
            continue
        lvl = "s" if a.leaf.level else "m"
        stats.gaps[f"{lvl}:{eff[id(a.leaf)]}>{eff[id(b.leaf)]}"].append(gap)
        stats.gaps[f"{lvl}:={names.get(id(a.leaf), a.leaf.label)}>{names.get(id(b.leaf), b.leaf.label)}"].append(gap)
    # ---- structures -----------------------------------------------------------------------
    by_struct: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        for p in it.leaf.path:
            sid, _, part = p.partition(":")
            by_struct[sid][part].append(it)
    for sid, parts in by_struct.items():
        if sid.startswith("script") and parts.get("base"):
            bx0, by0, bx1, by1 = _group_box(parts["base"])
            base_line = np.median([i.base for i in parts["base"] if i.base is not None] or [by1])
            for part in ("sup", "sub"):
                if not parts.get(part):
                    continue
                sx0, sy0, sx1, sy1 = _group_box(parts[part])
                sb = [i.base for i in parts[part] if i.base is not None]
                stats.scripts.append(dict(
                    kind=part, base=parts["base"][-1].leaf.label, level=parts["base"][-1].leaf.level,
                    dx=(sx0 - bx1) / c, bottom=(base_line - sy1) / c, top=(base_line - sy0) / c,
                    base_h=(base_line - by0) / c, base_d=(by1 - base_line) / c,
                    raise_=((base_line - np.median(sb)) / c) if sb else None, h=(sy1 - sy0) / c))
        elif sid.startswith("frac") and parts.get("bar") and parts.get("num") and parts.get("den"):
            bar = parts["bar"][0]
            if bar.shared or bar.bad:
                continue
            nx0, ny0, nx1, ny1 = _group_box(parts["num"])
            dx0, dy0, dx1, dy1 = _group_box(parts["den"])
            outer = bar.base
            mask, (mx0, my0, _, _) = prep.mask(bar.comps)
            ys, xs = np.where(mask & (prep.amount[my0:my0 + mask.shape[0], mx0:mx0 + mask.shape[1]] > 0.4))
            tilt = float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 30 and np.ptp(xs) > 20 else 0.0
            yc = 0.5 * (bar.y0 + bar.y1)
            stats.fracs.append(dict(
                level=bar.leaf.level, len=(bar.x1 - bar.x0) / c, content=(max(nx1, dx1) - min(nx0, dx0)) / c,
                left=(min(nx0, dx0) - bar.x0) / c, right=(bar.x1 - max(nx1, dx1)) / c,
                num_gap=(yc - ny1) / c, den_gap=(dy0 - yc) / c, num_h=(ny1 - ny0) / c, den_h=(dy1 - dy0) / c,
                num_off=(0.5 * (nx0 + nx1) - 0.5 * (bar.x0 + bar.x1)) / c,
                den_off=(0.5 * (dx0 + dx1) - 0.5 * (bar.x0 + bar.x1)) / c,
                axis=((outer - yc) / c) if outer is not None else None, tilt=tilt,
                main=is_main_row(bar.leaf.path)))
        elif sid.startswith("op") and parts.get("op"):
            op = parts["op"][0]
            if op.shared or op.bad:
                continue
            for part in ("lo", "hi"):
                if not parts.get(part):
                    continue
                lx0, ly0, lx1, ly1 = _group_box(parts[part])
                stats.limits.append(dict(op=op.leaf.label, part=part, dx=(lx0 - op.x1) / c,
                                         dxc=(0.5 * (lx0 + lx1) - 0.5 * (op.x0 + op.x1)) / c,
                                         top=((op.base - ly0) / c) if op.base is not None else None,
                                         bottom=((op.base - ly1) / c) if op.base is not None else None,
                                         op_top=((op.base - op.y0) / c) if op.base is not None else None,
                                         op_bottom=((op.base - op.y1) / c) if op.base is not None else None,
                                         h=(ly1 - ly0) / c))
        elif sid.startswith("sqrt") and parts.get("sign") and parts.get("body"):
            sg = parts["sign"][0]
            if sg.shared or sg.bad:
                continue
            bx0, by0, bx1, by1 = _group_box(parts["body"])
            stats.radicals.append(dict(w=(sg.x1 - sg.x0) / c, h=(sg.y1 - sg.y0) / c, body_w=(bx1 - bx0) / c,
                                       body_h=(by1 - by0) / c, lead=(bx0 - sg.x0) / c, over=(sg.x1 - bx1) / c,
                                       above=(by0 - sg.y0) / c, below=(sg.y1 - by1) / c))
    # ---- the line as a whole ----------------------------------------------------------------
    mains = [it for it in items if is_main_row(it.leaf.path)]
    if not letter_row:
        stats.word_wobble += [float(it.wobble) for it in mains if it.wobble is not None and len(it.leaf.text) >= 3]
    if main is not None and len(mains) >= 3 and not letter_row:  # (letters written one by one form no line)
        a, b = main
        x0, x1 = min(i.x0 for i in mains), max(i.x1 for i in mains)
        v_mid = float(prep.v(a + b * 0.5 * (x0 + x1)))
        stats.lines.append(dict(page=prep.name, line=line.line, u0=float(prep.u(x0)), u1=float(prep.u(x1)),
                                v=v_mid, off=v_mid - round(v_mid), slope=b,
                                prose=sum(i.leaf.label == "word" for i in mains) >= 2))


# --------------------------------------------------------------------------------------
# the build
# --------------------------------------------------------------------------------------

def _items_on_their_feet(line: LineAlign, items: list[Item]) -> None:
    """A template row of items written a cell apart (``0   1   2``, ``x^2   y^3``): every item was
    put on the line on its own, a little higher or lower than its neighbours, and stands on its
    own feet.  The line fitted through the whole row follows the writing only where symbols are
    close together; measured against it, an ``m`` that he set a sixth of a cell low keeps that
    step for good and stands under the line of every formula it is used in.  So the baseline of
    an item is where its own standing symbols end; an item without one (a ``y``, a ``=``) keeps
    the line of the row."""
    if line.clean.count("$") < 4:
        return  # one formula written as a formula: its symbols share a line
    groups: dict[int, list[Item]] = defaultdict(list)
    for it in items:
        groups[line.clean.count("$", 0, it.leaf.pos) // 2].append(it)
    found: dict[int, tuple[float, float]] = {}  # item -> (its middle, how far its feet stand under the row's line)
    for key, group in groups.items():
        feet = [it.y1 - it.base for it in group
                if not it.shared and it.base is not None and it.leaf.label in SIT and row_key(it.leaf.path) == ()]
        if feet:
            found[key] = (float(np.mean([it.cx for it in group])), float(np.median(feet)))
    if not found:
        return
    # (the cells of a table drawn on a template page are two rows of items in one line: an item may
    # stand a whole row away from the line fitted through all of them - it still stands on its feet)
    xs = sorted(found.values())
    for key, group in groups.items():
        if key in found:
            delta = found[key][1]
        else:
            # an item without a standing symbol (a «y», a «=»): the level of the items beside it
            cx = float(np.mean([it.cx for it in group]))
            delta = float(np.interp(cx, [p[0] for p in xs], [p[1] for p in xs]))
            if abs(delta) > 0.35 * PPC:
                continue
        for it in group:
            if it.base is not None:
                it.base += delta


def harvest_page(lib: Library, stats: Stats, name: str, log: list[str]) -> None:
    path = places.current().harvest / f"{name}.txt"
    if not path.exists():
        log.append(f"{name}: no alignment file")
        return
    prep = prepare(name)
    al = load_alignment(path)
    for e in al.errors:
        log.append("alignment error: " + e)
    usage: dict[int, int] = defaultdict(int)
    for line in al.lines:
        for leaf in line.leaves:
            for c in set(leaf.comps or []):
                usage[c] += 1
    n = 0
    for line in al.lines:
        items = _items(prep, line, usage, al.contaminated)
        if not items:
            continue
        fits: dict = {}
        main = assign_baselines(prep, items, fits)
        collect_stats(prep, line, items, main, stats)
        if not natural_spacing(prep.name):
            _items_on_their_feet(line, items)
        if len(line.leaves) >= 6 and all(l.label == "word" and len(l.text) == 1 for l in line.leaves):
            # a row of letters written one by one: each was placed on the line on its own, so each
            # stands on its own feet rather than on a line fitted through the row; a letter that
            # reaches below the line takes the level of its neighbours
            feet = sorted((it.cx, letter_base(prep, it)) for it in items
                          if not it.shared and it.leaf.text not in DESCENDERS)
            for it in items:
                if it.shared:
                    continue
                if it.leaf.text not in DESCENDERS:
                    it.base = letter_base(prep, it)
                elif feet:
                    it.base = float(np.interp(it.cx, [p[0] for p in feet], [p[1] for p in feet]))
        n += _harvest_letters(lib, prep, line, fits, usage, al.contaminated, name)
        in_text = sum(1 for l in line.leaves if l.label == "word" and len(l.text) >= 2) >= 2
        for k, it in enumerate(items):
            leaf = it.leaf
            origin = f"{name}/L{line.line}/{k}"
            if it.shared or it.bad:
                continue
            if leaf.label == "word":
                if re.fullmatch(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*", leaf.text):
                    lib.add(_make(prep, it, "word", 0, origin, leaf.text))
                    n += 1
                continue
            g = lib.add(_make(prep, it, leaf.label, leaf.level, origin))
            g.meta["tall"] = bool(leaf.tall)
            if in_text:
                g.meta["text"] = True  # written inside running text (a bracket there is a small one)
            if leaf.label in ("lparen", "rparen"):
                from .glyphops import bracket_bulge
                g.meta["bulge"] = round(bracket_bulge(g.a, leaf.label == "lparen"), 3)
            n += 1
        # neighbours that touch: kept as a unit for the same pair of symbols
        k = 0
        while k < len(items) - 1:
            a, b = items[k], items[k + 1]
            if a.shared and b.shared and set(a.comps) & set(b.comps) and a.leaf.level == b.leaf.level \
                    and a.partners == 1 and b.partners == 1 and not (a.bad or b.bad) \
                    and row_key(a.leaf.path) == row_key(b.leaf.path) and "word" not in (a.leaf.label, b.leaf.label):
                cs = tuple(dict.fromkeys(a.comps + b.comps))
                boxes = [prep.comps[c] for c in cs]
                both = Item(a.leaf, cs, min(x.x0 for x in boxes), min(x.y0 for x in boxes),
                            max(x.x1 for x in boxes), max(x.y1 for x in boxes),
                            base=a.base if a.base is not None else b.base)
                lib.add(_make(prep, both, f"pair:{a.leaf.label}+{b.leaf.label}", a.leaf.level,
                              f"{name}/L{line.line}/{k}+", f"{a.leaf.label}+{b.leaf.label}"))
                k += 2
                continue
            k += 1
    log.append(f"{name}: {len(al.lines)} lines, {n} glyphs")
    if lib.colour is None:
        lib.colour = {"pages": {}}
    lib.colour["pages"][name] = prep.colour.to_json()


def _harvest_letters(lib: Library, prep: PagePrep, line: LineAlign, fits: dict, usage: dict, contaminated: set,
                     name: str) -> int:
    """The letters of function names are Latin letters in their own right (also when the name as a
    whole is unusable).  Two letters written as one blob are skipped."""
    n = 0
    for k, leaf in enumerate(line.leaves):
        if not leaf.letters:
            continue
        letter_use: dict[int, int] = defaultdict(int)
        for _, cs in leaf.letters:
            for c in set(cs or []):
                letter_use[c] += 1
        fit = fits.get(row_key(leaf.path))
        for j, (ch, cs) in enumerate(leaf.letters):
            cs = tuple(c for c in (cs or []) if c in prep.comps)
            if not cs or any(letter_use[c] > 1 or c in contaminated for c in cs):
                continue
            # a blob shared with a symbol outside the function name is not a clean letter either
            own = sum(1 for _, other in leaf.letters for c in set(other or []) if c in cs)
            if any(usage[c] > 1 for c in cs) and leaf.comps is not None and own < 1:
                continue
            boxes = [prep.comps[c] for c in cs]
            sub = Item(Leaf(ch, list(cs), leaf.level, leaf.role, path=leaf.path), cs, min(b.x0 for b in boxes),
                       min(b.y0 for b in boxes), max(b.x1 for b in boxes), max(b.y1 for b in boxes))
            if fit is not None:
                sub.base = fit[0] + fit[1] * sub.cx
            lib.add(_make(prep, sub, ch, leaf.level, f"{name}/L{line.line}/{k}/{j}{ch}"))
            n += 1
    return n


def _load_excluded() -> set[str]:
    f = places.current().harvest / "exclude.txt"
    if not f.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.split("#")[0].strip()}


def _rebase(lib: Library) -> int:
    """Limit how far a glyph may sit from its symbol's usual height above the baseline.

    Every instance keeps its own height (that is the natural wobble of the writing), but an
    instance far off the usual place was transcribed on another row than the one it was written
    on, or its row's baseline was fitted badly: it is pulled back to the edge of the normal range."""
    groups: dict[tuple[str, int], list[Glyph]] = defaultdict(list)
    for g in lib.glyphs:
        if g.label != "word" and not g.label.startswith("pair:") and (g.label not in STRETCHY or g.label == "minus"):
            groups[(g.label, g.level)].append(g)
    n = 0
    for gs in groups.values():
        if len(gs) < 5:
            continue
        d = np.array([g.desc for g in gs], float)
        med = float(np.median(d))
        spread = max(1.4826 * float(np.median(np.abs(d - med))), 0.07 * PPC)
        lim = 2.2 * spread
        for g in gs:
            off = g.desc - med
            if abs(off) > lim:
                shift = int(round(off - np.sign(off) * lim))  # move the baseline down by ``shift`` raster rows
                g.oy += shift
                g.asc += shift
                g.desc -= shift
                g.meta["rebased"] = True
                n += 1
    return n


INK_LEVEL = 1.75  # common amount of ink in a stroke core after normalisation
SHARP_TARGET = 0.285  # edge steepness (gradient / peak, per raster pixel) of a well-focused stroke
SATURATED = 2.2  # pages whose stroke cores reach this were clipped to black by the camera


def _sharpness(a: np.ndarray) -> tuple[float, float]:
    """(edge steepness relative to the core, core amount) of a glyph raster."""
    import cv2
    ink = a > 0.3 * max(float(a.max()), 1e-6)
    if ink.sum() < 30:
        return 0.0, 0.0
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pk = float(np.percentile(a[ink], 90))
    return float(np.percentile(np.hypot(gx, gy)[near], 90)) / max(pk, 1e-6), pk


def _restore(a: np.ndarray, s_now: float) -> np.ndarray:
    """Bring a softly focused glyph up to the steepness of a well-focused one (unsharp masking of the
    ink amount; the slight overshoot around the stroke is what phone sharpening leaves, too)."""
    import cv2
    if s_now <= 0 or s_now >= 0.97 * SHARP_TARGET:
        return a
    blur = cv2.GaussianBlur(a, (0, 0), 2.2)
    # Up to the strength a slightly soft glyph needs, the detail is taken as it is.  A glyph from a
    # blurred part of its photo needs much more, and at that strength the grain of the photo
    # becomes the texture of the ink (a word that looked mottled from end to end, «які»): what
    # goes beyond is taken from a smoothed copy - the edges of the strokes, not the pixels.
    smooth = cv2.GaussianBlur(a, (0, 0), 0.9)
    top = float(a.max())
    best = a
    for k in (0.5, 1.0, 1.5, 2.0, 2.6, 3.2):
        cand = np.clip(a + min(k, 1.0) * (a - blur) + max(k - 1.0, 0.0) * (smooth - blur),
                       -0.07, 1.08 * top).astype(np.float32)
        best = cand
        if _sharpness(cand)[0] >= 0.97 * SHARP_TARGET:
            break
    return best


def _normalise_ink(lib: Library) -> float:
    """Make ink from different photos comparable.

    The phone renders the same pen differently from photo to photo (in some the strokes are
    clipped to black, in others they stay dark blue), and focus varies across a page.  Every
    page is scaled to a common core level, soft glyphs are restored to normal steepness, and
    each glyph gets a quality score (focus, lighting, faintness) that steers how often it is used."""
    by_page: dict[str, list[Glyph]] = defaultdict(list)
    for g in lib.glyphs:
        by_page[g.meta.get("page", g.origin.split("/")[0])].append(g)
    pages = lib.colour.get("pages", {}) if lib.colour else {}
    curves: dict[bool, list] = {True: [], False: []}  # colour curves of template pages / of other pages
    grid = np.linspace(0, 2.4, 13)
    for page, gs in by_page.items():
        meas = {g.id: _sharpness(g.a) for g in gs}
        peaks = [meas[g.id][1] for g in gs if g.label != "word" and meas[g.id][1] > 0.4]
        if len(peaks) < 25:  # a page of words: their strokes say how dark the pen was
            peaks = [meas[g.id][1] for g in gs if meas[g.id][1] > 0.4]
        level = float(np.median(peaks)) if peaks else INK_LEVEL
        factor = float(np.clip(INK_LEVEL / level, 0.6, 1.6))
        for g in gs:
            s0, pk = meas[g.id]
            g.meta["sharp"] = round(s0, 3)
            if g.label != "word":
                focus = float(np.clip((s0 - 0.19) / (0.265 - 0.19), 0.08, 1.0))
            else:
                # a word that is soft in its photo (the bottom rows of a page, the fold) is still
                # used - often it is the only one - but where he wrote the word several times the
                # sharp instances come first
                focus = float(np.clip((s0 - 0.17) / (0.26 - 0.17), 0.35, 1.0))
            faint = float(np.clip(pk / (0.72 * level), 0.15, 1.0)) if pk > 0 else 0.3
            g.quality = round(float(g.quality * focus * faint), 3)
            # (words too: their ink is softened again when it is written onto a photo, like any other)
            a = _restore(g.a, s0)
            g.a = (a * factor).astype(np.float32)
            g.meta["peak"] = round(pk * factor, 3)
        if page in pages and level < SATURATED:
            c = pages[page]
            curves[gs[0].source == "template"].append(
                [np.interp(grid, np.asarray(c["grid"]) * factor, np.asarray(c["dens"])[:, k]) for k in range(3)])
    if lib.colour is None:
        lib.colour = {"pages": {}}
    # The colour of the pen is taken from the template pages when there are any (source priority:
    # template > sample).  The two sets differ: on the template pages the ink absorbs about half
    # as much blue as red (0.52-0.55), on the older homework pages three quarters (0.73-0.76) -
    # another pen or another mood of the camera; a mean of both is the colour of neither.
    use = curves[True] or curves[False]
    if use:
        dens = np.mean(use, axis=0).T
        lib.colour["mean"] = {"grid": grid.round(4).tolist(), "dens": dens.round(4).tolist()}
        lib.colour["mean_from"] = "template pages" if curves[True] else "sample pages"
    return INK_LEVEL


def finish(lib: Library, stats: Stats) -> None:
    """Give a baseline to glyphs whose row offered none, normalise ink from shadowed areas."""
    typical: dict[tuple[str, int], tuple[float, float]] = {}
    groups: dict[tuple[str, int], list[Glyph]] = defaultdict(list)
    for g in lib.glyphs:
        if g.label != "word":
            groups[(g.label, g.level)].append(g)
    for key, gs in groups.items():
        known = [g for g in gs if g.oy > -10 ** 5]
        if known:
            typical[key] = (float(np.median([g.desc for g in known])), float(np.median([g.asc + g.desc for g in known])))
    for g in lib.glyphs:
        if g.oy > -10 ** 5:
            continue
        rows = np.where((g.a > 0.3).any(1))[0]
        top, bottom = (int(rows.min()), int(rows.max()) + 1) if len(rows) else (0, g.a.shape[0])
        desc = typical.get((g.label, g.level), typical.get((g.label, 1 - g.level), (0.0, 0.0)))[0]
        if (g.label, g.level) not in typical and g.label not in SIT:
            desc = 0.0
            g.meta["baseline"] = "guessed"
        g.desc = int(round(desc))
        g.oy = bottom - g.desc
        g.asc = g.oy - top
    dropped = _drop_outliers(lib)
    excluded = _load_excluded()
    if excluded:
        keep = [g for g in lib.glyphs if g.origin not in excluded]
        dropped += [f"{g.label}@{g.origin} (excluded by hand)" for g in lib.glyphs if g.origin in excluded]
        lib.glyphs = []
        lib.by_label.clear()
        lib.words.clear()
        for g in keep:
            lib.add(g)
    rebased = _rebase(lib)
    # ... and, with the baselines settled, what is smaller or stands at another height than the
    # other instances of its symbol is marked (tools.glyph_audit shows them) - and kept
    misfits = _mark_unusual(lib)
    target = _normalise_ink(lib)
    lib.stats = stats.to_json()
    lib.stats["ink_peak"] = target
    lib.stats["dropped_outliers"] = dropped
    lib.stats["rebased"] = rebased
    lib.stats["dropped_misfits"] = misfits
    lib.stats["unusual"] = sum(1 for g in lib.glyphs if g.meta.get("unusual"))


SIZED_NAMES = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "kappa", "lambda", "mu", "nu",
               "xi", "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega", "numero"}
SIGNS = {"minus", "plus", "eq", "cdot", "approx", "le", "ge", "lt", "gt", "ne", "pm", "times"}
THIN = {"fracbar": 0.5, "minus": 0.4, "overline": 0.4, "underline": 0.4}  # max ink height (cells) of flat strokes
STRETCHY = {"fracbar", "minus", "radical", "int", "iint", "lparen", "rparen", "lbrack", "rbrack", "vert",
            "overline", "underline", "casesbrace"}


def _extent(g: Glyph) -> tuple[float, float]:
    """Top and bottom of the firm ink of a glyph against its baseline (cells, + down)."""
    ys = np.where((g.a > 0.3).any(1))[0]
    if not len(ys):
        return 0.0, 0.0
    return (float(ys.min()) - g.oy) / PPC, (float(ys.max()) + 1 - g.oy) / PPC


def misfit(label: str, gs: list[Glyph]) -> list[tuple[Glyph, str]]:
    """The instances of one symbol (one size) that differ from the others: much smaller, or
    standing at another height (a bracket half a row up, a comma under the line).  Compared with
    the median of the instances; needs five of them.  Strokes that are stretched to fit (bars,
    tall brackets, roots) have no size of their own and are not judged.  Differing is not
    wrong - see ``_mark_unusual``."""
    if len(gs) < 5 or label.startswith("fn:"):
        return []
    level = gs[0].level
    ext = np.array([_extent(g) for g in gs])
    top, bot = ext[:, 0], ext[:, 1]
    h = bot - top
    mh, mt, mb = float(np.median(h)), float(np.median(top)), float(np.median(bot))
    spread = lambda v: 1.4826 * float(np.median(np.abs(v - np.median(v))))
    st, sb = max(spread(top), 0.06), max(spread(bot), 0.06)
    out = []
    if label in ("lparen", "rparen", "lbrack", "rbrack"):
        # a bracket has no height of its own, but a place: around the middle of what it encloses.
        # One whose middle is a third of a cell off stands half a row high («(2; 2'»)
        mid = (top + bot) / 2
        mm = float(np.median(mid))
        return [(g, f"its middle stands {c - mm:+.2f} cells off the others") for g, c in zip(gs, mid)
                if abs(c - mm) > max(0.3, 3.5 * spread(mid))]
    if label in SIGNS:
        # a sign of an operation stands at the middle height of the digits (his minus: 0.41 cell
        # above the line, scatter 0.10).  One that is 0.17 off reads as raised to an exponent
        # («2x⁻4») or as an underline of what precedes it.
        mid = (top + bot) / 2
        mm = float(np.median(mid))
        return [(g, f"its middle stands {c - mm:+.2f} cells off the others (a sign of an operation)")
                for g, c in zip(gs, mid) if abs(c - mm) > 0.17]
    if label in STRETCHY:
        return []
    # letters and digits have a size (heights of one symbol scatter by 10-19 %); signs do not
    sized = (len(label) == 1 and label.isalnum()) or label.lower() in SIZED_NAMES
    small = (0.75 if level == 0 else 0.62) if sized and len(gs) >= 8 else 0.62
    for g, t, b, hh in zip(gs, top, bot, h):
        if mh > 0.25 and hh < small * mh and label not in ("comma", "period", "cdot", "prime", "eq"):
            out.append((g, f"small: {hh:.2f} cells high, the others {mh:.2f}"))
        elif label == "comma" and t > 0.06:
            out.append((g, f"begins {t:.2f} cells UNDER the line (the others {mt:+.2f}): hangs apart from its number"))
        elif abs(b - mb) > max(0.24, 4.0 * sb) and abs(t - mt) > max(0.24, 4.0 * st) and (b - mb) * (t - mt) > 0:
            out.append((g, f"stands {(b - mb + t - mt) / 2:+.2f} cells off the others (ink {t:+.2f} .. {b:+.2f}, "
                           f"theirs {mt:+.2f} .. {mb:+.2f})"))
    return out


def _mark_unusual(lib: Library) -> list[str]:
    """Mark (``meta["unusual"]``) the instances that differ from the others of their symbol
    (``misfit``) - and KEEP them.  Returns the names of the few that are left out.

    For a day (decision 141) all of them were left out, 147 of 4689: readers of rendered pages
    had taken a small digit for an index and a raised minus for a sign in an exponent.  Then
    every one of them was looked at where it was written (`tools.glyph_audit --context`): they
    are ordinary writing of his.  The signs "off the line" are signs beside fractions; the
    "small" digits and letters stand in numerators and denominators and under roots, where he
    writes smaller.  The user: such glyphs are his writing and make a page natural.  What had
    made them stand out was the choice of an instance, which let "not used recently" win over
    "fits here" (`layout.Hand.choose`) - repaired there.  Decision 152.

    Left out is only what is not the symbol as he writes it: an «i» or «j» without its dot (the
    «i» cut out of a quickly written «sin») - a mark of two parts needs both, as a colon does."""
    groups: dict[tuple[str, int], list[Glyph]] = defaultdict(list)
    for g in lib.glyphs:
        if g.label != "word" and not g.label.startswith("pair:"):
            groups[(g.label, g.level)].append(g)
    bad: dict[int, str] = {}
    for (label, level), gs in groups.items():
        for g, why in misfit(label, gs):
            g.meta["unusual"] = why
            if label in ("i", "j") and why.startswith("small") and _parts(g) < 2:
                bad[g.id] = "written without its dot"
    names = [f"{g.label}@{g.origin} ({bad[g.id]})" for g in lib.glyphs if g.id in bad]
    if bad:
        keep = [g for g in lib.glyphs if g.id not in bad]
        lib.glyphs = []
        lib.by_label.clear()
        lib.words.clear()
        for g in keep:
            lib.add(g)
    return names


def _parts(g: Glyph, share: float = 0.04) -> int:
    """Number of separate pieces of ink that hold at least ``share`` of the glyph's ink."""
    import cv2
    n, lab = cv2.connectedComponents((g.a > 0.3).astype(np.uint8), connectivity=8)
    mass = np.array([float(g.a[lab == i].sum()) for i in range(1, n)])
    return int((mass >= share * mass.sum()).sum()) if len(mass) else 0


def _drop_outliers(lib: Library) -> list[str]:
    """Remove glyphs that cannot be a clean instance of their label: a "fraction bar" as tall as a
    digit, a letter twice as large as its siblings.  Such blobs are a symbol fused with a neighbour
    that slipped through the alignment."""
    import cv2

    groups: dict[tuple[str, int], list[Glyph]] = defaultdict(list)
    for g in lib.glyphs:
        if g.label != "word" and not g.label.startswith("pair:"):
            groups[(g.label, g.level)].append(g)
    bad: set[int] = set()
    for (label, level), gs in groups.items():
        areas = np.array([float((g.a > 0.3).sum()) for g in gs])
        hs = np.array([float(g.a.shape[0]) for g in gs])
        for g, area in zip(gs, areas):
            ys = np.where((g.a > 0.3).any(1))[0]
            ink_h = (ys.max() - ys.min() + 1) if len(ys) else 0
            if label in THIN and ink_h > THIN[label] * PPC:
                bad.add(g.id)
            if label in ("colon", "semicolon", "div"):
                # two marks, one above the other: with one of them faint a «:» is a «.» - or, as a
                # sign of division, a «·» («1/6 : (1 - 25/36)» read as a product)
                n, lab_, st, cen = cv2.connectedComponentsWithStats((g.a > 0.3).astype(np.uint8), connectivity=8)
                mass = np.array([float(g.a[lab_ == i].sum()) for i in range(n)])
                mass[0] = 0.0
                if sum(1 for i in range(1, n) if mass[i] >= 0.16 * mass.sum()) < 2:
                    bad.add(g.id)
            if label == "eq":
                # an equals sign is two strokes, one above the other
                n, lab_, st, cen = cv2.connectedComponentsWithStats((g.a > 0.3).astype(np.uint8), connectivity=8)
                mass = np.array([float(g.a[lab_ == i].sum()) for i in range(n)])
                mass[0] = 0.0
                big = [i for i in range(1, n) if mass[i] >= 0.24 * mass.sum()]
                if len(big) < 2 or np.ptp([cen[i][1] for i in big]) < 0.13 * PPC:
                    bad.add(g.id)  # one stroke is missing, faint, or the two have run together
        if label in STRETCHY or len(gs) < 5:
            continue
        ma, mw = float(np.median(areas)), float(np.median([g.w for g in gs]))
        mh = float(np.median([g.asc + g.desc for g in gs]))
        for g, area in zip(gs, areas):
            if area > 1.9 * ma or g.w > 1.8 * mw + 10 or (g.asc + g.desc) > 1.7 * mh + 10:
                bad.add(g.id)
        del hs
    names = [f"{g.label}@{g.origin}" for g in lib.glyphs if g.id in bad]
    if bad:
        keep = [g for g in lib.glyphs if g.id not in bad]
        lib.glyphs = []
        lib.by_label.clear()
        lib.words.clear()
        for g in keep:
            lib.add(g)
    return names


def build_library(pages: list[str] | None = None) -> tuple[Library, list[str]]:
    lib = Library()
    stats = Stats()
    log: list[str] = []
    if pages is None:
        from .harvest import template_photos
        here = places.current().harvest
        pages = sorted(p.stem for p in here.glob("sample-*.txt"))
        pages += sorted(p for p in template_photos() if (here / f"{p}.txt").exists())
    for name in pages:
        harvest_page(lib, stats, name, log)
    finish(lib, stats)
    words_into_letters(lib, log)
    lib.stats.pop("word_ends", None)  # (a statistic of an abandoned rule)
    return lib, log


def words_into_letters(lib: Library, log: list[str]) -> None:
    """What a build does to the written words once they are harvested: where each is cut into
    its letters (``wordcut.cut_words``, with what the library's wordcuts.txt says), and which
    letters must never be taken for another word."""
    from .wordcut import FIT_FLAG, cut_words
    n = cut_words(lib, log=log)
    flagged = sum(1 for gs in lib.words.values() for g in gs if max(g.meta.get("fit") or [0]) >= FIT_FLAG)
    log.append(f"{n} written words cut into letters ({flagged} with a letter that fits its template badly: "
               f"python -m tools.word_sheets --flag)")
    # which ink belongs to which letter: a letter left without ink of its own must never be reused
    # (it would silently drop a letter from a word); found here once, for every later render
    from .wordsynth import Source, WordSynth, as_seen
    lost = []
    synth = WordSynth(lib, np.random.default_rng(0))
    for src in synth.sources:
        src.g.meta["starved"] = [int(k) for k in src.starved()]
        lost += [f"{src.text}[{k}]={src.chars[k]} ({src.g.origin})" for k in src.g.meta["starved"]]
    # ... and the same for a word as it was cut before a cut of it was moved in the window: by
    # that it is chosen (``wordsynth.as_seen``)
    for gs in lib.words.values():
        for g in gs:
            if g.meta.get("seen"):
                was = Source(as_seen(g), 0)
                if was.ok:
                    was.load()
                g.meta["seen"]["starved"] = [int(k) for k in was.starved()] if was.ok else []
    log.append(f"letters without ink of their own, or with ink that is not theirs (not reused): {len(lost)}"
               + (": " + ", ".join(lost) if lost else ""))
