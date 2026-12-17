"""Alignment of a template page of symbols and formulas (pages A*, F*) with its known content.

  python -m tools.template_math propose A1 [A2 ...] [--force]   manifest + prepared page -> harvest/<page>.txt
  python -m tools.template_math sheet   A1 [--rows 5,6] [--scale 1.2]   all (or some) rows as aligned, blobs numbered
                                                                -> out/harvest/<page>/rows_<n>.png

The rows of such a page are lists of items a cell apart (``0  1  2 ...``, ``x^2  y^3 ...``), and
what every row holds is in ``template/manifest.txt``.  So nothing has to be read: the blobs of a
row are cut into its items at the widest gaps, and inside an item they are dealt out to its
symbols from left to right - a symbol takes as many blobs as it is usually written with (``=``
two, ``i`` two, ``%`` three), exponents must lie high and indices low, marks over letters are
the flat blobs above them.  Every item in which that did not come out evenly is listed with a
``?``; all rows are then looked at on the sheets and corrected by hand in ``harvest/<page>.txt``,
which from then on is the truth (see harvest/README.md for its syntax).

Which row of the page is which row of the manifest: in order, the first row being the page code.
``harvest/hints/<page>.txt`` says what differs:  ``L7: ~`` - this row is crossed out (junk);
``L9: 8`` - this row is row 8 of the manifest (if the order was changed); ``L8: +`` - this row of
the page is the lower part of the row above (a tall row - integrals with their limits, a system
of two lines - that the page was divided through); ``J: 12 13`` - these blobs are not writing
(a staple, a stray dot): they are left out before the rows are cut into items.

Items with a structure (a fraction, a root, an operator with limits, tall brackets, a mark over
several letters, a system) are not dealt out from left to right: the item is laid out the way it
is written (``expected``: a rough picture of where every symbol of it stands), the picture is
fitted onto the blobs, the strokes that span others (fraction bar, root sign, overline) take
the blob of their shape, and every other blob goes to the symbol it lies nearest to.
"""
from __future__ import annotations

import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter import mathparse as mp  # noqa: E402
from handwriter.harvest import _MATH_TOK, _TEXT_TOK, PagePrep, parse_annotated, prepare  # noqa: E402
from handwriter.inline import MathSeg, TextSeg, UnderlineSeg, parse_inline  # noqa: E402
from handwriter.template import _dims, _w_label, load_manifest  # noqa: E402

# how many blobs a symbol is usually written with, and how many it may have
TYPICAL = {"eq": 2, "i": 2, "j": 2, "colon": 2, "semicolon": 2, "excl": 2, "percent": 3, "approx": 2, "le": 2, "ge": 2,
           "equiv": 3, "pm": 2, "ldots": 3, "numero": 2, "subseteq": 2}
MOST = {"percent": 3, "equiv": 3, "ldots": 3, "numero": 3, "Rightarrow": 3, "Leftrightarrow": 4, "ne": 3, "notin": 2,
        "Pi": 3, "pi": 3, "H": 3, "I": 3, "Xi": 3}
MARKS = ("overline", "hat", "tilde", "vec")
STRUCTURES = ("frac", "sqrt", "op", "binom", "cases", "accent")
SPANNING = ("fracbar", "overline", "underline", "radical")
LOW = ("comma", "period", "ldots")  # these lie at the line
HIGH = ("prime", "degree")  # ... and these above the small letters
SPECK = 100  # raster pixels: smaller blobs are dust (the smallest stroke, a minus in an exponent, has 500)
PALE = 0.4  # of the usual darkest point of a piece of writing: ink left of the rows that stays under it is no writing


class Blob:
    def __init__(self, prep: PagePrep, cid: int):
        c = prep.comps[cid]
        p = prep.ppc
        self.id = cid
        self.l, self.r, self.t, self.b = c.x0 / p, c.x1 / p, c.y0 / p, c.y1 / p
        self.w, self.h = self.r - self.l, self.b - self.t
        self.cx, self.cy = 0.5 * (self.l + self.r), 0.5 * (self.t + self.b)
        self.area = c.area


class Sym:
    """One thing of an item that takes blobs: a symbol, or one letter of a function name."""

    def __init__(self, label: str, role: str, pos: int, script: str = "", fn: tuple[int, int] | None = None):
        self.label, self.role, self.pos, self.script, self.fn = label, role, pos, script, fn
        self.blobs: list[int] = []
        self.unit: tuple = (pos, label)
        self.structured = False
        self.doubt: list[str] = []  # what about it made the program unsure, in words (``doubts``)

    @property
    def typical(self) -> int:
        return TYPICAL.get(self.label, 1)

    @property
    def most(self) -> int:
        return max(MOST.get(self.label, 2), self.typical)


NAMED = {"fracbar": "the fraction bar", "radical": "the root sign", "casesbrace": "the curly brace",
         "overline": "the bar over it", "hat": "the hat", "tilde": "the tilde", "vec": "the arrow over it",
         "underline": "the line under it", "evalbar": "the tall bar", "comma": "the comma", "period": "the full stop",
         "ldots": "the dots", "prime": "the prime", "degree": "the degree sign"}


def called(s: Sym, group: bool = False) -> str:
    """A symbol as the user is told about it: the sign itself, with what it is where that helps
    ("the index «i»", "the comma"); ``group``: the whole unit it belongs to (a function name)."""
    from handwriter.symbols import BY_LABEL
    label = s.unit[1] if group and s.fn is not None else s.label
    if label in NAMED:
        return NAMED[label]
    if label.startswith(("fn:", "word:")):
        name = label.split(":", 1)[1]
    else:
        entry = BY_LABEL.get(label)
        name = (entry.unicode[:1] if entry is not None and entry.unicode else "") or label
    return {"sub": "the index ", "sup": "the exponent "}.get(s.role, "") + "«" + name + "»"


def doubts(s: Sym, part: list[Blob], shared: bool, vc: float) -> list[str]:
    """Why a symbol that ``deal`` gave ``part`` cost something - the terms of its price there, one
    sentence each.  (Read off the assignment that was chosen: nothing is dealt differently.)"""
    name = called(s)
    if shared:
        return [f"{name} has no ink of its own: it touches the symbol before it (one piece of ink for both)"]
    out: list[str] = []
    c = len(part)
    if c != s.typical:
        out.append(f"{name} is in {c} piece{'s' if c != 1 else ''} of ink (usually {s.typical})")
    cy = float(np.mean([b.cy for b in part]))
    low = s.label in LOW or (s.label not in HIGH and s.role == "sub")  # (it belongs under the middle of the row ...)
    high = s.label in HIGH or (s.label not in LOW and s.role == "sup")  # (... over it)
    kind = "an index" if s.role == "sub" and s.label not in LOW else "an exponent" if s.role == "sup" and s.label not in HIGH else "it"
    if low and (vc + 0.05) - cy > 0:
        out.append(f"{name} stands higher than {kind} usually does")
    elif high and cy - (vc - 0.05) > 0:
        out.append(f"{name} stands lower than {kind} usually does")
    if c > 1 and max(b.r for b in part) - min(b.l for b in part) > 1.1:
        out.append(f"the pieces of {name} lie far apart")
    return out


def item_syms(src: str, math: bool) -> tuple[str, list[Sym]]:
    """(clean source of the item, its symbols in reading order)."""
    clean, leaves = parse_annotated(f"${src}$" if math else src)
    out: list[Sym] = []
    for lf in leaves:
        script = next((p for p in reversed(lf.path) if p.startswith("script") and p.split(":")[1] in ("sub", "sup")), "")
        if lf.label.startswith("fn:"):
            name = lf.label[3:]
            for i, ch in enumerate(name):
                out.append(Sym(ch, lf.role, lf.pos, script, fn=(i, len(name))))
                out[-1].unit = (lf.pos, lf.label)
        elif lf.label == "word":
            out.append(Sym("word:" + lf.text, lf.role, lf.pos, script))
        else:
            out.append(Sym(lf.label, lf.role, lf.pos, script))
        if not lf.label.startswith("fn:"):
            out[-1].unit = (lf.pos, "word" if lf.label == "word" else lf.label)
        out[-1].structured = any(p.split(":")[0].rstrip("0123456789") in STRUCTURES and not p.startswith("delim")
                                 or (p.startswith("delim") and lf.tall) for p in lf.path) or lf.label in SPANNING \
            or lf.label in ("int", "iint", "sum", "prod", "casesbrace") or lf.role in ("lim_lo", "lim_hi")
    return clean, out


def annotate(clean: str, syms: list[Sym], math: bool) -> str:
    """The clean source with ``@blobs`` after every symbol (function names letter by letter)."""
    def ann(s: Sym) -> str:
        return "@" + ("+".join(str(b) for b in sorted(s.blobs)) if s.blobs else "-")
    out, at = [], 0
    by_pos: dict[int, list[Sym]] = {}
    for s in syms:
        by_pos.setdefault(s.pos, []).append(s)
    for pos in sorted(by_pos):
        group = by_pos[pos]
        out.append(clean[at:pos])
        if group[0].fn is not None:
            m = re.match(r"\\[a-zA-Z]+(\{[a-z]+\})?\s?", clean[pos:])
            out.append(r"\fn{" + " ".join(s.label + ann(s) for s in group) + "} ")
            at = pos + m.end()
        else:
            m = _MATH_TOK.match(clean, pos) if (math or "$" in clean[:pos]) else _TEXT_TOK.match(clean, pos)
            out.append(m.group(0) + "".join(ann(g) for g in group) + " ")
            at = m.end()
    out.append(clean[at:])
    return re.sub(r" +([\^_}$])", r"\1", "".join(out)).strip()


def order(blobs: list[Blob]) -> list[Blob]:
    """Left to right; blobs that stand on top of each other (the strokes of ``=``, an exponent over
    an index, a dot over its letter) form one column and come top to bottom."""
    rest = sorted(blobs, key=lambda b: b.l)
    cols: list[list[Blob]] = []
    for b in rest:
        for col in cols[-2:]:
            if any(min(b.r, o.r) - max(b.l, o.l) >= 0.5 * min(b.w, o.w)
                   and min(b.b, o.b) - max(b.t, o.t) <= 0.3 * min(b.h, o.h) for o in col):
                col.append(b)
                break
        else:
            cols.append([b])
    return [b for col in cols for b in sorted(col, key=lambda b: b.t)]


def deal(syms: list[Sym], blobs: list[Blob], vc: float) -> tuple[float, list[list[Blob]]] | None:
    """Blobs (in order) to symbols (in order): the cheapest way that uses every blob."""
    n, m = len(blobs), len(syms)
    INF = 1e9
    best = np.full((m + 1, n + 1), INF)
    back = np.zeros((m + 1, n + 1), int)
    best[0, 0] = 0.0
    for j, s in enumerate(syms, start=1):
        for i in range(n + 1):
            if j > 1 and i >= 1 and best[j - 1, i] + 1.5 < best[j, i]:
                # it touches the symbol before it: the two are one blob (the same number on both)
                best[j, i] = best[j - 1, i] + 1.5
                back[j, i] = 0
            for c in range(1, s.most + 1):
                if i - c < 0 or best[j - 1, i - c] >= INF:
                    continue
                part = blobs[i - c:i]
                cost = 0.0 if c == s.typical else (0.6 if s.label in MOST or s.label in TYPICAL else 1.0) * abs(c - s.typical)
                cy = float(np.mean([b.cy for b in part]))
                if s.label in LOW:
                    cost += 4.0 * max(0.0, (vc + 0.05) - cy)
                elif s.label in HIGH:
                    cost += 4.0 * max(0.0, cy - (vc - 0.05))
                elif s.role == "sup":
                    cost += 4.0 * max(0.0, cy - (vc - 0.05))
                elif s.role == "sub":
                    cost += 4.0 * max(0.0, (vc + 0.05) - cy)
                if c > 1:  # the parts of one symbol lie together
                    span = max(b.r for b in part) - min(b.l for b in part)
                    cost += 2.0 * max(0.0, span - 1.1)
                if best[j - 1, i - c] + cost < best[j, i]:
                    best[j, i] = best[j - 1, i - c] + cost
                    back[j, i] = c
    if best[m, n] >= INF:
        return None
    out, i = [], n
    for j in range(m, 0, -1):
        c = int(back[j, i])
        out.append(blobs[i - c:i] if c else blobs[i - 1:i])
        i -= c
    return float(best[m, n]), out[::-1]


def assign_item(syms: list[Sym], blobs: list[Blob], vc: float) -> float | None:
    """Give the blobs of an item to its symbols.  Returns the cost (0 = came out evenly; None = could not)."""
    for s in syms:
        s.blobs, s.doubt = [], []
    rest = list(blobs)
    marks = [s for s in syms if s.label in MARKS]
    if marks:
        # a mark over a letter: a flat blob with another blob under it
        cand = [b for b in rest if b.h < 0.7
                and any(o is not b and o.t >= b.cy - 0.05 and o.cy > b.cy + 0.3
                        and min(b.r, o.r) - max(b.l, o.l) > 0.3 * min(b.w, o.w) for o in rest)]
        cand = sorted(sorted(cand, key=lambda b: b.t)[:len(marks)], key=lambda b: b.l)
        if len(cand) != len(marks):
            return None
        for s, b in zip(marks, cand):
            s.blobs = [b.id]
            rest.remove(b)
    body = [s for s in syms if s.label not in MARKS]
    rest = order(rest)
    # an exponent and an index of one letter stand on top of each other: either may come first
    pairs = sorted({s.script.split(":")[0] for s in body if s.script})
    both = [p for p in pairs if {s.script for s in body if s.script.startswith(p + ":")} >= {p + ":sub", p + ":sup"}]
    best = None
    for flips in product((False, True), repeat=len(both)):
        seq = list(body)
        for p, flip in zip(both, flips):
            if flip:
                sub = [s for s in seq if s.script == p + ":sub"]
                sup = [s for s in seq if s.script == p + ":sup"]
                i0 = min(seq.index(s) for s in sub + sup)
                seq = [s for s in seq if s not in sub and s not in sup]
                seq[i0:i0] = sup + sub
        res = deal(seq, rest, vc)
        if res is not None and (best is None or res[0] < best[0]):
            best = (res[0], seq, res[1])
    if best is None:
        return None
    before: list[Blob] = []
    for s, part in zip(best[1], best[2]):
        s.blobs = [b.id for b in part]
        s.doubt = doubts(s, part, len(part) == 1 and any(b is part[0] for b in before), vc)
        before = part
    if not marks and all(s.fn is not None and s.pos == syms[0].pos for s in syms):
        # A function name is taken as one piece: its letters run into each other, and a letter cut
        # out of it under the wrong name would be a wrong symbol on a page some day.  (The letters
        # themselves are on the page of Latin letters.)
        for s in syms:
            s.blobs, s.doubt = [b.id for b in rest], []
        return 0.0
    return best[0]


def row_of(prep: PagePrep) -> dict[int, int]:
    """The row of every blob: the one the page was divided into - except for a small blob that lies
    much nearer to another row (the line between two rows may pass between a letter and the dot
    under it: the dots of two ``!`` were counted to the row below)."""
    cen = np.array(prep.lines)
    out = {}
    for c in prep.comps.values():
        v = prep.v0 + c.cy / prep.ppc
        k = int(np.argmin(np.abs(cen - v)))
        small = (c.y1 - c.y0) < 0.6 * prep.ppc
        out[c.id] = k if small and abs(cen[k] - v) < 0.9 and abs(cen[c.line] - v) > 1.6 else c.line
    return out


def expected(clean: str) -> dict[tuple, tuple[float, float, float, float]]:
    """A rough picture of an item as it is written: (position in the source, label) of every symbol
    -> (centre x, centre y, width, height) in cells, y down, the baseline at 0."""
    out: dict[tuple, tuple[float, float, float, float]] = {}

    def put(pos: int, label: str, cx: float, cy: float, w: float, h: float) -> None:
        out[(pos, label)] = (cx, cy, max(w, 0.05), max(h, 0.05))

    def lay(n, x: float, y: float, s: float, off: int) -> float:
        if isinstance(n, mp.Sym):
            w = _w_label(n.label) * s
            cy = y - {"comma": 0.0, "period": 0.05, "prime": 0.95, "degree": 0.95}.get(n.label, 0.45) * s
            put(off + n.pos, n.label, x + w / 2, cy, w, (1.6 if n.tall else 0.9) * s)
            return w
        if isinstance(n, mp.Fn):
            w = _dims(n)[0] * s
            put(off + n.pos, "fn:" + n.name, x + w / 2, y - 0.45 * s, w, s)
            return w
        if isinstance(n, mp.Text):
            w = _dims(n)[0] * s
            put(off + n.pos, "word", x + w / 2, y - 0.4 * s, w, s)
            return w
        if isinstance(n, mp.Space):
            return _dims(n)[0] * s
        if isinstance(n, mp.Row):
            x0 = x
            for c in n.items:
                x += lay(c, x, y, s, off)
            return x - x0
        if isinstance(n, mp.Script):
            bw = lay(n.base, x, y, s, off) if n.base is not None else 0.0
            _, ba, bd = _dims(n.base) if n.base is not None else (0.0, 1.0, 0.3)
            x1 = x + bw
            for q in n.prime_pos:
                put(off + q, "prime", x1 + 0.1 * s, y - max(0.95, ba - 0.1) * s, 0.2 * s, 0.4 * s)
                x1 += 0.2 * s
            sw = 0.0
            if n.sup is not None:
                sw = max(sw, lay(n.sup, x1, y - max(0.65, ba - 0.45) * s, 0.62 * s, off))
            if n.sub is not None:
                sw = max(sw, lay(n.sub, x1, y + max(0.35, bd + 0.1) * s, 0.62 * s, off))
            return x1 - x + sw
        if isinstance(n, (mp.Frac, mp.Binom)):
            top, bot = (n.num, n.den) if isinstance(n, mp.Frac) else (n.top, n.bottom)
            tw, ta, td = _dims(top)
            bw, ba, bd = _dims(bot)
            k = 0.9 * s
            side = 0.15 * s if isinstance(n, mp.Frac) else 0.5 * s
            w = max(tw, bw) * k + 2 * side
            axis = y - 0.35 * s
            if isinstance(n, mp.Frac):
                put(off + n.pos, "fracbar", x + w / 2, axis, w, 0.1 * s)
            else:
                h = (ta + td + ba + bd) * k + 0.4 * s
                put(off + n.pos, "lparen", x + 0.2 * s, axis, 0.4 * s, h)
                put(off + n.pos, "rparen", x + w - 0.2 * s, axis, 0.4 * s, h)
            lay(top, x + (w - tw * k) / 2, axis - (0.2 + max(td - 0.3, 0.0)) * s, k, off)
            lay(bot, x + (w - bw * k) / 2, axis + (0.2 + 0.9 * min(ba, 1.2)) * s, k, off)
            return w
        if isinstance(n, mp.Sqrt):
            bw, ba, bd = _dims(n.body)
            w = (bw + 0.6) * s
            put(off + n.pos, "radical", x + w / 2, y - (ba - bd) / 2 * s, w, (ba + bd + 0.2) * s)
            if n.index is not None:
                lay(n.index, x, y - 0.8 * s, 0.5 * s, off)
            lay(n.body, x + 0.6 * s, y, s, off)
            return w
        if isinstance(n, mp.BigOp):
            if n.label in ("int", "iint", "iiint", "oint"):
                ow = (0.6 if n.label in ("int", "oint") else 1.1) * s
                put(off + n.pos, n.label, x + ow / 2, y - 0.4 * s, ow, 2.0 * s)
                sw = 0.0
                if n.sub is not None:
                    sw = max(sw, lay(n.sub, x + 0.7 * ow, y + 0.7 * s, 0.62 * s, off))
                if n.sup is not None:
                    sw = max(sw, lay(n.sup, x + ow + 0.1 * s, y - 1.25 * s, 0.62 * s, off) + 0.3 * ow + 0.1 * s)
                return ow * 0.7 + max(sw, 0.3 * ow)
            is_fn = n.label.startswith("fn:")
            ow = (0.55 * (len(n.label) - 3) + 0.3 if is_fn else 1.0) * s
            lw = max([_dims(t)[0] * 0.62 * s for t in (n.sub, n.sup) if t is not None], default=0.0)
            w = max(ow, lw)
            put(off + n.pos, n.label, x + w / 2, y - (0.45 if is_fn else 0.5) * s, ow, (1.0 if is_fn else 1.4) * s)
            if n.sub is not None:
                lay(n.sub, x + (w - _dims(n.sub)[0] * 0.62 * s) / 2, y + (0.65 if is_fn else 0.9) * s, 0.62 * s, off)
            if n.sup is not None:
                lay(n.sup, x + (w - _dims(n.sup)[0] * 0.62 * s) / 2, y - 1.5 * s, 0.62 * s, off)
            return w
        if isinstance(n, mp.Delim):
            bw, ba, bd = _dims(n.body)
            cy, h = y - (ba - bd) / 2 * s, (ba + bd) * s
            x0 = x
            if n.left:
                put(off + n.lpos, n.left, x + 0.2 * s, cy, 0.4 * s, h)
                x += 0.45 * s
            x += lay(n.body, x, y, s, off)
            if n.right:
                put(off + n.rpos, n.right, x + 0.2 * s, cy, 0.4 * s, h)
                x += 0.45 * s
            return x - x0
        if isinstance(n, mp.Accent):
            bw = lay(n.body, x, y, s, off)
            ba = _dims(n.body)[1]
            put(off + n.pos, n.kind, x + bw / 2, y + 0.3 * s if n.kind == "underline" else y - (ba + 0.15) * s, bw, 0.15 * s)
            return bw
        if isinstance(n, mp.Cases):
            k = len(n.rows)
            put(off + n.pos, "casesbrace", x + 0.25 * s, y - 0.35 * s, 0.5 * s, (k + 0.3) * s)
            w = 0.0
            for i, row in enumerate(n.rows):
                xx = x + 0.7 * s
                for c in row:
                    xx += lay(c, xx, y - 0.35 * s + (i - (k - 1) / 2) * 1.1 * s + 0.35 * s, s, off) + 1.0 * s
                w = max(w, xx - x - 1.0 * s)
            return w
        raise TypeError(type(n))

    def segs(items: list, x: float) -> float:
        for sg in items:
            if isinstance(sg, MathSeg):
                x += lay(sg.tree, x, 0.0, 1.0, sg.pos) + 0.3
            elif isinstance(sg, UnderlineSeg):
                x = segs(sg.body, x)
            elif isinstance(sg, TextSeg):
                for m in _TEXT_TOK.finditer(sg.text):
                    tok = m.group(0)
                    if tok.isspace():
                        x += 0.8
                        continue
                    word = len(tok) > 1 or tok.isalpha()
                    w = 0.85 * len(tok) if word else 0.4
                    from handwriter.symbols import TEXT_INPUT
                    put(sg.pos + m.start(), "word" if word else TEXT_INPUT.get(tok, tok), x + w / 2, -0.4, w, 1.0)
                    x += w
        return x

    segs(parse_inline(clean).segs, 0.0)
    return out


def match_item(clean: str, syms: list[Sym], blobs: list[Blob]) -> float | None:
    """Give the blobs of an item with a structure to its symbols by where they lie.
    Returns the cost (0 = every symbol has the number of blobs it is usually written with)."""
    for sy in syms:
        sy.blobs, sy.doubt = [], []
    exp = expected(clean)
    units: dict[tuple, list[Sym]] = {}
    for sy in syms:
        units.setdefault(sy.unit, []).append(sy)
    if any(u not in exp for u in units) or not blobs:
        return None
    keys = list(units)
    E = np.array([exp[u] for u in keys], float)  # cx, cy, w, h
    # the picture onto the blobs: box onto box
    ex0, ex1 = float((E[:, 0] - E[:, 2] / 2).min()), float((E[:, 0] + E[:, 2] / 2).max())
    ey0, ey1 = float((E[:, 1] - E[:, 3] / 2).min()), float((E[:, 1] + E[:, 3] / 2).max())
    bx0, bx1 = min(b.l for b in blobs), max(b.r for b in blobs)
    by0, by1 = min(b.t for b in blobs), max(b.b for b in blobs)
    ax, ay = (bx1 - bx0) / max(ex1 - ex0, 0.1), (by1 - by0) / max(ey1 - ey0, 0.1)
    fit = [ax, bx0 - ax * ex0, ay, by0 - ay * ey0]
    owner: dict[int, int] = {}  # blob id -> unit index
    free = list(blobs)
    # strokes that span other symbols take the blob of their shape
    spans = sorted((i for i, u in enumerate(keys) if u[1] in SPANNING), key=lambda i: -E[i, 2])
    for i in spans:
        X, Y = fit[0] * E[i, 0] + fit[1], fit[2] * E[i, 1] + fit[3]
        Wd, Hd = fit[0] * E[i, 2], fit[2] * E[i, 3]
        best = None
        for b in free:
            if keys[i][1] == "radical":
                if b.w < 0.45 * Wd or b.h < 0.5:
                    continue
                c = abs(b.l - (X - Wd / 2)) + abs(b.r - (X + Wd / 2)) + 0.5 * abs(b.t - (Y - Hd / 2))
            else:
                if b.w < 2.0 * b.h or b.w < 0.3:
                    continue
                c = abs(b.cy - Y) / 0.4 + abs(b.cx - X) / max(0.5 * Wd, 0.3) + abs(b.w - Wd) / max(Wd, 0.3)
            if best is None or c < best[0]:
                best = (c, b)
        if best is not None:
            owner[best[1].id] = i
            free.remove(best[1])
    others = [i for i in range(len(keys)) if i not in spans]
    if others:
        for _ in range(4):
            got: dict[int, list[Blob]] = {}
            for b in free:
                best = None
                for i in others:
                    X, Y = fit[0] * E[i, 0] + fit[1], fit[2] * E[i, 1] + fit[3]
                    Wd, Hd = abs(fit[0]) * E[i, 2], abs(fit[2]) * E[i, 3]
                    dx, dy = abs(b.cx - X), abs(b.cy - Y)
                    c = np.hypot(max(0.0, dx - Wd / 2) + 0.35 * dx, (max(0.0, dy - Hd / 2) + 0.35 * dy) * 1.3)
                    if b.w > 2.5 * b.h and b.w > 0.8 and keys[i][1] not in ("minus", "eq", "equiv", "to", "sim", "approx"):
                        c += 0.6  # a long flat stroke is no letter
                    if best is None or c < best[0]:
                        best = (c, i)
                owner[b.id] = best[1]
                got.setdefault(best[1], []).append(b)
            # the picture fitted again through what has been found
            idx = [i for i in range(len(keys)) if any(o == i for o in owner.values())]
            if len(idx) < 3:
                break
            cen = {i: (np.mean([b.cx for b in blobs if owner.get(b.id) == i]),
                       np.mean([b.cy for b in blobs if owner.get(b.id) == i])) for i in idx}
            for a, col in ((0, 0), (2, 1)):
                xs = np.array([E[i, col] for i in idx])
                ys = np.array([cen[i][0 if col == 0 else 1] for i in idx])
                if np.ptp(xs) > 0.3:
                    k, d = np.polyfit(xs, ys, 1)
                    if 0.4 * abs(fit[a]) < abs(k) < 2.5 * abs(fit[a]):
                        fit[a], fit[a + 1] = float(k), float(d)
    cost = 0.0
    by_unit: dict[int, list[Blob]] = {}
    for b in blobs:
        if b.id in owner:
            by_unit.setdefault(owner[b.id], []).append(b)
    for i, u in enumerate(keys):
        bl = by_unit.get(i, [])
        group = units[u]
        if not bl:
            # it touches a neighbour: the nearest blob is shared
            X, Y = fit[0] * E[i, 0] + fit[1], fit[2] * E[i, 1] + fit[3]
            near = min(blobs, key=lambda b: np.hypot(max(0.0, abs(b.cx - X) - b.w / 2), max(0.0, abs(b.cy - Y) - b.h / 2)))
            bl = [near]
            cost += 1.5
            group[0].doubt.append(f"{called(group[0], group=True)} has no ink of its own: it shares a piece with what stands beside it")
        typical = 1 if group[0].fn is not None else group[0].typical
        if group[0].fn is None and len(bl) != typical:
            cost += 0.5 * abs(len(bl) - typical)
            group[0].doubt.append(f"{called(group[0])} is in {len(bl)} piece{'s' if len(bl) != 1 else ''} of ink (usually {typical})")
        for sy in group:
            sy.blobs = [b.id for b in bl]
    return cost


def merged_rows(prep: PagePrep, hints: dict[int, str]) -> dict[int, int]:
    """The row of every blob, with the rows that the hints join to the row above (``L8: +``)."""
    rows_of = row_of(prep)
    up: dict[int, int] = {}
    for line in sorted(k for k, v in hints.items() if v == "+"):
        up[line] = up.get(line - 1, line - 1)
    return {i: up.get(k, k) for i, k in rows_of.items()}


def split_items(blobs: list[Blob], n: int) -> tuple[list[list[Blob]], float] | None:
    """Cut a row at its n - 1 widest gaps.  Returns the items and how clear the cut was
    (narrowest gap used / widest gap not used)."""
    if len(blobs) < n:
        return None
    bs = sorted(blobs, key=lambda b: b.l)
    gaps, reach = [], bs[0].r
    for i in range(1, len(bs)):
        gaps.append((bs[i].l - reach, i))
        reach = max(reach, bs[i].r)
    cuts = sorted(sorted(gaps, reverse=True)[:n - 1], key=lambda g: g[1])
    used = min((g for g, _ in cuts), default=9.0)
    left = max((g for g, i in gaps if (g, i) not in cuts), default=0.0)
    out, i0 = [], 0
    for _, i in cuts:
        out.append(bs[i0:i])
        i0 = i
    out.append(bs[i0:])
    return out, used / max(left, 0.05)


def read_hints(page: str) -> tuple[dict[int, str], set[int]]:
    """(what is said about rows, blobs that are junk: lines ``J: 12 13``)."""
    f = places.current().harvest / "hints" / f"{page}.txt"
    out: dict[int, str] = {}
    junk: set[int] = set()
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            m = re.match(r"L(\d+)\s*:\s*(\S+)", line)
            if m:
                out[int(m.group(1))] = m.group(2)
            elif line.startswith("J:"):
                junk.update(int(t) for t in line[2:].split())
    return out, junk


def table_items(prep: PagePrep, blobs: list[Blob], n_rows: int, n_cols: int) -> tuple[list[list[Blob]], list[int], list[float]] | None:
    """A row of the template that is a TABLE (``TABLE: x_i & 1 & 2 \\\\ p_i & 0{,}1 & 0{,}9``): (the
    ink of its cells - top row first, as the manifest names them -, the pieces of ink that are
    its rules, for every row of cells its line).  None: fewer pieces of ink than cells.

    The line of a row of cells is what ``prep.lines`` is for any other row, the MIDDLE of its
    writing - not where the writing stands: ``deal`` asks whether a comma lies under that line
    and an index under it, and measured from the feet of the digits every comma and every index
    of a table was "too high" (the friend's table: eight doubts, five of them its commas).

    The rules are what is too long to be in a cell: a piece of ink more than 0.6 of the table
    wide (the stroke between the rows - or the whole grid, where the strokes touch: one piece),
    or more than half of it tall and thin (a stroke between two columns), or a stroke between
    two cells of one row: a cell and a half tall and far thinner for its height than anything
    that is written (a «1» is a third as wide as it is tall, a stroke a twentieth).  They are not
    harvested (a table of a rendered page is ruled with strokes made for its size) and go to the
    junk of the page.  Until 2026-12-17 a table had no reading of its own: its cells were looked
    for as items side by side along the row - there are two rows of them -, and before that
    could go wrong the long rule had the whole row left out as "crossed out (one stroke
    through the whole row)".

    Where the rules stand says which cell a piece of ink is in: between which two of the strokes
    that cross the table from side to side, between which two that cross it from top to
    bottom (a stroke along the edge of the table is its frame).  A table whose rules cannot be
    counted that way - one is missing, two ran together - is divided by its ink alone: into
    rows where the ink is furthest apart up and down, each row into cells at its widest gaps."""
    if len(blobs) < n_rows * n_cols:
        return None
    left, right = min(b.l for b in blobs), max(b.r for b in blobs)
    top, bottom = min(b.t for b in blobs), max(b.b for b in blobs)
    wide, tall = right - left, bottom - top
    rules = [b for b in blobs if b.w > 0.6 * wide or (b.h > 0.55 * tall and b.h > 1.6 and b.w < 0.35 * b.h)
             or (b.h >= 1.4 and b.w < 0.16 * b.h)]
    ink = [b for b in blobs if b not in rules]
    if len(ink) < n_rows * n_cols:
        return None
    across: list[float] = []  # where a rule crosses the table from side to side (v, cells of the raster) ...
    down: list[float] = []  # ... and from top to bottom (u)
    if rules:
        import cv2
        p = prep.ppc
        x0, x1, y0, y1 = int(left * p), int(right * p) + 1, int(top * p), int(bottom * p) + 1
        mask = np.isin(prep.labels[y0:y1, x0:x1], [b.id for b in rules]).astype(np.uint8)
        reach = int(0.25 * p)  # (a stroke drawn by hand is not level: it counts within a quarter of a cell)

        def lines(m: np.ndarray, least: float) -> list[float]:
            """The middles of the runs of columns of ``m`` that are full to ``least``."""
            full = np.concatenate([[False], m.mean(0) >= least, [False]])
            edge = np.diff(full.astype(np.int8))
            return [0.5 * (s + e) for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0])]
        smeared = np.asarray(cv2.dilate(mask, np.ones((2 * reach + 1, 1), np.uint8)))
        across = [top + y / p for y in lines(smeared.T, 0.6)]
        smeared = np.asarray(cv2.dilate(mask, np.ones((1, 2 * reach + 1), np.uint8)))
        down = [left + x / p for x in lines(smeared, 0.5)]
    inner = lambda marks, a, b: [m for m in marks if a + 0.45 < m < b - 0.45]  # (not the frame of the table)
    across, down = inner(across, top, bottom), inner(down, left, right)
    # rows of cells
    if len(across) == n_rows - 1:
        row_of = lambda b: sum(b.cy > y for y in across)
    else:
        by_y = sorted(ink, key=lambda b: b.cy)
        gaps = sorted(range(1, len(by_y)), key=lambda i: by_y[i].cy - by_y[i - 1].cy, reverse=True)[:n_rows - 1]
        cuts = sorted(0.5 * (by_y[i].cy + by_y[i - 1].cy) for i in gaps)
        row_of = lambda b: sum(b.cy > y for y in cuts)
    rows: list[list[Blob]] = [[] for _ in range(n_rows)]
    for b in ink:
        rows[min(row_of(b), n_rows - 1)].append(b)
    items: list[list[Blob]] = []
    bases: list[float] = []
    for r in rows:
        if len(down) == n_cols - 1:
            cells: list[list[Blob]] = [[] for _ in range(n_cols)]
            for b in sorted(r, key=lambda b: b.l):
                cells[min(sum(b.cx > x for x in down), n_cols - 1)].append(b)
        else:
            cut = split_items(r, n_cols)
            if cut is None:
                return None
            cells = cut[0]
        items += cells
        mids = [b.cy for b in r if b.h >= 0.45] or [b.cy for b in r]
        bases.append(float(np.median(mids)) if mids else 0.5 * (top + bottom))
    return items, [b.id for b in rules], bases


def crossed_out(blobs: list[Blob], n_items: int) -> bool:
    """A row of several items struck out with one long stroke: the stroke joins the items, so one
    piece of ink spans most of the row - which no item of a row of items does (they stand a cell
    apart).  Not asked of rows with fewer than four items: one formula may well be one piece of
    ink under a long fraction bar.  And never of a table: its rule is such a stroke."""
    if n_items < 4 or not blobs:
        return False
    extent = max(b.r for b in blobs) - min(b.l for b in blobs)
    return extent > 6.0 and max(b.w for b in blobs) > 0.6 * extent


def left_of_the_rows(comps: dict, rows_of: dict[int, int], ppc: int) -> set[int]:
    """The pieces of ink that are no writing because of where they lie.

    The fold of the notebook and its staples show at the edge of the photo, left of where every
    row begins: what lies clearly left of the rows (1.2 cells) is not writing.

    And so is what ends before the rows begin and is PALE.  Beside the fold the printed lines lie
    in shadow and come out as faint dashes, a cell long, right in front of the first symbol of a
    row - which was given them (a stranger's page of integrals: eight first symbols with a dash
    before them; they would have been written with it).  Such ink is a fifth to a third as dark
    as writing where it is darkest; the palest first symbol of a row on the author's ten pages
    is half as dark.  (``comps``: number -> piece with x0, x1, area, peak; ``rows_of``: number
    -> its row, 0 the page code.)"""
    starts = []
    for line in sorted(set(rows_of.values())):
        ls = [comps[i].x0 / ppc for i, k in rows_of.items() if k == line and comps[i].area >= 800 and comps[i].peak >= 1.2]
        if line and ls:
            starts.append(min(ls))
    if len(starts) < 3:
        return set()
    begin = float(np.median(starts))
    dark = [c.peak for c in comps.values() if c.area >= 800]
    usual = float(np.median(dark)) if dark else 0.0
    return {i for i in rows_of if comps[i].x1 / ppc < begin - 1.2
            or (comps[i].x1 / ppc < begin - 0.05 and comps[i].peak < PALE * usual)}


def propose(page: str, force: bool, auto_crossed: bool = False) -> list[str]:
    """Writes the alignment of the page; returns what deserves a look ("L7: ...").
    ``auto_crossed``: a row that looks crossed out (``crossed_out``) is left out without being told
    (the window: a user has no hints file; the author's pages were told by hand)."""
    out_f = places.current().harvest / f"{page}.txt"
    if out_f.exists() and not force:
        raise SystemExit(f"{out_f} exists: it is the truth now (use --force to throw it away)")
    tpage = next((p for p in load_manifest(ROOT / "template" / "manifest.txt") if p.id == page), None)
    if tpage is None:
        raise SystemExit(f"{page}: not a page of template/manifest.txt")
    prep = prepare(page)
    hints, hint_junk = read_hints(page)
    rows_of = merged_rows(prep, hints)
    lines_found = sorted(set(rows_of.values()))
    rows = list(tpage.rows[1:])  # (row 0 is the page code)
    hint_junk = set(hint_junk) | left_of_the_rows(prep.comps, rows_of, prep.ppc)
    text = [f"# {page}: proposed by tools.template_math from the manifest; then checked by eye and corrected by hand.",
            "# L0 is the page code."]
    junk: list[int] = []
    notes: list[str] = []
    k = 0
    for line in lines_found:
        ids = sorted(i for i, k in rows_of.items() if k == line)
        if line == 0 and 0 not in hints:
            continue
        hint = hints.get(line)
        if hint == "~":
            junk += ids
            text.append(f"# L{line}: crossed out")
            continue
        if hint is not None and hint.isdigit():
            k = int(hint) - 1
        if k >= len(rows):
            notes.append(f"L{line}: no row of the manifest left for it ({len(ids)} blobs)")
            continue
        if auto_crossed and hint is None and rows[k].table is None \
                and crossed_out([Blob(prep, i) for i in ids if i not in hint_junk and prep.comps[i].area >= SPECK], len(rows[k].cells)):
            junk += ids
            text.append(f"# L{line}: crossed out (found by the program)")
            notes.append(f"L{line}: looks crossed out (one stroke through the whole row): it was left out")
            continue
        row, k = rows[k], k + 1
        junk += [i for i in ids if i in hint_junk]
        blobs = [Blob(prep, i) for i in ids if i not in hint_junk]
        specks = [b for b in blobs if b.area < SPECK]
        blobs = [b for b in blobs if b.area >= SPECK]
        junk += [b.id for b in specks]
        vc = float(prep.lines[line] - prep.v0)
        cells = row.cells
        stands = [vc] * len(cells)  # the line every item stands on
        if row.table is not None:  # a table: its rules are no writing, its cells are the items
            read = table_items(prep, blobs, len(row.table), len(row.table[0]))
            if read is None:
                notes.append(f"L{line}: {len(blobs)} blobs for the {len(cells)} cells of the table")
                continue
            items, rules, bases = read
            junk += rules
            stands = [bases[j // len(row.table[0])] for j in range(len(cells))]
        else:
            cut = split_items(blobs, len(cells))
            if cut is None:
                notes.append(f"L{line}: {len(blobs)} blobs for {len(cells)} items")
                continue
            items, clear = cut
            if clear < 1.6:
                notes.append(f"L{line}: the items are not clearly apart (ratio {clear:.1f}): check where the row was cut")
        parts = []
        for cell, bl, vc in zip(cells, items, stands):
            math = cell.kind == "math"
            clean, syms = item_syms(cell.src, math)
            cost = match_item(clean, syms, bl) if any(sy.structured for sy in syms) else assign_item(syms, bl, vc)
            if cost is None:
                notes.append(f"L{line}: {cell.src}: {len(bl)} blobs ({' '.join(str(b.id) for b in bl)}) for {len(syms)} symbols - NOT ASSIGNED")
                for s in syms:
                    s.blobs = []
            elif cost > 0.01:
                # ... and WHY, in words, behind a bar (the window shows that part: ``making.in_words``)
                times: dict[str, int] = {}
                for d in (d for sy in syms for d in sy.doubt):
                    times[d] = times.get(d, 0) + 1
                why = [d + ("" if k == 1 else " - twice" if k == 2 else f" - {k} times") for d, k in times.items()]
                said ="; ".join(why[:4]) + (f"; and {len(why) - 4} more of the kind" if len(why) > 4 else "") \
                    or f"{len(bl)} pieces of ink for {len(syms)} symbols: something stands a little off"
                if len(cells) > 1 and len(syms) > 1:
                    said = f"in «{cell.src}»: {said}"
                notes.append(f"L{line}: {cell.src}: ? cost {cost:.1f} ({len(bl)} blobs for {len(syms)} symbols) | {said}")
            parts.append(annotate(clean, syms, math))
        text.append(f"L{line}: " + "   ".join(parts))
    if k < len(rows):
        notes.append(f"{len(rows) - k} row(s) of the manifest were not found on the page")
    if junk:
        text.append("J: " + " ".join(str(i) for i in sorted(junk)))
    out_f.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print(f"{page}: {len(lines_found)} rows on the page, {len(rows)} in the manifest -> {out_f}; "
          f"{len(notes)} thing(s) to look at")
    for n in notes:
        print("   " + n)
    return notes


def sheet(page: str, per: int = 6, scale: float = 0.62, only: list[int] | None = None) -> None:
    """All rows of the page as they are aligned, a few rows per image: every blob in the colour of
    its symbol with ``symbol number`` beside it (number = the blob, as it stands in the file);
    red ``?`` = a blob no symbol has, grey = junk, black = a blob two symbols share."""
    from PIL import ImageDraw

    from handwriter.harvest import load_alignment
    from tools.harvest_cli import PALETTE, font
    prep = prepare(page)
    al = load_alignment(places.current().harvest / f"{page}.txt")
    for e in al.errors:
        print("ERROR " + e)
    owner: dict[int, list[tuple[int, str]]] = {}
    for line in al.lines:
        for k, lf in enumerate(line.leaves):
            if lf.letters:
                for j, (ch, comps) in enumerate(lf.letters):
                    for c in comps or []:
                        owner.setdefault(c, []).append((k * 7 + j, ch))
            else:
                name = lf.text if lf.label == "word" else lf.label
                name += {"sup": "^", "sub": "_"}.get(lf.role, "")
                for c in lf.comps or []:
                    owner.setdefault(c, []).append((k, name))
    d = places.current().work / page
    d.mkdir(parents=True, exist_ok=True)
    ppc = prep.ppc
    rows_of = merged_rows(prep, read_hints(page)[0])
    # a blob is shown with the row whose line uses it (the page may have been divided through a
    # tall row: the denominators of a row of fractions counted to the row below)
    for line in al.lines:
        for lf in line.leaves:
            for c in (lf.comps or []) + [c for _, cs in lf.letters for c in (cs or [])]:
                if c in rows_of:
                    rows_of[c] = line.line
    lines = sorted(set(rows_of.values()))
    if only:
        lines = [k for k in lines if k in only]
    else:
        for old in d.glob("rows_*.png"):
            old.unlink()
    f = font(13)
    tiles = []
    for line in lines:
        cs = [c for c in prep.comps.values() if rows_of[c.id] == line]
        vc = (prep.lines[line] - prep.v0) * ppc
        real = [c for c in cs if c.id not in al.junk] or cs
        y0 = int(max(0, min(vc - 1.5 * ppc, min(c.y0 for c in real) - 0.3 * ppc)))
        y1 = int(min(prep.amount.shape[0], max(vc + 1.5 * ppc, max(c.y1 for c in real) + 0.4 * ppc)))
        cs = [c for c in cs if c.id not in al.junk or c.x1 > min(r.x0 for r in real) - 0.5 * ppc]
        x0 = int(max(0, min(c.x0 for c in real) - 0.4 * ppc))
        x1 = int(min(prep.amount.shape[1], max(c.x1 for c in cs) + 0.9 * ppc))
        lab = prep.labels[y0:y1, x0:x1]
        a = np.clip(prep.amount[y0:y1, x0:x1] / 1.1, 0, 1)[..., None]
        col = np.zeros(lab.shape + (3,), np.float32)
        for c in cs:
            own = owner.get(c.id)
            colour = (150, 150, 150) if c.id in al.junk else (230, 0, 0) if not own else (0, 0, 0) if len(own) > 1 \
                else PALETTE[own[0][0] % len(PALETTE)]
            col[lab == c.id] = colour
        im = Image.fromarray((255 * (1 - a) + col * a).astype(np.uint8))
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        dr.text((3, 2), f"L{line}", fill=(0, 0, 0), font=font(16))
        used: list[tuple[float, float]] = []
        for c in sorted(cs, key=lambda c: c.x0):
            own = owner.get(c.id)
            text = (f"junk {c.id}" if c.id in al.junk else f"? {c.id}" if not own else "|".join(n for _, n in own) + f" {c.id}")
            colour = (120, 120, 120) if c.id in al.junk else (230, 0, 0) if not own else (0, 0, 0) if len(own) > 1 \
                else PALETTE[own[0][0] % len(PALETTE)]
            x = (c.x0 - x0) * scale
            y = (c.y0 - y0) * scale - 15
            if y < 20 or (c.cy - y0) * scale > 0.62 * im.height:
                y = (c.y1 - y0) * scale + 2
            while any(abs(x - ux) < 46 and abs(y - uy) < 13 for ux, uy in used):
                y += 13 if y > im.height / 2 else -13
            used.append((x, y))
            dr.text((x, y), text, fill=colour, font=f)
        tiles.append(im)
    for n in range(0, len(tiles), per):
        ims = tiles[n:n + per]
        out = Image.new("RGB", (max(i.width for i in ims), sum(i.height + 4 for i in ims)), "white")
        y = 0
        for i in ims:
            out.paste(i, (0, y))
            y += i.height + 4
        g = d / (f"rows_{n // per + 1}.png" if not only else "rows_L" + "_".join(str(k) for k in lines[n:n + per]) + ".png")
        out.save(g)
        print(f"{g.relative_to(ROOT)} {out.size}  (L{lines[n]}..L{lines[min(n + per, len(lines)) - 1]})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    scale, only = 0.62, None
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    if "--rows" in args:
        i = args.index("--rows")
        only = [int(t) for t in args[i + 1].split(",")]
        del args[i:i + 2]
    if len(args) < 2 or args[0] not in ("propose", "sheet"):
        raise SystemExit(__doc__)
    for page in args[1:]:
        if args[0] == "propose":
            propose(page, force)
        else:
            sheet(page, scale=scale, only=only)


if __name__ == "__main__":
    main()
