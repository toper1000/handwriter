"""Page composition: turn the blocks of a document into lines of ink placed on a page.

The conventions are the writer's, measured on the sample pages:

* baselines sit on printed lines, normally every second one; a line moves further down only
  when its own height or the depth of the line above requires it;
* a line starts at the left boundary of the writing area (with a little wander) and is broken
  when it reaches the right boundary: prose between words, formulas after ``=``, ``+`` or ``-``,
  and the sign is written again at the start of the next line;
* continuation lines of a formula are indented.

Everything here works in pixels of the page raster (``PPC`` per cell); a placed line records
where its origin (left end of the baseline) lies in page cells.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import glyphops as ops
from .document import Document, Formula, Graph, Heading, NewPage, Paragraph, Skip, Space, Table
from .graph import graph_box
from .ink import PPC
from .inline import MathSeg, TextSeg, UnderlineSeg
from .layout import (Atom, Box, C, Hand, MissingGlyph, assemble, atoms_width, bar_glyph, cls_of, glyph_box,
                     row_atoms, shrink_box)
from .symbols import TEXT_INPUT

_WORD = re.compile(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*")


@dataclass
class PlacedLine:
    box: Box
    u: float  # page position of the box origin: left end of the baseline (cells)
    v: float
    slope: float = 0.0  # dv/du of the baseline
    kind: str = "text"
    src_line: int = 0


@dataclass
class PageLayout:
    lines: list[PlacedLine] = field(default_factory=list)
    reserved: list[tuple[float, float]] = field(default_factory=list)  # v ranges kept empty for drawings


@dataclass
class Area:
    """Where writing may go on one page (cells)."""

    left: float
    right: float
    first_base: int
    last_base: int
    start_base: int
    hard_right: float | None = None  # the paper edge / fold: ink must never pass it


BIN = 0.25  # cells: resolution of the ink outline used to decide how close two lines may come
DASH_OVER = 0.5  # cells: how far past the end of a line a dash may hang rather than begin the next line
DIGIT_DEEP = 0.3  # cells: a tail of the line above that reaches further than this into a digit moves the line down
BESIDE = 0.3  # cells: how far the top of a letter may reach into the foot of a block above it (``stands_beside``)
UNDER = 0.4  # cells of paper between the line above and the top of a system that rises more than two cells over its own line


def outline(box: Box) -> dict[str, dict[int, float]]:
    """Top and bottom of the ink of a box per column bin, in cells relative to the box origin
    (y grows downwards): for all ink ("top", "bot") and for ink of tall structures only
    ("htop", "hbot"), the tops of its digits ("dtop"), and for the rows of a system or of a
    table ("btop", "bbot")."""
    out: dict[str, dict[int, float]] = {"top": {}, "bot": {}, "htop": {}, "hbot": {}, "dtop": {}, "btop": {}, "bbot": {}}

    def put(b: int, t: float, bt: float, hard: bool, block: bool) -> None:
        out["top"][b] = min(out["top"].get(b, 1e9), t)
        out["bot"][b] = max(out["bot"].get(b, -1e9), bt)
        if hard:
            out["htop"][b] = min(out["htop"].get(b, 1e9), t)
            out["hbot"][b] = max(out["hbot"].get(b, -1e9), bt)
        if block:
            out["btop"][b] = min(out["btop"].get(b, 1e9), t)
            out["bbot"][b] = max(out["bbot"].get(b, -1e9), bt)

    for k in box.inks:
        g = k.g
        # (a stretched glyph - a tall bracket, a brace, a long bar - takes the room it is drawn with,
        # not the room of the glyph it was made from: a line once ran into the foot of a brace)
        sx, sy = float(k.sx), float(k.sy)
        asc, desc, width = g.asc * sy, g.desc * sy, g.w * sx
        # ink far from its line's baseline is part of a structure (a second row, a limit), not a
        # descender or an ascender: other lines keep clear of it
        far = (k.y + desc) > 1.9 * C or (k.y - asc) < -2.3 * C  # (cursive descenders reach 1.5)
        if far and not k.hard and not k.soft:
            k.hard = True
        if (asc + desc) > 1.6 * PPC or width > 1.6 * PPC:
            # large glyphs (words, bars, tall brackets): use their real outline, column by column
            a = g.a
            cols = np.where((a > 0.3).any(0))[0]
            if len(cols):
                step = max(1, int(BIN * PPC / 2 / max(sx, 1.0)))
                for c0 in range(int(cols.min()), int(cols.max()) + 1, step):
                    col = np.where((a[:, c0: c0 + step] > 0.3).any(1))[0]
                    if len(col):
                        b0 = int(np.floor((k.x + (c0 - g.ox) * sx) / C / BIN))
                        b1 = int(np.floor((k.x + (c0 + step - 1 - g.ox) * sx) / C / BIN))
                        for b in range(b0, b1 + 1):
                            put(b, (k.y + (col.min() - g.oy) * sy) / C, (k.y + (col.max() - g.oy) * sy) / C, k.hard, k.block)
                continue
        for b in range(int(np.floor(k.x / C / BIN)), int(np.floor((k.x + width) / C / BIN)) + 1):
            put(b, (k.y - asc) / C, (k.y + desc) / C, k.hard, k.block)
            if g.label.isdigit():
                out["dtop"][b] = min(out["dtop"].get(b, 1e9), (k.y - asc) / C)
    return out


def lines_clash(prev: dict, new: dict, shift: int, step: float, d_off: float = 0.0, slope: float = 0.0,
                pslope: float = 0.0, strict: bool = False) -> bool:
    """Would a line written ``step`` cells below the previous one run into it?

    ``d_off`` is the difference of the two lines' offsets from their printed lines, ``slope`` and
    ``pslope`` their tilts: the test uses where the ink will really be.  Letters are allowed to
    interleave (a descender dips between the letters below); tall structures are not: a
    numerator, a limit or a tall bracket keeps clear of everything."""
    body = 0
    for b, t in new["top"].items():
        pb = prev["bot"].get(b + shift)
        if pb is None:
            continue
        s = step + d_off + (slope * b - pslope * (b + shift)) * BIN  # vertical distance of the two baselines here
        ht = new["htop"].get(b)
        hb = prev["hbot"].get(b + shift)
        if ht is not None and hb is not None and s + ht < hb + 0.22:
            return True
        if ht is not None:
            # ... and of a tall structure that hangs down right BESIDE it: the numerator of the
            # answer «2/3.» stood at the elbow of the denominator «P(A)» of the line above and
            # the two read as one expression
            near = [v for v in (prev["hbot"].get(b + shift - 1), prev["hbot"].get(b + shift + 1)) if v is not None]
            if near and s + ht < max(near) + 0.1:
                return True
        if ht is not None and s + ht < pb + 0.2:
            return True
        if hb is not None and s + t < hb + 0.2:
            return True
        if strict and pb > 0.45 and s + t < pb - 0.3:
            # (a tail that reaches a third of a cell into the formula; one that only touches the
            # tops of its digits is how he writes, and moving the formula down a row for it left
            # an empty row under «... з трьох:»)
            # A FORMULA under a line of writing: the loop of a «у» or «д» above must not hang into
            # its digits and signs.  Among letters two lines interleave and both stay readable;
            # a tail through a digit makes another digit of it («720» read «820», a «7» read «y»).
            return True
        dt = new.get("dtop", {}).get(b)
        if dt is not None and pb > 0.45 and s + dt < pb - DIGIT_DEEP:
            # ... and a DIGIT anywhere - also in a line of a paragraph: a tail that TOUCHES a
            # digit or a sign there is how he writes and is left (user), but one that goes a
            # third of a cell into a digit makes another number of it («= 6! = 720» under the
            # «у» of «тому»: the loop sat on the 7 and it read «920»; found by tools.tail_audit
            # on the pages of 2026-12-01).  The line goes a row further down.
            return True
        if s + t < min(pb, 0.25) - 0.12:  # reaching up into the bodies of the letters above
            body += 1
    return body >= 3


def stands_beside(prev: dict, new: dict, step: float, d_off: float = 0.0) -> bool:
    """Would a line written ``step`` cells below the previous one stand BESIDE a block of that
    line - the rows of a system, of a table - or rise beside that line with a block of its own?

    ``lines_clash`` looks column by column: letters of two lines may interleave, and a formula
    may reach up beside the end of a short line.  The rows of a system or of a table are one
    thing, though, and nothing is written next to them: a short line whose columns happened to
    be free - a heading in the middle of the page - stood beside the last rows of a system
    («№5» next to the brace of F(x)).  A line under a block begins under it; a block under a
    line begins under the line itself and its tall ink, whatever its columns.

    How much paper lies between the two is left to ``lines_clash``: here the top of a tall
    letter may reach ``BESIDE`` into the foot of the block (the ends of a table's rules, the
    foot of a brace) - asking for clear paper under the lowest point of a block in every column
    cost a whole row under every table.

    A system rises over its own line by half its height: its first row is a line of writing
    under the line above and keeps ``UNDER`` of paper under that line's baseline (the column
    test asks for a fifth of a cell under the ink above, as for a numerator - «№3» sat on the
    first row of the system of its problem).  A table hangs from its first row, which stands
    two rows under the line above like any line: nothing more is asked of it."""
    s = step + d_off
    if prev["bbot"] and s + min(new["top"].values(), default=0.0) < max(prev["bbot"].values()) - BESIDE:
        return True
    if new["btop"]:
        high = min(new["btop"].values())
        floor = max(max(prev["hbot"].values(), default=0.0), 0.0)
        if s + high < floor + (UNDER if high < -2.0 else 0.0):
            return True
    return False


class Composer:
    def __init__(self, hand: Hand, rng: np.random.Generator):
        self.hand = hand
        self.rng = rng
        self.st = hand.st
        lines = self.st.get("lines", [])
        robust = lambda a: 1.4826 * float(np.median(np.abs(a - np.median(a))))
        # How far a line of writing sits from its printed line (measured at its middle).  Running
        # text keeps closer to the line than formulas do (median +0.04 cell, scatter 0.04, against
        # +0.07 and 0.08), and one line says nothing about the next: on the writer's pages the
        # offsets of neighbouring lines are uncorrelated (-0.03 on the template pages, +0.08 on the
        # homework pages), so every line gets its own draw and no drift is carried down the page.
        def habit(sel: list[float], lo: float, hi: float) -> tuple[float, float]:
            a = np.array(sel if len(sel) >= 12 else [l["off"] for l in lines] or [0.05])
            return float(np.median(a)), float(np.clip(robust(a), lo, hi))
        self.off_prose = habit([l["off"] for l in lines if l.get("prose")], 0.025, 0.06)
        self.off_other = habit([l["off"] for l in lines if not l.get("prose")], 0.03, 0.09)
        # Tilt of a line against its printed line (only measurable on long lines).  A page has a
        # small tilt of its own (median over its lines) and every line deviates from that.  On the
        # writer's pages the page tilt is 0.000-0.001 where he wrote at a desk and up to 0.006 on
        # older homework pages; the lines of a page scatter by about 0.003 around it.  The renderer
        # stays near the careful end: a line that sinks 0.1 cell over the page is already visible
        # against the printed line, and where the paper curls it shows twice.
        by_page: dict[str, list[float]] = {}
        for l in lines:
            if l["u1"] - l["u0"] >= 12:
                by_page.setdefault(l.get("page", ""), []).append(l["slope"])
        resid = np.array([s - float(np.median(v)) for v in by_page.values() if len(v) >= 5 for s in v])
        # A measured tilt is a fit through five or six words that each sit 0.04 cell off their
        # line: that alone scatters it by about 0.0027 (0.04 / sqrt(n L^2 / 12), L = 22 cells).
        # Measured 0.0041 on the template pages, so the lines themselves tilt by about 0.003 -
        # which is also what the letters' feet show on the real page W1 (tools.line_audit: rows
        # drift by 0.055 cell over 20 cells).  The words' own scatter is drawn separately.
        measured = robust(resid) if len(resid) >= 8 else 0.004
        self.slope_sd = float(np.clip(np.sqrt(max(measured ** 2 - 0.0027 ** 2, 0.0)), 0.0012, 0.003))
        # the tilt of the page as a whole: on the template pages the rows of a page tilt by less
        # than 0.001 on average (line_audit: -0.006 .. +0.020 cell over 20 cells)
        self.slope_mean = float(np.clip(self.rng.normal(0.0, 0.0006), -0.001, 0.001))
        self.problems: list[str] = []
        self.squeezed = 0  # lines whose end was tightened to fit the page width
        self._start = 0.0
        self.slips = None  # slips of the pen (``slips.Slips``) if they were asked for; None: none, nothing of it runs

    # ---- atoms for text ------------------------------------------------------------------
    def _text_atoms(self, text: str, atoms: list[Atom], spaced: bool) -> bool:
        """Append atoms for a run of plain text. ``spaced``: whitespace precedes the run.
        Returns whether the run ends with whitespace."""
        hand = self.hand
        i = 0
        while i < len(text):
            ch = text[i]
            if ch.isspace():
                spaced = True
                i += 1
                continue
            m = _WORD.match(text, i)
            if m:
                word = m.group(0)
                if word.isascii():  # a Latin word or letter inside the text: written in the print-like math hand
                    from .layout import fn_box
                    box = fn_box(hand, word, 0) if len(word) > 1 else glyph_box(hand.pick(word, 0), word)
                    hand.report["assembled"].pop(f"function name {word}", None)
                else:
                    box = hand.prose.word(word, hand) if hand.prose is not None else None
                if box is None:
                    hand.note("missing", "word " + word)
                    raise MissingGlyph("word:" + word)
                first = last = ("word", "word")
                i = m.end()
            else:
                label = TEXT_INPUT.get(ch, ch)
                if label in ("lparen", "rparen"):
                    # (a bracket in running text is the bracket he draws there, not any of his formula brackets)
                    box = hand.text_bracket(label, atoms[-1].box if atoms and not spaced else None)
                elif label.isdigit():
                    box = glyph_box(hand.text_digit(label), label)
                elif ch == "," and 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
                    # «0,5» typed without a space is one number: its comma stands as close as in a formula
                    box = glyph_box(hand.pick(label, 0), label, "dec")
                else:
                    box = glyph_box(hand.pick(label, 0), label)
                first = last = box.first
                i += 1
            at = Atom(box, first=first, last=last)
            self._join(atoms, at, spaced)
            spaced = False
        return spaced

    def _join(self, atoms: list[Atom], at: Atom, spaced: bool) -> None:
        """Set the gap in front of ``at`` and mark the break opportunity before it."""
        hand = self.hand
        if atoms:
            prev = atoms[-1]
            if spaced:
                a = prev.last if prev.last[1] in ("word", "punct", "close", "dig") else ("word", "word")
                b = at.first if at.first[1] in ("word", "open", "dig") else ("x", "let")
                if prev.last[1] == "punct":
                    # after a comma or a colon the writer leaves little room, and how little
                    # depends on what follows: use the measured gap for this very pair
                    at.gap = float(np.clip(hand.gap(prev.last, at.first, 0), -0.1 * C, 1.2 * C))
                    if prev.last[0] in ("comma", "semicolon"):
                        # ... but a comma between two things is followed by room - a third of a cell at
                        # least (he leaves half a cell before a letter, a cell before a word).  With
                        # the little that follows a comma INSIDE a formula, a list of decimal numbers
                        # ran together: «q1=0,1,q2=0,15,q3=0,2».
                        at.gap = max(at.gap, 0.38 * C)
                else:
                    # (``space``: his own habit, or the usual room where a library holds none -
                    # it used to be the lower limit here for every space of such a library)
                    g = hand.space(a if a[1] != "dig" else ("word", "word"), b if b[1] != "dig" else ("word", "word"))
                    at.gap = float(np.clip(g, 0.45 * C, 1.5 * C))  # between words: about a cell
                # "Word spacing": every typed space as wide as the render was asked for (as it is: nothing happens)
                at.gap = hand.wide(at.gap)
                if prev.brk is None and at.first[0] != "dash":
                    # (no line begins with a dash: there is no break in front of one - it stays
                    # at the end of its line or goes over together with the word before it,
                    # see ``break_lines``)
                    prev.brk = "space"
            else:
                at.gap = hand.gap(prev.last, at.first, 0)
                if at.first[0] == "rparen":
                    # he tucks a closing bracket under whatever stands before it (-0.16 ... -0.35 cell
                    # between the bounding boxes in his text): as near as the ink allows, which the
                    # ink profiles see to when the line is put together
                    at.gap = min(at.gap, -0.2 * C)
                elif "hyphen" in (prev.last[0], at.first[0]):
                    # typed without spaces («i-м», «2-го»): the hyphen sits close on both sides
                    at.gap = min(at.gap, 0.08 * C)
                elif prev.last[0] == "raquo" and at.first[0] in ("period", "colon"):
                    # a dot tucked under the strokes of a closing quotation mark makes an exclamation
                    # mark of them («6 очок"!»): it stands clear of them
                    at.gap = max(at.gap, 0.04 * C)
                elif at.first[1] == "punct" and prev.box is not None and prev.box.tall:
                    # A full stop or a comma after a fraction stands on the line - beside the upper
                    # part of the denominator.  Set as close as after a letter it reads as a mark
                    # that belongs to the denominator (the answer «2/3.» ended in «3'»): it stands
                    # clear of the whole fraction.
                    at.gap = max(at.gap, 0.32 * C)
        atoms.append(at)

    def text_atoms(self, segs: list) -> list[Atom]:
        """Atoms of a line of a paragraph or heading.  In running text (three words or more) the
        symbols of its small formulas are taken from those that stand on the line."""
        words = sum(1 for seg in segs if isinstance(seg, TextSeg)
                    for m in _WORD.finditer(seg.text) if not m.group(0).isascii())
        self.hand.on_line = words >= 3
        try:
            return self.inline_atoms(segs)
        finally:
            self.hand.on_line = False

    _underlines = 0  # running number of underlined stretches

    def inline_atoms(self, segs: list, atoms: list[Atom] | None = None, spaced: bool = False) -> list[Atom]:
        """Atoms of a line of text with formulas."""
        hand = self.hand
        atoms = [] if atoms is None else atoms
        for seg in segs:
            if isinstance(seg, TextSeg):
                spaced = self._text_atoms(seg.text, atoms, spaced)
            elif isinstance(seg, MathSeg):
                sub = row_atoms(hand, seg.tree.items, 0, flatten=True, mark_breaks=True)
                if hand.on_line and atoms_width(sub) <= 8.0 * C:
                    # a small formula inside running text stays in one piece: a writer moves «0 ≤ y ≤ 1»
                    # to the next line as a whole and does not break it after the first sign
                    for at in sub:
                        at.brk = None
                for j, at in enumerate(sub):
                    if j == 0:
                        self._join(atoms, at, spaced)
                    else:
                        atoms.append(at)
                spaced = False
            elif isinstance(seg, UnderlineSeg):
                # What is underlined stays breakable: the pieces carry the mark, and the stroke is
                # drawn under each written line of them when the line is put together
                # (``layout.assemble``).  (As one unbreakable piece, an answer longer than a line -
                # «Відповідь: а) …; б) …; в) …; г) …; д) …» - ran over the edge of the page.)
                inner = self.inline_atoms(seg.body, [], False)
                if not inner:
                    continue
                self._underlines += 1
                for j, at in enumerate(inner):
                    at.under = self._underlines
                    if j == 0:
                        self._join(atoms, at, spaced)
                    else:
                        atoms.append(at)
                spaced = False
        return atoms

    # ---- breaking ------------------------------------------------------------------------
    def break_lines(self, atoms: list[Atom], avail_first: float, avail_next: float,
                    squeeze: bool = True) -> list[list[Atom]]:
        """Greedy filling: break at the last opportunity that still fits; repeat the operator.

        ``squeeze``: the end of a formula that is a little too long is tightened or written smaller
        rather than carried over.  Running text is not squeezed: the next word simply starts a new line."""
        hand = self.hand
        lines: list[list[Atom]] = []
        cur: list[Atom] = []
        avail = avail_first
        i = 0
        while i < len(atoms):
            cur.append(atoms[i])
            i += 1
            if atoms_width(cur) <= avail or len(cur) == 1:
                continue
            if cur[-1].first[0] == "dash" and cur[-1].last[0] == "dash" and len(cur) >= 2:
                # A dash that does not fit any more.  It never begins the next line: if a little
                # room is left it is squeezed in after the last word - nearer to it, and up to
                # half a cell past where lines end, as a writer does at the edge; if not, the
                # break falls in front of that word and the two go over together.
                dash = cur[-1]
                room = avail - atoms_width(cur[:-1])  # what is left after the last word
                tight = 0.15 * C
                if tight + dash.w - room <= DASH_OVER * C:
                    dash.gap = float(np.clip(room - dash.w, tight, max(dash.gap, tight)))
                    continue
            # a little too long for the line: the writer squeezes the end in rather than
            # starting a new line for two or three symbols
            rest = atoms[i:]
            widths = sum(a.w for a in cur + rest)
            gaps = sum(a.gap for a in (cur + rest)[1:])
            if not squeeze:
                gaps = 0.0  # (switches both ways of squeezing off)
            if widths + gaps <= avail * 1.10 and gaps > 0 and (avail - widths) / gaps < 0.5:
                # the gaps alone cannot take it: tighten them and write the line a little smaller
                line_atoms = cur + rest
                for a in line_atoms[1:]:
                    a.gap *= 0.6
                s_fit = avail / (widths + 0.6 * gaps)
                if s_fit >= 0.9:
                    line_atoms[0].shrink = min(1.0, s_fit)
                    cur.extend(rest)
                    i = len(atoms)
                    self.squeezed += 1
                    continue
                for a in line_atoms[1:]:
                    a.gap /= 0.6
            if widths + gaps <= avail * 1.09 and gaps > 0:
                f = (avail - widths) / gaps
                if f >= 0.5:
                    start = max(1, len(cur) - 1 - int(0.6 * len(cur)))  # tighten the later part of the line more
                    tail = (cur + rest)[start:]
                    tail_gaps = sum(a.gap for a in tail)
                    need = (widths + gaps) - avail
                    k = max(0.35, 1.0 - need / max(tail_gaps, 1e-6))
                    for a in tail:
                        a.gap *= k
                    cur.extend(rest)
                    i = len(atoms)
                    self.squeezed += 1
                    continue
            # too long: find the last break opportunity strictly inside the line
            k = next((j for j in range(len(cur) - 2, -1, -1) if cur[j].brk), None)
            if k is None:
                # nothing to break at: maybe the next opportunity is close; otherwise overflow
                if cur[-1].brk or i >= len(atoms):
                    continue
                continue
            head, tail = cur[: k + 1], cur[k + 1:]
            lines.append(head)
            cur = []
            if head[-1].brk == "op":
                label = head[-1].last[0]
                g = hand.pick(label, 0)
                rep = Atom(glyph_box(g, label), first=(label, "un"), last=(label, "un"), rep=True)
                cur.append(rep)
                if tail:
                    tail[0].gap = hand.gap((label, cls_of(label)), tail[0].first, 0)
            cur.extend(tail)
            avail = avail_next
        if cur:
            lines.append(cur)
        return lines

    # ---- placing -------------------------------------------------------------------------
    def _next_offset(self, prose: bool) -> float:
        mean, sd = self.off_prose if prose else self.off_other
        return mean + float(np.clip(self.rng.normal(0.0, sd), -2.0 * sd, 2.0 * sd))

    def _next_start(self) -> float:
        self._start = 0.5 * self._start + float(self.rng.normal(0, 0.14))
        return float(np.clip(self._start, -0.35, 0.45))

    def compose(self, doc: Document, areas: list[Area]) -> tuple[list[PageLayout], list[str]]:
        """Lay the document out over the given pages. Returns the pages and what did not fit."""
        hand = self.hand
        pages = [PageLayout()]
        page_i = 0
        area = areas[0]
        base = area.start_base  # printed line of the next baseline
        prev_desc = 0.0  # depth of the previous line below its baseline (cells)
        prev_out: tuple | None = None  # (u of origin, ink outline, offset, tilt) of the line above
        fresh = True
        overflow: list[str] = []

        def new_page() -> bool:
            nonlocal page_i, area, base, prev_desc, fresh, prev_out
            if page_i + 1 >= len(areas):
                return False
            page_i += 1
            pages.append(PageLayout())
            area = areas[page_i]
            base = area.start_base
            prev_desc = 0.0
            prev_out = None
            fresh = True
            return True

        def place(box: Box, kind: str, src_line: int, indent: float = 0.0, centre: bool = False,
                  min_step: int = 2, prose: bool = False, rebreak: bool = False) -> bool | None:
            """Put a line on the page.  False: no room left on any page.  ``rebreak``: if the line
            has to begin a new page it is not placed, None is returned and the caller breaks what
            is left for the width of that page."""
            nonlocal base, prev_desc, fresh, prev_out
            asc, desc = box.asc / C, box.desc / C
            width = box.w / C
            if centre:
                u = 0.5 * (area.left + area.right) - width / 2 + float(self.rng.normal(0, 0.5))
                u = max(u, area.left)
            else:
                u = area.left + indent + self._next_start()
            shape = outline(box)
            slope = self.slope_mean + float(np.clip(self.rng.normal(0.0, self.slope_sd), -2.0 * self.slope_sd,
                                                    2.0 * self.slope_sd))
            # how far the writing sits from its printed line is known for the MIDDLE of a line (that
            # is where it was measured); a tilted line starts above that and ends below it
            off = self._next_offset(prose) - slope * width / 2.0
            if fresh:
                line = max(base, area.first_base + max(0, int(np.ceil(asc - 1.7))))
            else:
                # the writer keeps the two-line rhythm and only moves further down when this line
                # would run into the one above
                step = float(min_step)
                tall = bool(shape["htop"])
                if prev_out is not None:
                    pu, pshape, poff, pslope, pline = prev_out
                    shift = int(round((u - pu) / BIN))
                    skipped = base - pline  # empty rows left since the line above
                    # Every line of writing stands on a printed line - also one with fractions:
                    # its words and signs sit on the line, the bar of a fraction lies in the middle
                    # of the row of cells above it (his formula pages F1, F2 in this notebook; the
                    # user, 2026-12-01).  A line that would run into the one above goes a whole
                    # row further down.  (Until then a line with tall content was "fitted in more
                    # freely" in quarter rows and never set back - pitches 2.2, 2.3, 3.2, 3.7 of
                    # his homework pages in another notebook: its words then stood half a cell
                    # above their line and the bar of its fraction ON a printed line.)
                    inc = 1.0
                    # (only a formula on its own line: the second row of an answer is a line of
                    # the same paragraph and keeps its rhythm - moved down a row it left a gap
                    # inside the answer; a tail that touches a sign there is how he writes)
                    strict = kind == "formula"
                    # ... as far down as it takes.  (Five rows were the most a line was ever moved:
                    # enough between lines of writing, not under a table of four rows or between
                    # a brace over seven lines and its neighbours - they were written into each
                    # other.  The tallest thing above and the tallest below say how far to look.)
                    reach = max(pshape["bot"].values(), default=0.0) - min(shape["top"].values(), default=0.0)
                    most = max(min_step + 5, int(np.ceil(reach)) + 3)
                    while step < most and (lines_clash(pshape, shape, shift, step + skipped, off - poff,
                                                       slope, pslope, strict)
                                           or stands_beside(pshape, shape, step + skipped, off - poff)):
                        step += inc
                line = float(np.ceil(base + step - 1e-6))  # (always a printed line)
            # (the tail of a letter may hang under the last line of a page; a structure - the rows
            # of a table, of a system - has to be on the paper with all it has)
            deep = desc if desc > 2.0 and shape["hbot"] else min(desc, 1.0)
            if line + deep > area.last_base + 0.9 and not (fresh and deep > 1.0):
                # A heading is not left alone at the foot of a page: if the line under it has to
                # begin the next page, the heading goes over with it.  (The test made before a
                # heading is placed - room for itself and one line - does not know that line: one
                # with a tail needs a row more, a system many; «№6» stood on the last lines of a
                # page and its problem began overleaf.)  Not if nothing else is on the page.
                above = pages[-1].lines
                n_head = 0
                while kind != "heading" and n_head < len(above) and above[-1 - n_head].kind == "heading":
                    n_head += 1
                lone = above[len(above) - n_head:] if 0 < n_head < len(above) and page_i + 1 < len(areas) else []
                if lone:
                    del above[len(above) - n_head:]
                if not new_page():
                    return False
                for hd in lone:
                    place(hd.box, "heading", hd.src_line, centre=True, prose=True)
                if rebreak:
                    return None
                return place(box, kind, src_line, indent, centre, min_step, prose)
            limit = (area.hard_right if area.hard_right is not None else area.right + 1.0)
            if u + width > limit:
                u = max(area.left - 0.3, limit - width)
                if u + width > limit + 0.05:
                    self.problems.append(f"line {src_line}: a piece {width:.1f} cells wide does not fit the page "
                                         f"width ({limit - area.left:.1f} cells); it runs over the edge")
            v = line + off
            pages[-1].lines.append(PlacedLine(box, u, v, slope, kind, src_line))
            base = line
            prev_desc = desc
            prev_out = (u, shape, off, slope, line)
            fresh = False
            hand.new_line()
            return True

        width_cells = lambda: area.right - area.left

        def flow(atoms: list[Atom], avail, fit, indent, kind: str, src_line: int, squeeze: bool,
                 prose: bool) -> bool:
            """Break the atoms into lines and place them.  ``avail(k)``, ``fit(k)``, ``indent(k)``:
            room for breaking, room for fitting and indent of the k-th line, on the page being
            written.  A paragraph that runs on to the next photo is broken again there for what is
            left of it: two pages are rarely equally wide (lines broken for a page 27 cells wide
            once ran over the edge of the next one, 26 cells wide)."""
            lines = self.break_lines(atoms, avail(0), avail(1), squeeze=squeeze)
            # How near a line keeps to its printed line depends on what stands on THAT line: a line
            # with two or more words is running text (the library sorts the writer's own lines by
            # the same rule), whatever else the paragraph holds.  (A paragraph of words with list
            # markers, digits and marks - «а) кратне 3; б) просте; ...» - counted as a formula
            # because marks outnumbered words, and one of its lines was put 0.18 cell under its
            # printed line: more than any line of running text on his pages.)
            wordy = lambda la: prose or sum(1 for at in la if at.first[1] == "word") >= 2
            j = k = 0
            while j < len(lines):
                res = place(self.fitted(lines[j], fit(k)), kind, src_line, indent=indent(k), prose=wordy(lines[j]),
                            rebreak=True)
                if res is None:
                    left = list(lines[j]) + [at for la in lines[j + 1:] for at in la if not at.rep]
                    for at in left:
                        at.shrink = 1.0
                    lines = self.break_lines(left, avail(k), avail(1), squeeze=squeeze)
                    j = 0
                    res = place(self.fitted(lines[0], fit(k)), kind, src_line, indent=indent(k), prose=wordy(lines[0]))
                if not res:
                    return False
                j += 1
                k += 1
            return True
        for block in doc.blocks:
            try:
                if isinstance(block, NewPage):
                    if not new_page():
                        overflow.append(f"line {block.line}: [newpage] but no further page photo was given")
                        break
                    continue
                if isinstance(block, Skip):
                    base += 2 * block.rows
                    prev_out = None if block.rows >= 2 else prev_out
                    continue
                if isinstance(block, Space):
                    top = base + prev_desc + 0.3
                    need = int(np.ceil(block.cells))
                    if base + need > area.last_base and not fresh:
                        if not new_page():
                            overflow.append(f"line {block.line}: no room for the reserved space")
                            break
                        top = area.start_base - 1.0
                    pages[-1].reserved.append((top, top + block.cells))
                    base = int(np.ceil(top + block.cells - 1.0))
                    prev_desc = 0.0
                    fresh = False
                    continue
                if isinstance(block, Graph):
                    # A drawing stands in room of its own, like a reserved space, and its axes lie
                    # on printed lines: where the axes cross is a corner of a cell.
                    box, cross = graph_box(hand, block.spec, self.rng)
                    asc, desc, width = box.asc / C, box.desc / C, box.w / C
                    top = base + prev_desc + 0.3
                    if top + asc + desc > area.last_base + 0.9 and not fresh:
                        if not new_page():
                            overflow.append(f"line {block.line}: no room for the drawing")
                            break
                        top = area.start_base - 1.4
                    elif fresh:
                        top = area.start_base - 1.4
                    v = float(np.ceil(top + asc - 1e-6))
                    limit = area.hard_right if area.hard_right is not None else area.right + 1.0
                    u = float(np.ceil(area.left + float(self.rng.uniform(0.4, 2.4)) + cross)) - cross
                    while u + width > limit and u - 1.0 >= area.left - 0.3:
                        u -= 1.0
                    if u + width > limit + 0.05 or asc + desc > area.last_base - area.start_base + 2.5:
                        self.problems.append(f"line {block.line}: the drawing is {width:.1f} x {asc + desc:.1f} cells "
                                             f"and does not fit the page; give it a smaller «unit:»")
                    pages[-1].lines.append(PlacedLine(box, u, v, 0.0, "graph", block.line))
                    base = int(np.ceil(v + desc - 0.5))
                    prev_desc = 0.0
                    prev_out = None
                    fresh = False
                    continue
                if isinstance(block, Heading):
                    atoms = self.text_atoms(block.content.segs)
                    # A heading is not left alone at the foot of a page («№5» on the last line and
                    # its problem overleaf): if only it would fit, it begins the next page.
                    if not fresh and base + 4 > area.last_base + 0.9 and page_i + 1 < len(areas):
                        new_page()
                    for k, la in enumerate(self.break_lines(atoms, width_cells() * C, width_cells() * C)):
                        if not place(assemble(hand, la), "heading", block.line, centre=True, prose=True):
                            overflow.append(f"line {block.line}: heading does not fit")
                    continue
                if isinstance(block, Paragraph):
                    done = True
                    for r, inl in enumerate(block.lines):
                        atoms = self.text_atoms(inl.segs)
                        if self.slips is not None:
                            atoms = self.slips.apply(atoms, block.line)
                        formula = self._is_formula(inl.segs)
                        # the first line starts at the paragraph's indent; a formula keeps it (and
                        # indents what is carried over), running text goes back to the left edge
                        # unless the source says where its further lines start
                        if block.rest_indent is not None:
                            rest = block.rest_indent
                        else:
                            rest = block.indent if formula else 0.0
                        first = block.indent if r == 0 else rest
                        cont = rest + (0.9 if formula else 0.0)
                        words = sum(1 for at in atoms if at.first[1] == "word")
                        prose = words >= 3 and words >= 0.5 * len(atoms)  # running text
                        room = lambda k, first=first, cont=cont: (width_cells() - 0.2 - (first if k == 0 else cont)) * C
                        if not flow(atoms, room, room, lambda k, first=first, cont=cont: first if k == 0 else cont,
                                    "text", block.line, squeeze=not prose, prose=prose):
                            done = False
                            break
                    if not done:
                        overflow.append(f"line {block.line}: paragraph and everything after it did not fit")
                        break
                    continue
                if isinstance(block, Formula):
                    done = True
                    for r, tree in enumerate(block.rows):
                        atoms = row_atoms(hand, tree.items, 0, flatten=True, mark_breaks=True)
                        if self.slips is not None:
                            atoms = self.slips.apply(atoms, block.line)
                        room = lambda k=0: (width_cells() - 0.2 - block.indent) * C
                        if not flow(atoms, lambda k: room() - (0.9 * C if k > 0 else 0.0), room,
                                    lambda k: block.indent + (0.9 if k > 0 else 0.0), "formula", block.line,
                                    squeeze=True, prose=False):
                            done = False
                            break
                    if not done:
                        overflow.append(f"line {block.line}: formula and everything after it did not fit")
                        break
                    continue
                if isinstance(block, Table):
                    box = self.table_box(block)
                    if not place(box, "table", block.line, indent=0.5, min_step=2):
                        overflow.append(f"line {block.line}: table and everything after it did not fit")
                        break
                    continue
            except MissingGlyph as e:
                raise MissingGlyph(e.label, e.level) from None
        return pages, overflow

    def fitted(self, atoms: list[Atom], avail: float) -> Box:
        """The atoms of one line as a box; a line that was squeezed in and still comes out a
        little too long (the ink-clearance step may widen it) is written smaller, down to 86 %."""
        box = shrink_box(assemble(self.hand, atoms), atoms[0].shrink)
        if avail < box.w <= avail / 0.9:
            s = max(avail / box.w, 0.86 / max(atoms[0].shrink, 1e-6))
            box = shrink_box(box, min(1.0, s))
        return box

    @staticmethod
    def _is_formula(segs: list) -> bool:
        """A line that is (almost) only a formula: its continuation lines are indented."""
        text = "".join(s.text for s in segs if isinstance(s, TextSeg))
        return any(isinstance(s, MathSeg) for s in segs) and len(_WORD.findall(text)) <= 1

    # ---- tables --------------------------------------------------------------------------
    def table_box(self, block: Table) -> Box:
        """A freehand table: cells on a row pitch of two printed lines, rules drawn from the
        writer's own long strokes."""
        hand = self.hand
        cells = [[assemble(hand, self.inline_atoms(c.segs)) if c.segs else Box() for c in row] for row in block.rows]
        ncol = len(cells[0])
        pad = 0.38 * C
        colw = [max(r[j].w for r in cells) + 2 * pad for j in range(ncol)]
        pitch = 2.0 * C
        out = Box()
        x0 = 0.0
        xs = [x0]
        for w in colw:
            xs.append(xs[-1] + w)
        total_w = xs[-1]
        nrow = len(cells)
        # Where the rows stand, and the rule between two of them.  Rows of words and numbers: two
        # cells apart, the rule 0.62 cell under the upper one.  A row with a fraction (anything
        # tall) needs more: the rule goes under all the upper row has, the lower row under the
        # rule with all IT has - in whole cells.  (Fractions in rows two cells apart were written
        # through the rules and into each other.)
        high = [max((cb.asc for cb in row), default=0.0) for row in cells]
        low = [max((cb.desc for cb in row), default=0.0) for row in cells]
        tall_row = [any(cb.tall for cb in row) for row in cells]
        ys = [0.0]
        rule_at = [0.0]
        for i in range(1, nrow):
            if tall_row[i - 1] or tall_row[i]:
                air = 0.22 * C  # between the rule and the ink above and below it
                step = max(pitch, float(np.ceil((low[i - 1] + high[i] + 2 * air) / C)) * C)
                rule_at.append(ys[-1] + low[i - 1] + 0.5 * (step - low[i - 1] - high[i]))
            else:
                step = pitch
                rule_at.append(ys[-1] + 0.62 * C)
            ys.append(ys[-1] + step)
        for i, row in enumerate(cells):
            for j, cb in enumerate(row):
                slack = colw[j] - 2 * pad - cb.w
                out.add(cb, xs[j] + pad + slack * float(self.rng.uniform(0.25, 0.6)), ys[i])
        top = -max(1.42 * C, high[0] + 0.2 * C) if tall_row[0] else -1.42 * C
        bottom = ys[-1] + (max(0.55 * C, low[-1] + 0.2 * C) if tall_row[-1] else 0.55 * C)
        # horizontal rules between rows
        for i in range(1, nrow):
            y = rule_at[i] + float(self.rng.normal(0, 0.05)) * C
            bar = bar_glyph(hand, total_w + float(self.rng.uniform(0.1, 0.5)) * C, 0)
            out.add(glyph_box(bar, "tablerule"), -float(self.rng.uniform(0.05, 0.3)) * C, y - (bar.desc - bar.asc) / 2.0)
        # vertical rules between columns: a long stroke turned upright
        for j in range(1, ncol):
            length = (bottom - top) + float(self.rng.uniform(0.0, 0.35)) * C
            bar = bar_glyph(hand, length, 0)
            vert = ops.rotate(bar, 90.0 + float(self.rng.normal(0, 1.5)))
            vert = ops.trim(vert)
            x = xs[j] + float(self.rng.normal(0, 0.06)) * C
            out.add(glyph_box(vert, "tablerule"), x - vert.w / 2.0, bottom + float(self.rng.uniform(0, 0.2)) * C - vert.desc)
        hand.note("synthesized", "table rules (drawn with the writer's fraction-bar strokes)")
        for k in out.inks:
            k.hard = True
            k.block = True  # (nothing is written beside the rows of a table)
        out.w = total_w
        out.asc = max(out.asc, -top)
        out.desc = max(out.desc, bottom)
        out.first = out.last = ("table", "ord")
        return out
