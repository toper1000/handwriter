"""The glyph template: a machine-readable manifest of what is written on every row.

Labels come from position: the manifest says what each row of each template page
contains, in the same notation the renderer accepts as input.  This module parses the
manifest, validates every cell with the real parser, estimates the space a row needs and
counts how often each symbol will be collected.

Manifest syntax (``template/manifest.txt``, UTF-8)::

    # comment
    == A1 | Digits | core          page header: id | title | part (words / core / ext)
    M: 0 ;; 1 ;; 2                 row of formulas (cells separated by ';;', no $ needed)
    T: Дано: ;; Знайти:            row of text cells (a cell may contain $formulas$)
    P: Учора я довго думав ...     a paragraph of running text; the writer breaks the lines
    TABLE: x_i & 1 & 2 \\ p_i & 0{,}1 & 0{,}9      a hand-ruled table (cells are formulas)
    > note shown to the writer under the previous row

Every page automatically starts with a row holding the page id.

Parts are the steps in which the template is written: ``words`` (Ukrainian letters, words and
punctuation; rows on every second grid line, the way prose is written), ``core`` (symbols and
formulas) and ``ext`` (extras).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import mathparse as mp
from .inline import MathSeg, TextSeg, UnderlineSeg, inline_needs, parse_inline, words_of
from .mathparse import Need, ParseError
from .symbols import BY_LABEL

PAGE_LINES = 40  # usable grid lines on an A5 page (42 rows of cells, minus top/bottom slack)
PAGE_WIDTH = 25.0  # usable width in cells
TOP_LINE = 2  # the page-id row sits on the 2nd line from the top
PARTS = ("words", "core", "ext")
PROSE_STEP = 2  # grid lines between rows of the word pages: the normal line spacing of the writer
PROSE_WIDTH = 24.0  # cells of running text the writer gets into one line


@dataclass
class Cell:
    kind: str  # math | text
    src: str
    segs: list  # parsed inline segments (a math cell is a single MathSeg)
    needs: list[Need]
    width: float = 0.0
    asc: float = 1.0
    desc: float = 0.3


@dataclass
class TRow:
    kind: str  # math | text | table | para
    cells: list[Cell]
    line_no: int  # line in the manifest file
    note: str = ""
    table: list[list[Cell]] | None = None
    step: int = 3  # grid lines below the previous row's baseline
    width: float = 0.0
    asc: float = 1.0
    desc: float = 0.3
    index: int = 0  # row number on the page (0 = page id)
    span: int = 1  # written lines the row takes (a paragraph takes several)

    @property
    def natural(self) -> bool:
        """A single cell written as a normal line (not spaced-out items)."""
        return len(self.cells) == 1 and self.table is None

    @property
    def letters(self) -> bool:
        """A row of single letters, each written on its own."""
        return self.kind == "text" and len(self.cells) > 1 and all(len(c.src) == 1 for c in self.cells)


@dataclass
class TPage:
    id: str
    title: str
    part: str
    rows: list[TRow] = field(default_factory=list)
    line_no: int = 0

    @property
    def lines_used(self) -> int:
        extra = sum((r.span - 1) * PROSE_STEP for r in self.rows)
        return TOP_LINE + sum(r.step for r in self.rows[1:]) + extra + math.ceil(self.rows[-1].desc)


class ManifestError(ValueError):
    pass


# --------------------------------------------------------------------------------------
# size estimates (cells) -- only used to keep rows inside the page, not for rendering
# --------------------------------------------------------------------------------------

def _w_label(label: str) -> float:
    s = BY_LABEL.get(label)
    cat = s.cat if s else ""
    if cat in ("digit", "latin_lower"):
        return 0.62
    if cat == "latin_upper" or cat == "greek_upper":
        return 0.9
    if cat == "greek_lower":
        return 0.75
    if cat in ("binop", "rel", "arrow", "set"):
        return 1.15 if s.cls in ("bin", "rel") else 0.8
    if cat == "punct":
        return 0.4
    if cat == "delim":
        return 0.45
    if cat == "misc":
        return 0.3 if label == "prime" else 0.9
    return 0.8


def _dims(n: mp.Node) -> tuple[float, float, float]:
    """(width, ascent, descent) of a node in cells, generous."""
    if isinstance(n, mp.Sym):
        return _w_label(n.label), (1.6 if n.tall else 1.0), (0.6 if n.tall else 0.3)
    if isinstance(n, mp.Fn):
        return 0.55 * len(n.name) + 0.3, 1.0, 0.3
    if isinstance(n, mp.Text):
        return 0.85 * len(n.text.replace(" ", "")) + 1.0 * n.text.count(" "), 1.2, 0.8
    if isinstance(n, mp.Space):
        return {"thin": 0.25, "med": 0.4, "quad": 1.3, "qquad": 2.2, "neg": 0.0}[n.kind], 0.0, 0.0
    if isinstance(n, mp.Row):
        ds = [_dims(c) for c in n.items]
        if not ds:
            return 0.0, 0.0, 0.0
        return sum(d[0] for d in ds), max(d[1] for d in ds), max(d[2] for d in ds)
    if isinstance(n, mp.Script):
        bw, ba, bd = _dims(n.base) if n.base is not None else (0.0, 1.0, 0.3)
        sw = sa = sd = 0.0
        ba += 0.15 * n.primes
        if n.sup is not None:
            w, a, d = _dims(n.sup)
            sw, ba = max(sw, 0.62 * w), max(ba, 0.65 + 0.62 * (a + d))
        if n.sub is not None:
            w, a, d = _dims(n.sub)
            sw, bd = max(sw, 0.62 * w), max(bd, 0.25 + 0.62 * (a + d) - 0.3)
        return bw + sw + 0.2 * n.primes, ba, bd
    if isinstance(n, (mp.Frac, mp.Binom)):
        top, bot = (n.num, n.den) if isinstance(n, mp.Frac) else (n.top, n.bottom)
        tw, ta, td = _dims(top)
        bw, ba, bd = _dims(bot)
        extra = 0.3 if isinstance(n, mp.Frac) else 0.9
        return max(tw, bw) + extra, 0.6 + 0.15 + (ta + td) * 0.9, (ba + bd) * 0.9 + 0.15 - 0.6
    if isinstance(n, mp.Sqrt):
        w, a, d = _dims(n.body)
        return w + 0.7, a + 0.3, d
    if isinstance(n, mp.BigOp):
        lw = max([_dims(s)[0] for s in (n.sub, n.sup) if s is not None], default=0.0) * 0.62
        if n.label in ("int", "iint", "iiint", "oint"):
            w = (0.8 if n.label == "int" else 1.3) + lw
            return w, 1.5 + (0.4 if n.sup is not None else 0), 0.7 + (0.4 if n.sub is not None else 0)
        if n.label.startswith("fn:"):
            return max(0.55 * (len(n.label) - 3) + 0.3, lw), 1.0, 0.3 + (0.75 if n.sub is not None else 0)
        return max(1.1, lw), 1.2 + (0.75 if n.sup is not None else 0), 0.45 + (0.75 if n.sub is not None else 0)
    if isinstance(n, mp.Delim):
        w, a, d = _dims(n.body)
        return w + 0.45 * (bool(n.left) + bool(n.right)), max(a, 1.0) + 0.1, max(d, 0.3) + 0.1
    if isinstance(n, mp.Accent):
        w, a, d = _dims(n.body)
        return (w, a, d + 0.3) if n.kind == "underline" else (w, a + 0.3, d)
    if isinstance(n, mp.Cases):
        k = len(n.rows)
        w = max(sum(_dims(c)[0] for c in r) + 1.0 * (len(r) - 1) for r in n.rows)
        return w + 0.7, k + 0.3, k - 0.7
    raise TypeError(type(n))


def _seg_dims(segs: list) -> tuple[float, float, float]:
    w, a, d = 0.0, 0.0, 0.0
    for s in segs:
        if isinstance(s, TextSeg):
            t = s.text
            letters = sum(1 for ch in t if ch.isalnum())
            marks = sum(1 for ch in t if not ch.isalnum() and not ch.isspace())
            sw = 0.85 * letters + 0.4 * marks + 1.2 * len(re.findall(r"\S\s+(?=\S)", t))
            sa, sd = 1.2, 0.8
            if t[:1].isspace() or t[-1:].isspace():
                sw += 0.6
        elif isinstance(s, MathSeg):
            sw, sa, sd = _dims(s.tree)
        else:
            sw, sa, sd = _seg_dims(s.body)
            sd += 0.3
        w, a, d = w + sw, max(a, sa), max(d, sd)
    return w, a, d


# --------------------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------------------

def _make_cell(kind: str, src: str, where: str) -> Cell:
    src = src.strip()
    if not src:
        raise ManifestError(f"{where}: empty cell")
    try:
        if kind == "math":
            tree, warnings = mp.parse_math(src)
            segs = [MathSeg(tree, src)]
        else:
            inl = parse_inline(src)
            segs, warnings = inl.segs, inl.warnings
    except ParseError as e:
        raise ManifestError(f"{where}: {e.message} at column {e.pos + 1} in {src!r}") from None
    serious = [m for m, _ in warnings if not m.startswith("unmatched")]
    if serious:
        raise ManifestError(f"{where}: {serious[0]} in {src!r}")
    ns = inline_needs(segs)
    bad = mp.check_labels(ns)
    if bad:
        raise ManifestError(f"{where}: labels missing from the symbol table: {bad}")
    w, a, d = _seg_dims(segs)
    if len(ns) == 1 and not ns[0].label.startswith(("word:", "fn:")):
        w = min(w, 0.9)  # a lone symbol carries no spacing of its own
    return Cell(kind, src, segs, ns, w, a, d)


def load_manifest(path: str | Path) -> list[TPage]:
    path = Path(path)
    pages: list[TPage] = []
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.rstrip()
        where = f"{path.name}:{no}"
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("=="):
            parts = [p.strip() for p in line[2:].split("|")]
            if len(parts) != 3 or not re.fullmatch(r"[A-Z]\d{1,2}", parts[0]) or parts[2] not in PARTS:
                raise ManifestError(f"{where}: page header must be '== A1 | Title | words|core|ext'")
            if any(p.id == parts[0] for p in pages):
                raise ManifestError(f"{where}: duplicate page id {parts[0]}")
            page = TPage(parts[0], parts[1], parts[2], line_no=no)
            page.rows.append(TRow("math", [_make_cell("math", parts[0], where)], no, index=0))
            pages.append(page)
            continue
        if not pages:
            raise ManifestError(f"{where}: row before the first page header")
        page = pages[-1]
        if line.lstrip().startswith(">"):
            if len(page.rows) < 2:
                raise ManifestError(f"{where}: note without a row")
            page.rows[-1].note = line.lstrip()[1:].strip()
            continue
        m = re.match(r"\s*(M|T|P|TABLE):\s*(.*)$", line)
        if not m:
            raise ManifestError(f"{where}: expected 'M:', 'T:', 'P:', 'TABLE:', '>' or '=='")
        kind, body = m.group(1), m.group(2)
        if kind == "TABLE":
            table = [[_make_cell("math", c, where) for c in r.split("&")] for r in body.split(r"\\")]
            if len({len(r) for r in table}) != 1:
                raise ManifestError(f"{where}: table rows have different numbers of cells")
            row = TRow("table", [c for r in table for c in r], no, table=table)
        elif kind == "P":
            row = TRow("para", [_make_cell("text", body, where)], no)
        else:
            k = "math" if kind == "M" else "text"
            row = TRow(k, [_make_cell(k, c, where) for c in body.split(";;")], no)
        row.index = len(page.rows)
        page.rows.append(row)
    for page in pages:
        _measure(page)
    return pages


def cell_gap(row: TRow) -> float:
    """Empty space (cells) the writer is asked to leave between the items of a row."""
    if row.letters:
        return 1.0
    if row.kind == "text" or any(_has_inner_space(c) for c in row.cells):
        return 2.0
    return 1.0


def _has_inner_space(cell: Cell) -> bool:
    """Does the item, seen from above, contain horizontal gaps of its own?

    A fraction bar, a root's roof or an overline bridges the gaps of what it spans, so those
    count as one solid thing; a sign between two operands or a comma inside brackets leaves
    a gap.
    """
    flat: list = []

    def add(n) -> None:
        if isinstance(n, mp.Row):
            for c in n.items:
                add(c)
        elif isinstance(n, mp.Delim):
            flat.append("open")
            add(n.body)
            flat.append("close")
        elif isinstance(n, mp.Script):
            if n.base is not None:
                add(n.base)
        elif isinstance(n, mp.Sym):
            flat.append(n)
        elif isinstance(n, mp.Cases):
            flat.append("space")
        elif isinstance(n, mp.Space):
            if n.kind in ("quad", "qquad"):
                flat.append("space")
        else:
            flat.append("atom")

    text = False
    for seg in cell.segs:
        if isinstance(seg, MathSeg):
            add(seg.tree)
        else:
            text = True
    if text:
        return True
    for i, x in enumerate(flat):
        if x == "space":
            return True
        if isinstance(x, mp.Sym) and 0 < i < len(flat) - 1:
            sym = BY_LABEL.get(x.label)
            if (sym is not None and sym.cls in ("bin", "rel")) or (
                    x.label in ("comma", "semicolon") and not x.decimal):
                return True
    return False


def _measure(page: TPage) -> None:
    prev = None
    for row in page.rows:
        if row.table is not None:
            cols = len(row.table[0])
            col_w = [max(r[j].width for r in row.table) + 0.7 for j in range(cols)]
            row.width = sum(col_w)
            row.asc, row.desc = 1.3, 2.0 * (len(row.table) - 1) + 0.5
        else:
            row.width = sum(c.width for c in row.cells) + cell_gap(row) * (len(row.cells) - 1)
            row.asc = max(c.asc for c in row.cells)
            row.desc = max(c.desc for c in row.cells)
        if row.kind == "para":
            row.span = max(1, math.ceil(row.width / PROSE_WIDTH))
        if prev is not None:
            if page.part == "words":
                row.step = PROSE_STEP
            else:
                gap = 0.8 if (row.kind == "text" and prev.kind == "text") else 0.7
                row.step = max(3, math.ceil(prev.desc + row.asc + gap - 1e-6))
        prev = row


def problems(pages: list[TPage]) -> list[str]:
    """Layout problems of the manifest: rows too wide, pages too long."""
    out = []
    for p in pages:
        if p.lines_used > PAGE_LINES:
            out.append(f"page {p.id}: needs {p.lines_used} grid lines, the page has {PAGE_LINES}")
        for r in p.rows:
            if r.width > PAGE_WIDTH and not r.note and r.kind != "para":
                out.append(f"page {p.id} row {r.index}: about {r.width:.1f} cells wide (limit {PAGE_WIDTH:.0f})")
    return out


# --------------------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------------------

@dataclass
class Coverage:
    normal: Counter = field(default_factory=Counter)  # label -> instances at main-line size
    small: Counter = field(default_factory=Counter)  # label -> instances at index size
    tall: Counter = field(default_factory=Counter)  # label -> instances drawn tall
    words: Counter = field(default_factory=Counter)  # word -> instances
    letters: Counter = field(default_factory=Counter)  # Ukrainian letter -> instances
    initial: Counter = field(default_factory=Counter)
    final: Counter = field(default_factory=Counter)
    bigrams: Counter = field(default_factory=Counter)
    single: Counter = field(default_factory=Counter)  # letters written on their own

    def total_glyphs(self) -> int:
        return sum(self.normal.values()) + sum(self.small.values()) + sum(self.tall.values())


def coverage(pages: list[TPage], part: str | tuple[str, ...] | None = None) -> Coverage:
    """What the pages of a part (or of several parts) collect."""
    parts = (part,) if isinstance(part, str) else part
    cov = Coverage()
    for p in pages:
        if parts and p.part not in parts:
            continue
        for r in p.rows:
            if r.table is not None:
                cov.normal["tablerule"] += 1
            for c in r.cells:
                for n in c.needs:
                    if n.label.startswith("word:"):
                        w = n.label[5:]
                        cov.words[w] += 1
                        low = w.lower()
                        for ch in low:
                            cov.letters[ch] += 1
                        cov.initial[w[0]] += 1
                        cov.final[low[-1]] += 1
                        if len(w) == 1:
                            cov.single[w] += 1
                        for a, b in zip(low, low[1:]):
                            cov.bigrams[a + b] += 1
                    elif n.tall:
                        cov.tall[n.label] += 1
                    elif n.level > 0:
                        cov.small[n.label] += 1
                    else:
                        cov.normal[n.label] += 1
    return cov


def all_words(pages: list[TPage]) -> list[str]:
    return [w for p in pages for r in p.rows for c in r.cells for w in words_of(c.segs)]


__all__ = ["Cell", "TRow", "TPage", "ManifestError", "load_manifest", "problems", "coverage", "Coverage",
           "cell_gap", "all_words", "PAGE_LINES", "PAGE_WIDTH", "TOP_LINE", "PARTS", "PROSE_STEP",
           "UnderlineSeg"]
