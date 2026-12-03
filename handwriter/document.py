"""The input format, block level.

A solution file is plain UTF-8 text.  Blocks are separated by blank lines:

    # № 7                      heading: one line, written centred
    Text with $formulas$ ...   paragraph: wrapped by the renderer; a line ending in \\\\ forces a break
        indented text          leading spaces indent a paragraph or formula (two spaces = one cell)
    $$ formula $$              formula on its own line(s); \\\\ inside forces a break
    | a | b |                  table: consecutive lines that start with |
    [skip]  [skip 2]           leave empty writing rows
    [space 6]                  leave 6 cells of height empty (for a drawing made by hand)
    [newpage]                  continue on the next page photo
    [graph] ... [end]          a drawing: axes, curves, hatched regions (see graphspec.py)

The renderer is a literal transcriber: it writes what the file says and decides nothing
about the structure of a solution.  Everything that cannot be written is an error with a
line number; nothing is skipped silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import mathparse as mp
from .graphspec import GraphSpec, Label, parse_graph
from .inline import Inline, MathSeg, TextSeg, UnderlineSeg, parse_inline
from .mathparse import ParseError


@dataclass
class Problem:
    line: int
    column: int
    message: str
    severity: str = "error"  # error | warning

    def __str__(self) -> str:
        return f"line {self.line}, column {self.column}: {self.severity}: {self.message}"


@dataclass
class Block:
    line: int = 0
    indent: float = 0.0  # cells; two leading spaces in the source = one cell


@dataclass
class Heading(Block):
    content: Inline = None


@dataclass
class Paragraph(Block):
    lines: list[Inline] = field(default_factory=list)  # forced line breaks split the paragraph
    # where the lines after the first one start (cells): the indent of the paragraph's further
    # source lines; None when it has a single source line (text then goes back to the left edge,
    # a formula keeps its indent)
    rest_indent: float | None = None


@dataclass
class Formula(Block):
    rows: list[mp.Row] = field(default_factory=list)  # forced breaks split the formula
    sources: list[str] = field(default_factory=list)


@dataclass
class Table(Block):
    rows: list[list[Inline]] = field(default_factory=list)


@dataclass
class Skip(Block):
    rows: int = 1


@dataclass
class Space(Block):
    cells: float = 4.0


@dataclass
class NewPage(Block):
    pass


@dataclass
class Graph(Block):
    spec: GraphSpec = None


@dataclass
class Document:
    blocks: list[Block]
    problems: list[Problem]

    @property
    def ok(self) -> bool:
        return not any(p.severity == "error" for p in self.problems)


_DIRECTIVE = re.compile(r"\[(skip|space|newpage)(?:\s*:?\s*([0-9]+(?:[.,][0-9]+)?))?\]\s*$")
_BREAK = re.compile(r"\\\\\s*$")
_GRAPH = re.compile(r"\[graph\]\s*$", re.I)
_END = re.compile(r"\[end\]\s*$", re.I)


def _split_math_rows(src: str) -> list[tuple[str, int]]:
    """Split a formula at top-level \\\\ (not inside braces or environments)."""
    out, depth, env, start, i = [], 0, 0, 0, 0
    while i < len(src):
        ch = src[i]
        if src.startswith(r"\begin", i):
            env += 1
        elif src.startswith(r"\end", i):
            env -= 1
        if ch == "\\" and i + 1 < len(src):
            if src[i + 1] == "\\" and depth == 0 and env == 0:
                out.append((src[start:i], start))
                i += 2
                start = i
                continue
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    out.append((src[start:], start))
    return [(s, p) for s, p in out if s.strip()]


def parse_document(text: str) -> Document:
    lines = text.splitlines()
    blocks: list[Block] = []
    problems: list[Problem] = []

    def inline(src: str, line_no: int, col0: int = 0) -> Inline | None:
        inl = parse_inline(src, collect=True)
        for msg, pos in inl.errors:
            problems.append(Problem(line_no, col0 + pos + 1, msg))
        for msg, pos in inl.warnings:
            problems.append(Problem(line_no, col0 + pos + 1, msg, "warning"))
        return inl

    def indent_of(raw: str) -> float:
        lead = len(raw) - len(raw.lstrip(" \t"))
        lead += 3 * raw[:lead].count("\t")
        return min(8.0, lead / 2.0)

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        no = i + 1
        if not s:
            i += 1
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            inl = inline(body, no, raw.index(body) if body else 0)
            if inl is not None:
                blocks.append(Heading(no, content=inl))
            i += 1
            continue
        if _GRAPH.match(s):
            inner: list[tuple[int, str]] = []
            i += 1
            while i < n and not _END.match(lines[i].strip()):
                if _GRAPH.match(lines[i].strip()) or _DIRECTIVE.match(lines[i].strip()):
                    break
                inner.append((i + 1, lines[i]))
                i += 1
            if i >= n or not _END.match(lines[i].strip()):
                problems.append(Problem(no, 1, "[graph] is not closed with [end]"))
                continue
            i += 1
            spec = parse_graph(inner, no, lambda ln, col, msg: problems.append(Problem(ln, col, msg)))
            if spec is not None:
                blocks.append(Graph(no, spec=spec))
            continue
        if _END.match(s):
            problems.append(Problem(no, 1, "[end] without a [graph] before it"))
            i += 1
            continue
        m = _DIRECTIVE.match(s)
        if m:
            kind, val = m.group(1), m.group(2)
            num = float(val.replace(",", ".")) if val else None
            if kind == "skip":
                blocks.append(Skip(no, rows=int(num) if num else 1))
            elif kind == "space":
                if num is None:
                    problems.append(Problem(no, 1, "[space N] needs the height in cells, e.g. [space 6]"))
                else:
                    blocks.append(Space(no, cells=num))
            else:
                blocks.append(NewPage(no))
            i += 1
            continue
        if s.startswith("[") and s.endswith("]") and re.fullmatch(r"\[[a-z]+[^\]]*\]", s):
            problems.append(Problem(no, 1, f"unknown directive {s}; known: [skip], [skip N], [space N], [newpage], "
                                           f"[graph] ... [end]"))
            i += 1
            continue
        if s.startswith("$$"):
            start = i
            buf = [raw[raw.index("$$") + 2:]]
            closed = "$$" in buf[0]
            while not closed and i + 1 < n:
                i += 1
                buf.append(lines[i])
                closed = "$$" in lines[i]
            if not closed:
                problems.append(Problem(start + 1, 1, "formula opened with $$ is not closed"))
                i += 1
                continue
            joined = "\n".join(buf)
            body, _, rest = joined.partition("$$")
            if rest.strip():
                problems.append(Problem(i + 1, 1, "text after the closing $$ (put it in its own paragraph)"))
            f = Formula(start + 1, indent_of(raw))
            for part, _pos in _split_math_rows(body):
                try:
                    tree, warns = mp.parse_math(part)
                except ParseError as e:
                    line_off = body[: _pos + e.pos].count("\n")
                    problems.append(Problem(start + 1 + line_off, e.pos + 1, e.message))
                    continue
                for msg, pos in warns:
                    problems.append(Problem(start + 1, pos + 1, msg, "warning"))
                if re.search(r"\d,\d", part):
                    problems.append(Problem(start + 1, 1, "comma between digits: write {,} for a decimal comma "
                                                          "or ', ' for a separator", "warning"))
                f.rows.append(tree)
                f.sources.append(part.strip())
            if f.rows:
                blocks.append(f)
            i += 1
            continue
        if s.startswith("|"):
            t = Table(no)
            while i < n and lines[i].strip().startswith("|"):
                row = lines[i].strip().strip("|")
                if re.fullmatch(r"[\s:\-|]+", row):
                    i += 1
                    continue
                cells = []
                for cell in re.split(r"(?<!\\)\|", row):
                    inl = inline(cell.strip(), i + 1)
                    if inl is not None:
                        cells.append(inl)
                t.rows.append(cells)
                i += 1
            if t.rows and len({len(r) for r in t.rows}) != 1:
                problems.append(Problem(no, 1, "table rows have different numbers of cells"))
            elif t.rows:
                blocks.append(t)
            continue
        # paragraph
        p = Paragraph(no, indent_of(raw))
        cur: list[str] = []
        cur_line = no
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "$$", "|")) \
                and not _DIRECTIVE.match(lines[i].strip()) and not _GRAPH.match(lines[i].strip()):
            if i + 1 > no:
                later = indent_of(lines[i])
                p.rest_indent = later if p.rest_indent is None else min(p.rest_indent, later)
            piece = lines[i].strip()
            forced = bool(_BREAK.search(piece))
            if forced:
                piece = _BREAK.sub("", piece).rstrip()
            cur.append(piece)
            if forced:
                inl = inline(" ".join(cur), cur_line)
                if inl is not None:
                    p.lines.append(inl)
                cur, cur_line = [], i + 2
            i += 1
        if cur:
            inl = inline(" ".join(cur), cur_line)
            if inl is not None:
                p.lines.append(inl)
        if p.lines:
            blocks.append(p)
    return Document(blocks, problems)


def load_document(path: str | Path) -> Document:
    return parse_document(Path(path).read_text(encoding="utf-8-sig"))  # a BOM (Notepad) is fine


def all_inlines(doc: Document):
    """Every inline piece of the document with its line number (for checks)."""
    for b in doc.blocks:
        if isinstance(b, Heading):
            yield b.line, b.content.segs
        elif isinstance(b, Paragraph):
            for inl in b.lines:
                yield b.line, inl.segs
        elif isinstance(b, Table):
            for r in b.rows:
                for c in r:
                    yield b.line, c.segs
        elif isinstance(b, Formula):
            for tree, src in zip(b.rows, b.sources):
                yield b.line, [MathSeg(tree, src)]
        elif isinstance(b, Graph):
            for lab in b.spec.labels() + _GRAPH_NAMES:
                if lab.tree is not None:
                    yield (lab.line or b.line), [MathSeg(lab.tree, lab.src)]


# what every drawing has unless told otherwise: the names of the axes and the 0 where they cross
_GRAPH_NAMES = [Label(s_, mp.parse_math(s_)[0], 0) for s_ in ("x", "y", "0")]

__all__ = ["Document", "Block", "Heading", "Paragraph", "Formula", "Table", "Skip", "Space", "NewPage", "Graph", "Problem",
           "parse_document", "load_document", "all_inlines", "TextSeg", "UnderlineSeg"]
