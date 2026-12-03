"""Inline content of the input format: Ukrainian text with ``$...$`` formulas.

Text is plain: letters, digits, spaces and ordinary punctuation.  The only markup allowed
outside a formula is ``\\underline{...}``.  Anything else is an error, never a guess.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .mathparse import Need, ParseError, Row, needs, parse_math
from .symbols import LETTERS, TEXT_INPUT


@dataclass
class TextSeg:
    text: str
    pos: int = 0


@dataclass
class MathSeg:
    tree: Row
    src: str
    pos: int = 0


@dataclass
class UnderlineSeg:
    body: list
    pos: int = 0


@dataclass
class Inline:
    segs: list
    warnings: list[tuple[str, int]] = field(default_factory=list)
    errors: list[tuple[str, int]] = field(default_factory=list)  # only filled when errors are collected


_WORD = re.compile(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*")
_AMBIGUOUS_COMMA = re.compile(r"\d,\d")


def _matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    j = open_pos
    while j < len(src):
        c = src[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise ParseError("unclosed {", open_pos)


def parse_inline(src: str, offset: int = 0, collect: bool = False) -> Inline:
    """Split a line of the input format into text and formulas and parse the formulas.

    With ``collect`` every problem is recorded in ``Inline.errors`` (the offending piece is left
    out) instead of stopping at the first one."""
    segs: list = []
    warnings: list[tuple[str, int]] = []
    errors: list[tuple[str, int]] = []

    def fail(message: str, pos: int) -> None:
        if not collect:
            raise ParseError(message, pos)
        errors.append((message, pos))
    i, n = 0, len(src)
    buf_start = 0

    def flush(end: int) -> None:
        if end > buf_start:
            text = src[buf_start:end]
            clean = []
            for k, ch in enumerate(text):
                if ch.isspace() or ch in LETTERS or ch.isdigit() or ch in TEXT_INPUT:
                    clean.append(ch)
                    continue
                fail(f"character {ch!r} is not allowed in text", offset + buf_start + k)
            segs.append(TextSeg("".join(clean), offset + buf_start))

    while i < n:
        c = src[i]
        if c == "$":
            flush(i)
            j = src.find("$", i + 1)
            if j < 0:
                fail("formula opened with $ is not closed", offset + i)
                i = n
                buf_start = n
                break
            body = src[i + 1: j]
            if not body.strip():
                fail("empty formula", offset + i)
                i = j + 1
                buf_start = i
                continue
            try:
                tree, w = parse_math(body)
            except ParseError as e:
                fail(e.message, offset + i + 1 + e.pos)
                i = j + 1
                buf_start = i
                continue
            warnings += [(m, offset + i + 1 + p) for m, p in w]
            m = _AMBIGUOUS_COMMA.search(body)
            if m:
                warnings.append(("comma between digits: write {,} for a decimal comma or ', ' for a separator",
                                 offset + i + 1 + m.start() + 1))
            segs.append(MathSeg(tree, body, offset + i + 1))
            i = j + 1
            buf_start = i
        elif c == "\\":
            m = re.match(r"\\underline\s*\{", src[i:])
            if not m:
                fail("commands are only allowed inside $...$ (except \\underline{...})", offset + i)
                flush(i)
                m2 = re.match(r"\\[a-zA-Z]+|\\.", src[i:])
                i += m2.end() if m2 else 1
                buf_start = i
                continue
            flush(i)
            open_pos = i + m.end() - 1
            try:
                close = _matching_brace(src, open_pos)
            except ParseError as e:
                fail(e.message, offset + e.pos)
                i = n
                buf_start = n
                break
            inner = parse_inline(src[open_pos + 1: close], offset + open_pos + 1, collect)
            warnings += inner.warnings
            errors += inner.errors
            segs.append(UnderlineSeg(inner.segs, offset + i))
            i = close + 1
            buf_start = i
        elif c in "{}":
            fail(f"{c!r} is only allowed inside $...$", offset + i)
            flush(i)
            i += 1
            buf_start = i
        else:
            i += 1
    flush(n)
    return Inline(segs, warnings, errors)


def text_needs(text: str) -> list[Need]:
    """Glyph requirements of a piece of plain text: whole words, digits, punctuation."""
    out: list[Need] = []
    i = 0
    while i < len(text):
        m = _WORD.match(text, i)
        if m:
            out.append(Need("word:" + m.group(0), 0))
            i = m.end()
            continue
        ch = text[i]
        if not ch.isspace():
            out.append(Need(TEXT_INPUT.get(ch, ch), 0))
        i += 1
    return out


def inline_needs(segs: list) -> list[Need]:
    out: list[Need] = []
    for s in segs:
        if isinstance(s, TextSeg):
            out += text_needs(s.text)
        elif isinstance(s, MathSeg):
            out += needs(s.tree)
        elif isinstance(s, UnderlineSeg):
            out.append(Need("underline", 0))
            out += inline_needs(s.body)
    return out


def words_of(segs: list) -> list[str]:
    """Ukrainian/Latin words of the text parts, in order."""
    return [n.label[5:] for n in inline_needs(segs) if n.label.startswith("word:")]
