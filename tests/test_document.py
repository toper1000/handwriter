"""Block-level format: parsing, problems with line numbers, and every documented example."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from handwriter.document import (Formula, Heading, NewPage, Paragraph, Skip, Space, Table, parse_document)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = re.compile(r"```solution\n(.*?)```", re.S)


def doc_examples() -> list[tuple[str, int, str]]:
    out = []
    for name in ("FORMAT.md", "CONVERTER_PROMPT.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for i, m in enumerate(EXAMPLE.finditer(text), 1):
            out.append((name, i, m.group(1)))
    return out


def test_blocks():
    doc = parse_document(
        "# № 7\n\nНехай $A$ — подія.\n  другий рядок\n\n$$x = 1 \\\\ = 2$$\n\n| $a$ | $b$ |\n| 1 | 2 |\n\n[skip 2]\n[space 6]\n[newpage]\n")
    kinds = [type(b) for b in doc.blocks]
    assert kinds == [Heading, Paragraph, Formula, Table, Skip, Space, NewPage]
    assert doc.ok
    para, formula, table, skip, space = doc.blocks[1], doc.blocks[2], doc.blocks[3], doc.blocks[4], doc.blocks[5]
    assert len(para.lines) == 1  # consecutive lines form one paragraph
    assert len(formula.rows) == 2  # \\ forces a break
    assert [len(r) for r in table.rows] == [2, 2]
    assert skip.rows == 2 and space.cells == 6


def test_forced_break_and_indent():
    doc = parse_document("перший \\\\\nдругий\n\n    $$x^2$$\n")
    assert len(doc.blocks[0].lines) == 2
    assert doc.blocks[1].indent == 2.0


def test_first_line_indent():
    # one source line: the indent is that of the first written line
    one = parse_document("    Перший рядок абзацу, який буде перенесено.\n").blocks[0]
    assert one.indent == 2.0 and one.rest_indent is None
    # several source lines: the further lines say where the rest of the paragraph starts
    red = parse_document("    Перший рядок\nдругий рядок\nтретій\n").blocks[0]
    assert red.indent == 2.0 and red.rest_indent == 0.0
    block = parse_document("  Перший рядок\n  другий рядок\n").blocks[0]
    assert block.indent == 1.0 and block.rest_indent == 1.0


def test_problems_have_line_numbers_and_all_are_reported():
    doc = parse_document("# ок\n\nтекст $\\foo$ і $\\mathbb{R}$ далі\n\n$$x \\heartsuit y$$\n\n[what]\n")
    errors = [(p.line, p.message) for p in doc.problems if p.severity == "error"]
    assert [e[0] for e in errors] == [3, 3, 5, 7]
    assert "\\foo" in errors[0][1] and "\\mathbb" in errors[1][1] and "\\heartsuit" in errors[2][1]
    assert not doc.ok


def test_decimal_comma_warning():
    doc = parse_document("$$x = 0,5$$\n")
    assert doc.ok and any(p.severity == "warning" for p in doc.problems)
    assert not parse_document("$$x = 0{,}5$$\n").problems


def test_table_rows_must_match():
    assert not parse_document("| 1 | 2 |\n| 1 |\n").ok


@pytest.mark.parametrize("name,index,text", doc_examples(), ids=lambda v: str(v)[:24])
def test_documented_examples_are_valid(name, index, text):
    doc = parse_document(text)
    assert doc.problems == [], f"{name} example {index}: {[str(p) for p in doc.problems]}"
    assert doc.blocks


def test_documented_examples_pass_check_against_the_library():
    """With a glyph library present, every documented example must be writable."""
    import reflib
    folder = reflib.folder()
    from handwriter.check import check_document
    from handwriter.library import Library

    import numpy as np

    from handwriter.pipeline import make_hand

    lib = Library.load(folder)
    hand = make_hand(lib, np.random.default_rng(0))
    for name, index, text in doc_examples():
        res = check_document(parse_document(text), lib, hand)
        assert res.ok, f"{name} example {index}: {[str(p) for p in res.problems]}"
