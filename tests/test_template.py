"""The template manifest must stay valid: every cell parses, rows fit the page, and each step
collects what it promises (the numbers quoted in TEMPLATE.md come from the same functions)."""
from __future__ import annotations

from pathlib import Path

from handwriter.symbols import CYR_LOWER, CYR_UPPER, SYMBOLS
from handwriter.template import coverage, load_manifest, problems
from tools.build_template import word_page_facts
from tools.design_words import Inventory, tokens

ROOT = Path(__file__).resolve().parents[1]


def _pages():
    return load_manifest(ROOT / "template" / "manifest.txt")


def test_manifest_loads_and_fits_the_page():
    pages = _pages()
    assert len({p.id for p in pages}) == len(pages)
    assert problems(pages) == []
    for p in pages:
        assert p.rows[0].cells[0].src == p.id  # every page starts with its code
    assert [p.part for p in pages][:5] == ["words"] * 5  # step 1 comes first


def test_every_core_symbol_is_collected_in_steps_1_and_2():
    cov = coverage(_pages(), ("words", "core"))
    for s in SYMBOLS:
        if s.tier != "core" or s.cat in ("cyr_lower", "cyr_upper"):
            continue
        if s.label == "apostrophe":
            assert cov.letters["'"] >= 1
            continue
        total = cov.normal[s.label] + cov.small[s.label] + cov.tall[s.label]
        assert total >= 1, f"{s.label} is never written in steps 1 and 2"


def test_word_pages_hold_every_letter_capital_and_mark():
    pages = _pages()
    facts = word_page_facts(pages)
    for ch in CYR_LOWER:
        assert facts["letters"].get(ch, 0) >= (5 if ch == "ґ" else 10), ch
    for ch in CYR_UPPER:
        assert facts["capitals"].get(ch, 0) >= (1 if ch in "ИЬ" else 2), ch
    cov = coverage(pages, "words")
    for ch in CYR_LOWER + CYR_UPPER:  # each letter also stands on its own once
        assert cov.single[ch] >= 1, ch
    for label, n in {"comma": 10, "period": 10, "colon": 4, "semicolon": 4, "question": 4, "excl": 4,
                     "dash": 3, "laquo": 3, "raquo": 3, "ldots": 2, "numero": 2, "lparen": 2, "rparen": 2}.items():
        assert cov.normal[label] >= n, label
    assert cov.letters["'"] >= 5 and cov.letters["-"] >= 3  # apostrophe and hyphen inside words


def test_word_pages_cover_the_joins_of_ordinary_text():
    facts = word_page_facts(_pages())
    assert facts["pair_cov"] >= 94.0  # share of joins whose pair of letters is written at least once
    assert facts["pair_cov2"] >= 80.0  # ... at least twice
    assert 1500 <= facts["n_letters"] <= 1900  # about half an hour of writing, not more


def test_assembly_plan_prefers_written_runs_and_matching_neighbours():
    assert tokens("Тоді по-перше, розв'яжу США!") == ["Тоді", "по", "перше", "розв'яжу"]
    inv = Inventory(["маємо", "тоді", "мати"])
    assert inv.plan("маємо") == (1, [0, 0, 0])  # written as a whole
    assert inv.plan("має") == (1, [0, 0, 0])  # one written run from the start of a word
    pieces, kinds = inv.plan("мато")  # "мат" from "мати" + "о", which was written after another letter
    assert pieces == 2 and sum(kinds) == 2
    assert inv.plan("жук") is None  # letters that were never written
