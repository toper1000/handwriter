"""Layout logic on a tiny artificial glyph library (rectangles), independent of the real one."""
from __future__ import annotations

import numpy as np
import pytest

from handwriter.compose import Area, Composer
from handwriter.document import parse_document
from handwriter.ink import PPC
from handwriter.layout import Hand, MissingGlyph, row_atoms, row_box
from handwriter.library import Glyph, Library
from handwriter.mathparse import parse_math
from handwriter.prose import Prose

C = float(PPC)


def rect(label: str, w: float, asc: float, desc: float = 0.0, level: int = 0, text: str = "") -> Glyph:
    """A glyph that is a solid block: ``w`` wide, reaching ``asc`` above and ``desc`` below the baseline (cells)."""
    pad = 4
    hh, ww = int((asc + desc) * C) + 2 * pad, int(w * C) + 2 * pad
    a = np.zeros((hh, ww), np.float32)
    a[pad:-pad, pad:-pad] = 1.5
    return Glyph(0, label, level, "sample", f"test/{label}", pad, pad + int(asc * C), int(w * C), int(asc * C),
                 int(desc * C), 1.0, text, a=a, meta={"peak": 1.5})


def make_lib() -> Library:
    lib = Library()
    for ch in "0123456789":
        lib.add(rect(ch, 0.5, 0.85))
        lib.add(rect(ch, 0.35, 0.55, level=1))
    for ch in "xyzabn":
        lib.add(rect(ch, 0.55, 0.6))
        lib.add(rect(ch, 0.4, 0.4, level=1))
    for label, w, asc, desc in (("eq", 0.6, 0.5, -0.2), ("plus", 0.5, 0.6, -0.1), ("minus", 0.5, 0.4, -0.3),
                                ("lparen", 0.3, 1.1, 0.2), ("rparen", 0.3, 1.1, 0.2), ("fracbar", 1.5, 0.45, -0.38),
                                ("comma", 0.2, 0.1, 0.3), ("int", 0.6, 1.4, 0.3), ("radical", 1.2, 1.1, 0.1)):
        lib.add(rect(label, w, asc, desc))
    lib.words["тоді"].append(rect("word", 2.5, 0.7, 0.3, text="тоді"))
    lib.glyphs.append(lib.words["тоді"][0])
    lib.stats = {}
    return lib


def hand(seed: int = 0) -> Hand:
    lib = make_lib()
    rng = np.random.default_rng(seed)
    h = Hand(lib, rng)
    h.prose = Prose(lib, rng)
    return h


def inks(box, label):
    return [k for k in box.inks if k.g.label == label]


def test_symbols_run_left_to_right_without_overlap():
    box = row_box(hand(), parse_math("x = 2 + y")[0].items, 0)
    xs = [k.x for k in box.inks]
    assert xs == sorted(xs)
    for a, b in zip(box.inks, box.inks[1:]):
        assert b.x >= a.x + a.g.w, "ink of neighbours must not overlap"


def test_exponent_is_small_and_raised_index_is_lowered():
    h = hand()
    box = row_box(h, parse_math("x^2")[0].items, 0)
    base, exp = box.inks
    assert exp.g.level == 1 and exp.y < -0.3 * C and exp.x >= base.x + base.g.w - 2
    box = row_box(h, parse_math("x_1")[0].items, 0)
    base, sub = box.inks
    assert sub.g.level == 1 and sub.y > 0


def test_fraction_has_bar_between_numerator_and_denominator_and_bar_spans_both():
    box = row_box(hand(), parse_math(r"\frac{x + y}{2}")[0].items, 0)
    bar = inks(box, "fracbar")[0]
    num = [k for k in box.inks if k.y < bar.y and k.g.label != "fracbar"]
    den = [k for k in box.inks if k.y > bar.y and k.g.label != "fracbar"]
    assert len(num) == 3 and len(den) == 1
    left = min(k.x for k in num + den)
    right = max(k.x + k.g.w for k in num + den)
    assert bar.x <= left + 2 and bar.x + bar.g.w >= right - 2
    assert box.tall


def test_brackets_grow_around_a_fraction_but_not_around_plain_content():
    h = hand()
    plain = row_box(h, parse_math("(x + y)")[0].items, 0)
    tall = row_box(h, parse_math(r"(\frac{x}{y})")[0].items, 0)
    hp = max(k.g.asc + k.g.desc for k in inks(plain, "lparen"))
    paren = inks(tall, "lparen")[0]
    ht = paren.g.asc + paren.g.desc
    assert ht > 1.15 * hp
    inner = [k for k in tall.inks if k.g.label not in ("lparen", "rparen")]
    top = min(k.y - k.g.asc for k in inner)
    bottom = max(k.y + k.g.desc for k in inner)
    assert paren.y - paren.g.asc <= top + 0.1 * C and paren.y + paren.g.desc >= bottom - 0.1 * C, \
        "the bracket reaches from the top of the numerator to the bottom of the denominator"
    assert "stretched" in h.report and h.report["stretched"]


def hand_with_pairs(seed: int) -> Hand:
    """A hand that has written its brackets and bars many ways: most of them the usual one, a
    closing bracket up around a raised term, a short bar that stands on the line like a digit
    and the long bar of an "evaluated at"."""
    h = hand(seed)
    for _ in range(4):
        h.lib.add(rect("lparen", 0.3, 1.1, 0.2))
        h.lib.add(rect("rparen", 0.3, 1.1, 0.2))
        h.lib.add(rect("vert", 0.1, 1.25, 0.25))
    for _ in range(3):
        h.lib.add(rect("rparen", 0.3, 1.6, -0.1))
        h.lib.add(rect("vert", 0.1, 1.2, -0.02))
        h.lib.add(rect("vert", 0.1, 1.4, 0.85))
    return h


def test_the_two_brackets_of_a_pair_are_alike():
    from handwriter import layout as L
    odd = 0
    for seed in range(40):
        for src in ("(x + y)^2", "1 - (1 - x)^n + (a + b)"):
            box = row_box(hand_with_pairs(seed), parse_math(src)[0].items, 0)
            for a, b in zip(inks(box, "lparen"), inks(box, "rparen")):
                assert L.alike(a.g, b.g), f"seed {seed}, {src}: a closing bracket unlike the one that opens"
        # ... and that is the rule's doing: left to themselves the two are chosen each for itself
        h = hand_with_pairs(seed)
        h.of_a_pair = lambda gs, got, mate=None, usual=False: got
        box = row_box(h, parse_math("(x + y)^2")[0].items, 0)
        odd += not L.alike(inks(box, "lparen")[0].g, inks(box, "rparen")[0].g)
    assert odd >= 5, "the test library must hold closing brackets that do not go with the opening one"


def test_the_bars_of_a_modulus_are_two_of_the_usual_bars_and_a_single_bar_is_any():
    from handwriter import layout as L
    single = set()
    for seed in range(40):
        for src in ("|x - 2| = 3", r"\left|x - 2\right| = 3", "|x| + |y|^2"):
            h = hand_with_pairs(seed)
            bars = inks(row_box(h, parse_math(src)[0].items, 0), "vert")
            assert len(bars) in (2, 4)
            for a, b in zip(bars[::2], bars[1::2]):
                assert L.alike(a.g, b.g), f"seed {seed}, {src}: the two bars of a modulus differ"
                for k in (a, b):
                    assert k.g.desc > 0.1 * C and k.g.asc + k.g.desc < 1.8 * C, \
                        f"seed {seed}, {src}: a bar that reads as a digit, or the long bar of another sign"
        g = inks(row_box(hand_with_pairs(seed), parse_math("x | y")[0].items, 0), "vert")[0].g
        single.add((g.asc, g.desc))
    assert len(single) == 3, "a bar that stands alone is any bar he wrote"


def test_the_rule_about_pairs_draws_no_random_number_and_leaves_good_pairs_alone():
    from handwriter import layout as L
    src = parse_math("(x + y)^2 + (a + b) = (x - 2)")[0].items
    untouched = changed = 0
    for seed in range(60):
        with_rule, without = hand_with_pairs(seed), hand_with_pairs(seed)
        without.of_a_pair = lambda gs, got, mate=None, usual=False: got
        a, b = row_box(with_rule, src, 0), row_box(without, src, 0)
        assert with_rule.rng.bit_generator.state == without.rng.bit_generator.state, "the rule drew a random number"
        if all(L.alike(x.g, y.g) for x, y in zip(inks(b, "lparen"), inks(b, "rparen"))):
            # nothing for the rule to do: the formula is written glyph for glyph as without it
            assert [(k.g.id, k.x, k.y) for k in a.inks] == [(k.g.id, k.x, k.y) for k in b.inks]
            untouched += 1
        else:
            changed += 1
    assert untouched >= 5 and changed >= 5


def test_an_exponent_after_a_bracket_stands_by_the_top_of_the_bracket():
    """Its foot is as far under the top of the bracket as he writes it - not at a height above the
    line taken from his exponents after brackets of any size (after an ordinary bracket it then
    stood at the top of the bracket, a row up)."""
    def measured(seed: int) -> Hand:
        h = hand(seed)
        # his exponents after a «)»: brackets reaching 1.0 to 1.9 cells up, the foot of the
        # exponent always about half a cell under the top
        h.st = {"scripts": [dict(kind="sup", base="rparen", level=0, dx=0.1, base_h=t, base_d=0.2, raise_=t - u,
                                 bottom=t - u, top=t - u + 0.6, h=0.6)
                            for t, u in ((1.0, 0.45), (1.1, 0.5), (1.2, 0.55), (1.4, 0.5), (1.6, 0.45), (1.7, 0.55),
                                         (1.8, 0.5), (1.9, 0.5))]}
        return h

    feet = set()
    for seed in range(30):
        box = row_box(measured(seed), parse_math("(x + y)^2")[0].items, 0)
        two, bracket = inks(box, "2")[0], inks(box, "rparen")[0]
        foot = -two.y / C  # (the line the exponent stands on, cells above the line of the row)
        under = bracket.g.asc / C - foot
        assert 0.4 <= under <= 0.6, f"seed {seed}: the foot of the exponent {under:.2f} cell under the top of the bracket"
        feet.add(round(foot, 2))
    assert len(feet) > 1, "... and not always at the same height"


def test_missing_glyph_is_an_error_not_a_substitution():
    with pytest.raises(MissingGlyph) as e:
        row_box(hand(), parse_math(r"x \cup y")[0].items, 0)
    assert e.value.label == "cup"


def test_long_formula_breaks_after_a_sign_and_repeats_it():
    h = hand()
    comp = Composer(h, h.rng)
    atoms = row_atoms(h, parse_math("x = 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9")[0].items, 0, flatten=True, mark_breaks=True)
    lines = comp.break_lines(atoms, 6 * C, 6 * C)
    assert len(lines) >= 2
    for prev, nxt in zip(lines, lines[1:]):
        assert prev[-1].brk == "op"
        assert nxt[0].first[0] == prev[-1].last[0], "the sign is written again at the start of the next line"


def test_lines_sit_on_printed_lines_two_cells_apart_and_stay_on_the_page():
    h = hand()
    comp = Composer(h, h.rng)
    doc = parse_document("$$x = 1$$\n\n$$y = 2$$\n\n$$z = 3$$\n")
    pages, overflow = comp.compose(doc, [Area(2.0, 28.0, 4, 40, 4)])
    assert not overflow
    vs = [ln.v for ln in pages[0].lines]
    assert all(abs(v - round(v)) < 0.4 for v in vs)
    assert [round(b - a) for a, b in zip(vs, vs[1:])] == [2, 2]
    assert all(2.0 - 0.6 <= ln.u <= 28.0 for ln in pages[0].lines)


def test_text_that_does_not_fit_is_reported_and_continues_on_the_next_page():
    h = hand()
    comp = Composer(h, h.rng)
    doc = parse_document("\n\n".join("$$x = %d$$" % i for i in range(9)) + "\n")
    one = Composer(hand(), np.random.default_rng(0)).compose(doc, [Area(2.0, 28.0, 4, 12, 4)])
    assert one[1], "overflow must be reported when no further page is given"
    pages, overflow = comp.compose(doc, [Area(2.0, 28.0, 4, 12, 4), Area(2.0, 28.0, 4, 40, 4)])
    assert not overflow and len(pages) == 2 and len(pages[0].lines) + len(pages[1].lines) == 9


def test_a_paragraph_that_runs_on_to_a_narrower_page_is_broken_again_there():
    """Lines are as long as the page they are written on.  (A paragraph begun on a page 27 cells
    wide kept its line lengths on the next page, 26 cells wide, and ran over its edge.)"""
    text = "тоді " * 40
    doc = parse_document(text.strip() + chr(10))
    for seed in range(3):
        h = hand(seed)
        comp = Composer(h, h.rng)
        wide, narrow = Area(2.0, 30.0, 4, 8, 4, 30.4), Area(2.0, 16.0, 4, 60, 4, 16.4)
        pages, overflow = comp.compose(doc, [wide, narrow])
        assert not overflow and not comp.problems, comp.problems
        assert len(pages) == 2 and pages[1].lines
        for page, area in zip(pages, (wide, narrow)):
            for ln in page.lines:
                assert ln.u + ln.box.w / C <= area.hard_right + 0.05, (seed, ln.u, ln.box.w / C)
        # no word is lost or written twice on the way
        assert sum(len(ln.box.inks) for pg in pages for ln in pg.lines) == 40
        assert max(len(ln.box.inks) for ln in pages[1].lines) < max(len(ln.box.inks) for ln in pages[0].lines)


def test_a_formula_that_runs_on_to_the_next_page_keeps_every_sign_once():
    h = hand()
    comp = Composer(h, h.rng)
    doc = parse_document("$$x = " + " + ".join(str(i % 10) for i in range(60)) + "$$" + chr(10))
    pages, overflow = comp.compose(doc, [Area(2.0, 30.0, 4, 8, 4, 30.4), Area(2.0, 14.0, 4, 80, 4, 14.4)])
    assert not overflow and len(pages) == 2
    lines = [ln for pg in pages for ln in pg.lines]
    labels = [k.g.label for ln in lines for k in ln.box.inks]
    # 60 digits, x, =, 59 plus signs, and one sign written again at the start of every continuation line
    assert labels.count("plus") + labels.count("eq") == 60 + (len(lines) - 1)
    assert sum(lab.isdigit() for lab in labels) == 60
    for ln in pages[1].lines:
        assert ln.u + ln.box.w / C <= 14.4 + 0.05


def test_a_line_of_words_with_marks_keeps_to_its_line_like_running_text():
    """Words with list markers, digits and commas between them are running text: such a line keeps as
    near to its printed line as any line of words (it was once placed like a formula line, 0.18 cell low)."""
    h = hand()
    comp = Composer(h, h.rng)
    comp.off_prose, comp.off_other = (0.0, 1e-6), (0.4, 1e-6)
    comp.slope_sd = comp.slope_mean = 0.0
    doc = parse_document("1) тоді, 2) тоді, 3) тоді, 4) тоді" + chr(10))
    pages, overflow = comp.compose(doc, [Area(2.0, 28.0, 4, 40, 4)])
    assert not overflow and pages[0].lines
    for ln in pages[0].lines:
        assert abs(ln.v - round(ln.v)) < 0.05, ln.v
    # ... and a line of symbols only is not
    pages, _ = comp.compose(parse_document("$$x = 1$$" + chr(10)), [Area(2.0, 28.0, 4, 40, 4)])
    assert abs(pages[0].lines[0].v - round(pages[0].lines[0].v) - 0.4) < 0.05


def test_new_writing_starts_below_existing_writing():
    h = hand()
    comp = Composer(h, h.rng)
    pages, _ = comp.compose(parse_document("$$x = 1$$\n"), [Area(2.0, 28.0, 4, 40, 17)])
    assert round(pages[0].lines[0].v) >= 17


def test_same_seed_same_layout_different_seed_different_layout():
    def run(seed):
        h = hand(seed)
        comp = Composer(h, h.rng)
        pages, _ = comp.compose(parse_document("$$x = 1 + y$$\n\nтоді $x = 2$\n"), [Area(2.0, 28.0, 4, 40, 4)])
        return [(round(ln.u, 4), round(ln.v, 4), [round(k.x, 2) for k in ln.box.inks]) for ln in pages[0].lines]
    assert run(7) == run(7)
    assert run(7) != run(8)


def test_an_underlined_answer_longer_than_a_line_is_broken_and_every_line_underlined():
    """What is underlined stays breakable; the stroke is drawn under each written line of it.
    (As one piece an answer with five items ran over the edge of the page.)"""
    from handwriter.compose import Composer
    from handwriter.document import parse_document
    from handwriter.layout import C
    items = " ".join(["тоді $x = 1 + 2$,"] * 9)
    doc = parse_document(chr(92) + "underline{" + items + "}" + chr(10))
    h = hand()
    comp = Composer(h, h.rng)
    area = Area(2.0, 28.0, 4, 40, 4)
    pages, overflow = comp.compose(doc, [area])
    assert not overflow and not comp.problems, comp.problems
    lines = pages[0].lines
    assert len(lines) >= 2
    for ln in lines:
        assert ln.u + ln.box.w / C <= area.right + 1.05
        bars = [k for k in ln.box.inks if k.g.label == "fracbar"]
        assert len(bars) == 1 and bars[0].g.w * bars[0].sx > 0.8 * ln.box.w  # one stroke under the whole line


def test_a_heading_is_not_left_alone_at_the_foot_of_a_page():
    h = hand(2)
    comp = Composer(h, np.random.default_rng(2))
    text = "\n\n".join(["тоді"] * 5) + "\n\n# 5\n\nтоді\n"
    pages, overflow = comp.compose(parse_document(text), [Area(2.0, 30.0, 3.0, 13.0, 3.0), Area(2.0, 30.0, 3.0, 13.0, 3.0)])
    assert not overflow
    kinds = [[ln.kind for ln in p.lines] for p in pages]
    assert kinds[0] == ["text"] * 5 and kinds[1] == ["heading", "text"]


def test_a_heading_goes_over_with_the_line_under_it():
    """Room for a heading and one line is looked for before the heading is placed - but the line
    under it may need more: a tail takes a row, a system many.  Then the heading must not stay
    behind on the last lines of the page («№6» at the foot of a page, its problem overleaf)."""
    rows = r" \\ ".join(f"{i}, & x = {i}" for i in range(4))
    for under in ("$y = \\frac{1}{\\frac{1}{2}}$", "$$y = \\begin{cases} " + rows + " \\end{cases}$$"):
        h = with_brace(2)
        comp = Composer(h, np.random.default_rng(2))
        text = "\n\n".join(["тоді"] * 5) + "\n\n# 5\n\n" + under + "\n"
        areas = [Area(2.0, 30.0, 3.0, 15.0, 3.0), Area(2.0, 30.0, 3.0, 40.0, 3.0)]
        pages, overflow = comp.compose(parse_document(text), areas)
        assert not overflow
        kinds = [[ln.kind for ln in p.lines] for p in pages]
        assert kinds[0] == ["text"] * 5, kinds
        assert kinds[1][0] == "heading" and len(kinds[1]) == 2, kinds
    # ... and a heading that is all there is on its page stays where it is
    h = with_brace(2)
    comp = Composer(h, np.random.default_rng(2))
    tall = "$$y = \\begin{cases} " + r" \\ ".join(f"{i}, & x = {i}" for i in range(9)) + " \\end{cases}$$"
    pages, overflow = comp.compose(parse_document("# 5\n\n" + tall + "\n"), [Area(2.0, 30.0, 3.0, 15.0, 3.0)] * 3)
    assert [ln.kind for ln in pages[0].lines][0] == "heading"


def test_a_sign_stands_within_the_height_of_its_neighbours():
    """A minus he wrote high is his writing and is used - but between two small symbols it is not
    left at their top edge («x⁻1» for «x - 1»), and a multiplication dot is not left at the foot
    of two digits («4.5» for «4 · 5»)."""
    from handwriter.layout import DOT_LOW, SIGN_HIGH, Atom, glyph_box, seat_signs
    from handwriter.library import Glyph

    def glyph(label: str, top: float, bottom: float, w: float = 0.5) -> Glyph:
        """Ink from ``top`` to ``bottom`` cells above the baseline."""
        a = np.zeros((int(2 * PPC), int(w * PPC)), np.float32)
        oy = int(1.5 * PPC)
        a[oy - int(top * PPC):oy - int(bottom * PPC), 4:-4] = 1.5
        return Glyph(0, label, 0, "template", "test", 0, oy, a.shape[1], int(top * PPC), max(0, -int(bottom * PPC)), a=a)

    def atom(label: str, top: float, bottom: float) -> Atom:
        box = glyph_box(glyph(label, top, bottom), label)
        return Atom(box, first=box.first, last=box.last)

    def middle(at: Atom) -> float:
        k = at.box.inks[0]
        rows = np.where((k.g.a > 0.3).any(1))[0]
        return -(k.y + 0.5 * (rows.min() + rows.max() + 1) - k.g.oy) / PPC

    high = [atom("x", 0.75, 0.0), atom("minus", 0.70, 0.56), atom("1", 0.70, 0.0)]
    seat_signs(high)
    assert middle(high[1]) <= SIGN_HIGH * 0.70 + 0.02
    usual = [atom("x", 0.75, 0.0), atom("minus", 0.46, 0.36), atom("1", 0.70, 0.0)]
    seat_signs(usual)
    assert abs(middle(usual[1]) - 0.41) < 0.02  # a sign at its usual height stays where he wrote it
    tall = [atom("k", 1.3, 0.0), atom("minus", 0.70, 0.56), atom("b", 1.2, 0.0)]
    seat_signs(tall)
    assert abs(middle(tall[1]) - 0.63) < 0.02  # between tall letters the same minus is in the middle
    dot = [atom("4", 0.9, 0.0), atom("cdot", 0.12, 0.04), atom("5", 0.9, 0.0)]
    seat_signs(dot)
    assert middle(dot[1]) >= DOT_LOW * 0.9 - 0.02



def test_a_line_with_fractions_stands_on_a_printed_line_too():
    """The words and signs of a line with fractions sit on a printed line and the bar of the
    fraction lies in the middle of the row of cells above it - not the bar on a printed line and
    the writing half a cell above its line (user, 2026-12-01).  Such a line goes a whole row
    further down when it would run into the one above."""
    text = "\n\n".join([r"$$ x = \frac{1}{2} + \frac{3}{2} $$"] * 5 + [r"тоді $y = \frac{1}{2}$ тоді", "тоді тоді",
                                                                     r"$$ y = \frac{\frac{1}{2}}{3} $$", "$$ x = 2 $$"]) + "\n"
    for seed in range(6):
        h = hand(seed)
        pages, over = Composer(h, h.rng).compose(parse_document(text), [Area(2.0, 30.0, 3, 60, 3)])
        assert not over
        lines = pages[0].lines
        assert len(lines) == 9
        for l in lines:
            assert abs(l.v - round(l.v)) < 0.3, (seed, l.src_line, l.v)  # (a line keeps a few hundredths off its printed line)
            for k in inks(l.box, "fracbar"):
                if k.hard and abs(k.y) < 0.9 * C:  # the main bar of a line (a bar inside a numerator may lie anywhere)
                    up = round(l.v) - (l.v + (k.y - k.g.asc + 0.5 * (k.g.asc + k.g.desc)) / C)  # how far above the printed line
                    assert 0.2 < up < 0.8, (seed, l.src_line, up)
        rows = [round(l.v) for l in lines]
        steps = np.diff(rows)
        assert (steps >= 2).all() and (steps <= 5).all()
        assert steps[0] >= 3  # two lines with fractions: more than the usual two rows, and a whole row more


def test_no_line_begins_with_a_dash():
    """A dash does not begin a line: it is squeezed in at the end of its line if a little room is
    left there, else it goes over together with the word before it (user, 2026-12-01)."""
    h = hand()
    h.lib.add(rect("dash", 0.8, 0.45, -0.35))
    word = 2.5  # cells: the width of «тоді» in this library
    first = lambda l: min(l.box.inks, key=lambda k: k.x).g.label
    last = lambda l: max(l.box.inks, key=lambda k: k.x).g.label
    doc = parse_document("тоді тоді тоді — тоді тоді\n")
    seen = set()
    for width in np.arange(8.0, 16.01, 0.25):
        for seed in range(3):
            hh = hand(seed)
            hh.lib.add(rect("dash", 0.8, 0.45, -0.35))
            pages, over = Composer(hh, hh.rng).compose(doc, [Area(2.0, 2.0 + float(width), 3, 40, 3)])
            lines = pages[0].lines
            assert not over and sum(len(inks(l.box, "word")) for l in lines) == 5 and sum(len(inks(l.box, "dash")) for l in lines) == 1
            assert all(first(l) != "dash" for l in lines), (width, seed)
            for i, l in enumerate(lines):
                if inks(l.box, "dash"):
                    d = inks(l.box, "dash")[0]
                    words_before = [k for k in inks(l.box, "word") if k.x < d.x]
                    assert words_before  # the word before it is on its line
                    if last(l) == "dash":
                        over_edge = (l.u + (d.x + d.g.w) / C) - (2.0 + float(width) - 0.2)
                        assert over_edge <= 0.5 + 0.5, (width, seed, over_edge)  # at most half a cell past where lines end (+ where the line begins)
                        seen.add("end" if len(words_before) == 3 else "moved")
                    else:
                        seen.add("inside")
    assert {"end", "inside"} <= seen  # both happen over these widths: squeezed in at the end; room for all
    # a paragraph may begin with a dash (speech)
    pages, _ = Composer(h, h.rng).compose(parse_document("— тоді тоді\n"), [Area(2.0, 30.0, 3, 40, 3)])
    assert first(pages[0].lines[0]) == "dash"


def test_a_tail_deep_in_a_digit_of_the_next_line_moves_that_line_down():
    """The loop of a «у» that goes a third of a cell into a digit of the line below makes another
    number of it («720» read «920»): that line stands a row further down.  Letters under a tail,
    and a tail that only touches, are left - that is how he writes."""
    def rows(tail: float, second: str) -> int:
        h = hand()
        h.lib.words["тому"].append(rect("word", 2.5, 0.7, tail, text="тому"))
        pages, over = Composer(h, h.rng).compose(parse_document(f"тому тому {second}\n"), [Area(2.0, 8.5, 3, 40, 3)])
        lines = pages[0].lines
        assert not over and len(lines) == 2 and not inks(lines[0].box, "7") and not inks(lines[0].box, "x")
        return round(lines[1].v) - round(lines[0].v)

    assert rows(1.6, "$720$") == 3  # 0.45 cell into the digits: a row more
    assert rows(1.25, "$720$") == 2  # touches their tops: left as it is
    assert rows(1.6, "$xyz$") == 2  # letters of a formula under a tail: left


def with_brace(seed: int = 0) -> Hand:
    """A hand that can write a system (a brace and rows)."""
    h = hand(seed)
    h.lib.add(rect("casesbrace", 0.4, 1.4, 0.6))
    return h


def reach(line) -> tuple[float, float]:
    """The highest and the lowest ink of a placed line, in cells down the page."""
    inks_ = line.box.inks
    return (min(line.v + (k.y - k.g.asc * k.sy) / C for k in inks_),
            max(line.v + (k.y + k.g.desc * k.sy) / C for k in inks_))


def test_a_table_of_many_rows_and_a_brace_over_many_lines_keep_clear_of_the_lines_around_them():
    """A line is moved down as far as it takes - under a table of five rows, under a brace over
    seven lines, and such a block under the line before it.  (Five rows were the most a line was
    ever moved: the last row of a table was written over, a tall brace ran into the lines above
    and below it - the user, 2026-12-05.)"""
    rows = r" \\ ".join(f"{i}, & x = {i}" for i in range(7))
    table = "\n".join("| $x$ | $1$ | $2$ |" for _ in range(5))
    text = "тоді тоді\n\n$$y = \\begin{cases} " + rows + " \\end{cases}$$\n\nтоді тоді\n\n" + table + "\n\nтоді тоді\n"
    for seed in range(4):
        h = with_brace(seed)
        pages, over = Composer(h, h.rng).compose(parse_document(text), [Area(2.0, 30.0, 3, 90, 3)])
        assert not over
        lines = pages[0].lines
        assert len(lines) == 5
        spans = [reach(ln) for ln in lines]
        for i, ((t0, b0), (t1, b1)) in enumerate(zip(spans, spans[1:])):
            assert t1 > b0, f"seed {seed}: line {i + 1} begins {b0 - t1:.2f} cells inside the one above"


def test_no_line_is_written_beside_the_rows_of_a_system_or_of_a_table():
    """Two lines are kept apart column by column - letters may interleave.  The rows of a system
    or of a table are one thing, though: a short line whose columns are free (a heading in the
    middle of the page) was written next to the last rows of a system - «№5» beside the brace of
    F(x), the user's pack 11 - and a system under a short line could rise beside that line."""
    rows = r" \\ ".join(f"{i}, & x = {i}" for i in range(7))
    system = "$$y = \\begin{cases} " + rows + " \\end{cases}$$"
    table = "\n".join("| $x$ | $1$ |" for _ in range(4))
    for block in (system, table):
        text = "тоді тоді\n\n" + block + "\n\n# тоді\n\n" + block + "\n"
        for seed in range(4):
            h = with_brace(seed)
            pages, over = Composer(h, h.rng).compose(parse_document(text), [Area(2.0, 30.0, 3, 90, 3)])
            assert not over
            first, heading, second = pages[0].lines[1:4]
            assert heading.kind == "heading"
            assert heading.u > first.u + first.box.w / C, "the heading of this test must stand right of the block"
            low = reach(first)[1]
            assert heading.v > low and reach(heading)[0] > low - 0.35, f"seed {seed}: the heading stands beside the block above it"
            assert reach(second)[0] >= heading.v, f"seed {seed}: the block rises beside the heading above it"


def test_the_first_row_of_a_system_keeps_its_distance_from_the_line_above():
    """A system rises over its own line by half its height; its first row is a line of writing
    under the line above, not a numerator under it: it keeps ``compose.UNDER`` of paper under
    that line's baseline.  (A fifth of a cell under the ink above was all that was asked: «№3»
    sat on the first row of the system of its problem.)"""
    from handwriter.compose import UNDER
    rows = r"0, & x = 0 \\ \frac{1}{4}, & x = 1 \\ \frac{1}{2}, & x = 2 \\ 1, & x = 3"
    text = "тоді тоді\n\n# тоді\n\n$$y = \\begin{cases} " + rows + " \\end{cases}$$\n"
    for seed in range(6):
        h = with_brace(seed)
        pages, over = Composer(h, h.rng).compose(parse_document(text), [Area(2.0, 30.0, 3, 90, 3)])
        heading, system = pages[0].lines[1:3]
        assert heading.kind == "heading"
        gap = reach(system)[0] - heading.v
        assert gap >= UNDER - 1e-6, f"seed {seed}: the system begins {gap:.2f} cells under the heading"


def test_a_table_or_a_system_at_the_foot_of_a_page_goes_to_the_next_page_whole():
    """The tail of a letter may hang under the last line of a page; the rows of a table must all
    be on the paper."""
    table = "\n".join("| $x$ | $1$ | $2$ |" for _ in range(5))
    text = "тоді\n\nтоді\n\n" + table + "\n"
    h = hand()
    pages, over = Composer(h, h.rng).compose(parse_document(text), [Area(2.0, 30.0, 3, 13, 3), Area(2.0, 30.0, 3, 40, 3)])
    assert not over and len(pages) == 2
    assert len(pages[0].lines) == 2 and len(pages[1].lines) == 1  # the table did not fit under the two lines
    low = reach(pages[1].lines[0])[1]
    assert low <= 40 + 1.0


def test_rows_with_fractions_stand_clear_of_each_other_in_a_system_and_in_a_table():
    """Rows of numbers and letters stand two cells apart, as they did; a row with a fraction is
    as much lower as its fraction needs (in a system), in a table the rule lies between the
    fractions, not through them."""
    def halves(box):
        """Per fraction, from the top: (lowest ink of its denominator, highest ink of its numerator)."""
        out = []
        for bar in sorted(inks(box, "fracbar"), key=lambda k: k.y):
            if bar.g.w * bar.sx > 2.0 * C:
                continue  # (a rule of a table)
            mine = [k for k in box.inks if k.g.label.isdigit() and bar.x - 0.3 * C <= k.x <= bar.x + bar.g.w * bar.sx
                    and abs(k.y - bar.y) < 1.2 * C]  # (the digits of this bar, not of the rows above and below)
            num = [k for k in mine if k.y < bar.y - 0.2 * C]
            den = [k for k in mine if k.y > bar.y + 0.2 * C]
            if num and den:
                out.append((max(k.y + k.g.desc * k.sy for k in den), min(k.y - k.g.asc * k.sy for k in num)))
        return out

    src = r"y = \begin{cases} \frac{1}{2}, & x = 1 \\ \frac{3}{2}, & x = 2 \\ \frac{5}{2}, & x = 3 \end{cases}"
    box = row_box(with_brace(), parse_math(src)[0].items, 0)
    fr = halves(box)
    assert len(fr) == 3
    for (low, _), (_, high) in zip(fr, fr[1:]):
        assert high - low >= 0.1 * C, "the numerator of a row stands in the denominator of the row above"
    # ... and rows without anything tall are where they were: two cells apart
    plain = row_box(with_brace(), parse_math(r"\begin{cases} x = 1 \\ y = 2 \\ x = 3 \end{cases}")[0].items, 0)
    ys = sorted(k.y for k in inks(plain, "eq"))
    assert [round((b - a) / C, 3) for a, b in zip(ys, ys[1:])] == [2.0, 2.0]

    h = hand()
    doc = parse_document("| $x$ | $\\frac{1}{2}$ |\n| $y$ | $\\frac{3}{2}$ |\n| $z$ | $\\frac{5}{2}$ |\n")
    tb = Composer(h, h.rng).table_box(doc.blocks[0])
    fr = halves(tb)
    assert len(fr) == 3
    rules = sorted((k for k in inks(tb, "fracbar") if k.g.w * k.sx > 2.0 * C), key=lambda k: k.y)
    assert len(rules) == 2
    for (low, _), (_, high), rule in zip(fr, fr[1:], rules):
        top, bot = rule.y - rule.g.asc * rule.sy, rule.y + rule.g.desc * rule.sy
        assert low < top and bot < high, "a rule of the table goes through a fraction"

