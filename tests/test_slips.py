"""Slips of the pen (``handwriter/slips.py``): extra ink only, never a change of the text; off unless asked for."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from handwriter.compose import Area, Composer
from handwriter.document import parse_document
from handwriter.ink import PPC
from handwriter.layout import row_atoms
from handwriter.mathparse import parse_math
from handwriter.slips import RATES, Rates, Slips, retraced
from handwriter.wordcut import XH

from test_layout import hand, rect

C = float(PPC)
NEVER = 1e12
ALWAYS = 1e-9  # (a rate of one in none: at every opportunity)


class FakeWords:
    """Stands in for ``wordsynth.WordSynth``: any run of letters can be written."""

    def __init__(self):
        self.asked: list[str] = []

    def make(self, word: str, avoid=None):
        self.asked.append(word)
        return rect("word", 0.6 * len(word), 0.7, 0.2, text=word), []


def writer(seed: int = 0):
    h = hand(seed)
    h.words = FakeWords()
    return h


def labels(atoms) -> list[str]:
    return [k.g.text or k.g.label for at in atoms for k in at.box.inks]


def struck(at) -> bool:
    return any(k.g.label == "strike" for k in at.box.inks)


def text_atoms(h, text: str):
    return Composer(h, h.rng).text_atoms(parse_document(text + "\n").blocks[0].lines[0].segs)


def test_slips_are_off_unless_asked_for():
    from handwriter import cli, pipeline
    assert inspect.signature(pipeline.render).parameters["slips"].default == "off"
    h = hand()
    assert Composer(h, h.rng).slips is None
    with pytest.raises(ValueError):
        pipeline.render(parse_document("x\n"), [], h.lib, None, seed=1, slips="many")
    with pytest.raises(SystemExit):
        cli.main(["render", "x.txt", "--page", "p.jpg", "--slips", "lots"])


def test_a_false_start_is_extra_ink_and_the_word_follows_whole():
    h = writer()
    atoms = text_atoms(h, "тоді тоді тоді тоді")
    before = [at.box.inks[0].g for at in atoms]
    s = Slips("more", 7, h, Rates(ALWAYS, NEVER, NEVER, NEVER))
    out = s.apply(atoms, 3)
    assert len(out) == 8 and s.struck == 4 and len(s.done) == 4
    for k in range(4):
        extra, word = out[2 * k], out[2 * k + 1]
        assert struck(extra) and not struck(word)
        assert word.box.inks[0].g is before[k]  # the very ink that would have been written without the slip
        begun = extra.box.inks[0].g.text
        assert begun and len(begun) <= 4 and set(begun) <= set("тоді")
        assert extra.brk == "space" and word.gap >= 0.45 * C  # a word of its own, at a word's distance
        # the stroke lies on what was begun: it covers its width and passes through its letters
        w, st = extra.box.inks[0], extra.box.inks[-1]
        assert st.x <= w.x + 0.1 * C and st.x + st.g.w >= w.x + w.g.w - 0.1 * C
        assert -0.95 * XH < st.y - st.g.asc and st.y + st.g.desc < 0.0  # inside the small letters
    assert all("struck out in front of «тоді»" in d and d.startswith("line 3:") for d in s.done)
    assert h.words.asked == [at.box.inks[0].g.text for at in out[::2]]


def test_a_wrong_number_is_struck_out_in_front_of_the_right_one_and_signs_are_never_struck():
    h = writer()
    for seed in range(12):
        atoms = row_atoms(h, parse_math("x = 12 + 34 - 5")[0].items, 0, flatten=True, mark_breaks=True)
        want = labels(atoms)
        s = Slips("more", seed, h, Rates(NEVER, ALWAYS, NEVER, NEVER))
        out = s.apply(atoms, 9)
        assert s.struck == 3
        assert labels([at for at in out if not struck(at)]) == want  # the formula itself: every symbol, in order
        for i, at in enumerate(out):
            if not struck(at):
                continue
            wrong = [k.g.label for k in at.box.inks if k.g.label != "strike"]
            assert wrong and all(d.isdigit() and d != "0" for d in wrong)
            right = []
            for nxt in out[i + 1:]:
                if not nxt.first[0].isdigit():
                    break
                right.append(nxt.first[0])
            assert wrong != right[: len(wrong)]
            # the right number begins clear of the struck one: the room is part of the struck piece
            assert at.box.w - max(k.x + k.g.w for k in at.box.inks) >= 0.29 * C and out[i + 1].gap >= 0.0
            assert at.brk is None


def test_the_number_a_line_begins_with_is_left_alone():
    h = writer()
    atoms = row_atoms(h, parse_math("12 + 3")[0].items, 0, flatten=True, mark_breaks=True)
    out = Slips("more", 1, h, Rates(NEVER, ALWAYS, NEVER, NEVER)).apply(atoms, 1)
    assert not struck(out[0]) and not struck(out[1]) and sum(struck(at) for at in out) == 1


def test_going_over_adds_ink_where_the_pen_went_again_and_nowhere_else():
    rng = np.random.default_rng(3)
    a = np.zeros((120, 200), np.float32)
    a[40:49, 20:180] = 1.4
    a[20:100, 60:69] = 1.4
    b = retraced(a, rng)
    assert (b >= a - 1e-6).all() and b.sum() > 1.15 * a.sum() and b.max() <= 1.18 * 1.4 + 1e-3
    far = np.ones_like(a, bool)
    far[30:59, 10:190] = False
    far[10:110, 50:79] = False
    assert not (b[far] > 0.05).any()  # the second pass stays on the first
    mask = np.zeros_like(a)
    mask[:, :100] = 1.0
    c = retraced(a, np.random.default_rng(3), mask)
    assert np.array_equal(c[:, 110:], a[:, 110:]) and c[:, :100].sum() > 1.1 * a[:, :100].sum()


def test_words_and_symbols_gone_over_keep_their_place_and_their_text():
    h = writer()
    atoms = text_atoms(h, "тоді $x = 2$ тоді")
    want = labels(atoms)
    boxes = [(at.box.w, at.box.asc, at.box.desc, at.gap) for at in atoms]
    ink_before = [float(np.maximum(k.g.a, 0).sum()) for at in atoms for k in at.box.inks]
    s = Slips("more", 5, h, Rates(NEVER, NEVER, ALWAYS, ALWAYS))
    out = s.apply(atoms, 2)
    assert len(out) == len(atoms) and labels(out) == want
    assert [(at.box.w, at.box.asc, at.box.desc, at.gap) for at in out] == boxes
    ink_after = [float(np.maximum(k.g.a, 0).sum()) for at in out for k in at.box.inks]
    by_label = dict(zip(want, zip(ink_before, ink_after)))
    assert by_label["x"][1] > 1.1 * by_label["x"][0] and by_label["2"][1] > 1.1 * by_label["2"][0]
    assert by_label["eq"][1] == by_label["eq"][0]  # a sign gone over is a broader sign: left alone
    assert s.gone_over == 4 and s.struck == 0


def test_the_seed_reproduces_the_slips_and_more_is_more():
    def run(level: str, seed: int):
        h = writer(seed)
        s = Slips(level, seed, h)
        for line in range(240):
            s.apply(text_atoms(h, "тоді тоді тоді $x = 12 + 34$ тоді тоді тоді"), line)
        return s
    a, b, c = run("few", 4), run("few", 4), run("few", 5)
    assert a.done == b.done and a.done != c.done
    more = run("more", 4)
    assert more.struck > 2 * a.struck > 0 and more.gone_over > 1.7 * a.gone_over > 0
    # 240 lines hold 1440 words, 480 numbers, 1200 letters and digits: the counts follow the rates
    for level, s in (("few", a), ("more", more)):
        r = RATES[level]
        expect = 1440 / r.false_start + 480 / r.struck_number
        assert 0.7 * expect < s.struck < 1.4 * expect, (level, s.struck, expect)
        expect = 1440 / r.retraced_word + 1200 / r.retraced_symbol
        assert 0.7 * expect < s.gone_over < 1.4 * expect, (level, s.gone_over, expect)


def test_a_page_with_slips_holds_every_line_of_the_text():
    """Through ``compose``: the same document with and without slips - what is not struck is the same writing."""
    doc = parse_document("тоді тоді тоді тоді тоді тоді\n\n$$ x = 12 + 34 - 5 $$\n\nтоді $y = 2$ тоді\n")
    area = [Area(2.0, 26.0, 3, 50, 3)]
    h0 = writer(1)
    plain, _ = Composer(h0, h0.rng).compose(doc, area)
    h1 = writer(1)
    comp = Composer(h1, h1.rng)
    comp.slips = Slips("more", 1, h1, Rates(2.0, 2.0, 3.0, 3.0))
    marked, over = comp.compose(doc, area)
    assert not over and comp.slips.struck >= 3
    clean = lambda pages: [k.g.text or k.g.label for p in pages for l in p.lines for k in l.box.inks]
    strikes = sum(lab == "strike" for lab in clean(marked))
    assert strikes == comp.slips.struck
    want = clean(plain)
    got = [lab for lab in clean(marked) if lab != "strike"]
    # what was added in front of words and numbers is extra; taking it out leaves the text
    extra = len(got) - len(want)
    assert extra >= comp.slips.struck
    it = iter(got)
    assert all(any(lab == g for g in it) for lab in want)  # the text is a subsequence, in order


def test_a_stroke_through_a_digit_goes_across_it_and_nothing_is_put_under_a_cross():
    """A steep stroke through a «7» lay along its stem and the struck digit read as a fat «1»
    («171·15» for «171 · 5»): the stroke is drawn at about 45 degrees, and no 1, 4, 7 or 0 is put
    under it alone.  A cross of two strokes hides what is under it and reads as «×» or «х»: no
    digit and no single letter is put under one."""
    from handwriter.layout import glyph_box
    h = writer()
    s = Slips("more", 2, h, Rates(ALWAYS, ALWAYS, NEVER, NEVER))
    for _ in range(30):
        st = s.strike(glyph_box(rect("5", 0.5, 0.85), "5"), "slash").inks[-1].g
        assert st.w >= 0.6 * (st.asc + st.desc), (st.w, st.asc + st.desc)
        assert st.asc >= 0.95 * C and st.desc >= 0.08 * C  # reaches well above and below the digit
    kinds = []
    plain = s.strike
    s.strike = lambda box, how: (kinds.append((box.first[0], how)), plain(box, how))[1]
    for seed in range(40):
        s.rng = np.random.default_rng(seed)
        s.apply(row_atoms(h, parse_math("x = 2 + 3")[0].items, 0, flatten=True, mark_breaks=True), 1)
        s.apply(text_atoms(h, "тоді тоді"), 2)
    alone = {d for d, how in kinds if d.isdigit()}
    assert alone and alone <= set("358")
    assert {how for d, how in kinds if d.isdigit()} == {"slash"}
    assert {how for d, how in kinds if d == "word"} == {"line"}
    assert all(len(w) >= 2 for w in h.words.asked)


def test_a_crossing_keeps_clear_of_what_stands_before_and_after_it():
    """The stroke of a crossing reaches past what it strikes; the room in front of the struck piece
    and behind it is measured from the stroke (a stroke that begins on the «≈» before a struck
    digit makes another sign of it)."""
    from handwriter.layout import assemble
    h = writer()
    for seed in range(15):
        atoms = row_atoms(h, parse_math("x = 2 + 34")[0].items, 0, flatten=True, mark_breaks=True)
        out = Slips("more", seed, h, Rates(NEVER, ALWAYS, NEVER, NEVER)).apply(atoms, 1)
        for at in out:
            if struck(at):
                assert min(k.x for k in at.box.inks) >= 0.0
                assert max(k.x + k.g.w for k in at.box.inks) <= at.box.w + 1e-6
                assert at.gap > 0.1 * C and min(k.x for k in at.box.inks) >= 0.05 * C
        line = assemble(h, out)
        strikes = [k for k in line.inks if k.g.label == "strike"]
        signs = [k for k in line.inks if k.g.label in ("eq", "plus")]
        assert len(strikes) == 2 and len(signs) == 2
        for st in strikes:
            for sg in signs:
                assert st.x >= sg.x + sg.g.w + 0.05 * C or st.x + st.g.w <= sg.x - 0.05 * C


def test_a_word_is_struck_through_its_letters_however_small_they_are():
    """Some of his words have letters half as high as others.  The stroke goes through the middle
    of the letters as they are: along their tops it is an overline or the bar of a «т»."""
    from handwriter.layout import glyph_box
    h = writer()
    s = Slips("more", 3, h, Rates(NEVER, NEVER, NEVER, NEVER))
    for height in (0.3, 0.45, 0.62):  # cells: small letters, his usual ones
        for seed in range(25):
            s.rng = np.random.default_rng(seed)
            box = s.strike(glyph_box(rect("word", 2.0, height, 0.0, text="слово"), "word", "word"), "line")
            body = height * C
            for st in box.inks[1:]:
                a = st.g.a > 0.3
                cols = np.where(a.any(0))[0]
                for c in (cols[8], cols[len(cols) // 2], cols[-9]):  # near its ends and in the middle
                    rows = np.where(a[:, c])[0]
                    mid = st.g.oy - 0.5 * (rows.min() + rows.max())  # above the baseline
                    assert 0.1 * body < mid < 0.9 * body, (height, seed, mid / body)

