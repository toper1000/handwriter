"""Rules of the word assembly that can be tested on drawn strokes (no library needed)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from handwriter.wordsynth import XH, Boundary, Source, WordSynth


def test_the_stroke_in_front_of_a_word_is_followed_past_a_ragged_cut():
    """A piece cut out of the middle of a word begins a word: the stroke that came from its old
    neighbour goes, up to where the letter's body stands beside it.  Two pixels of the stroke's rim
    standing apart at the cut are not that body («ці» from «точці» kept the whole stroke)."""
    img = np.zeros((200, 160), np.float32)
    for x in range(10, 70):  # the stroke: rises from the line
        y = 150 - (x - 10)
        img[y - 7:y + 7, x] = 1.6
    img[128:131, 11:14] = 0.8  # the ragged edge: a sliver above the stroke, right at the cut
    img[60:150, 70:84] = 1.6  # the stem of the letter ...
    img[60:74, 60:70] = 1.6  # ... and its head, beside the stroke from column 60 on
    s = SimpleNamespace(base_at=lambda x: 150.0, pen=14.0)
    lb = Boundary("join", 10, 150, 6, 70)
    assert WordSynth._lead_end(img, s, lb) == 60.0
    img[:, 60:] = 0.0  # no body within the trace: the stroke is one to its end
    assert WordSynth._lead_end(img, s, lb) == 70.0


def source(body: np.ndarray, edges: list[int], dark: list[float]) -> SimpleNamespace:
    return SimpleNamespace(body=body, ink=body > 0.3, dark=dark, edges=edges, pen=14.0, base_at=lambda x: 150.0)


def test_a_letter_that_runs_out_in_a_hairline_is_known():
    """«літері»: the «е» of «інтеграл» ends in a thread a third as wide and as dark as his strokes,
    with holes - between two dark letters of an assembled word it read as "not connected"."""
    body = np.zeros((200, 300), np.float32)
    body[100:150, 20:34] = 1.75  # a letter
    body[136:150, 34:120] = 1.75  # ... and its way out, a stroke of the pen
    for x in range(120, 180):  # then the pen hardly touches the paper
        body[146:149, x] = 0.6
    body[:, 150:154] = 0.0  # (a hole in it)
    s = source(body, [20, 185, 290], [1.75, 1.75])
    tail = Source._hairline(s, 1, 180)
    assert tail is not None and abs(tail[0] - 120) <= 1 and tail[1] <= 146 and tail[2] >= 149
    # a letter that ends in a real stroke has none
    firm = np.zeros((200, 300), np.float32)
    firm[100:150, 20:34] = 1.75
    firm[136:150, 34:180] = 1.75
    assert Source._hairline(source(firm, [20, 185, 290], [1.75, 1.75]), 1, 180) is None
    # ... nor has one whose thread is only a few pixels long
    short = firm.copy()
    short[:, 170:] = 0.0
    short[146:149, 170:180] = 0.6
    assert Source._hairline(source(short, [20, 185, 290], [1.75, 1.75]), 1, 180) is None
    assert XH > 40


# ---- 2026-12-02: the bar of a в, ь, б; a bit of ink behind a word; a stroke that ends beside the letter before it

def _stroke(img: np.ndarray, a: tuple[float, float], b: tuple[float, float], w: int = 12, ink: float = 1.6,
            hollow: bool = False) -> None:
    """A pen stroke from a to b ((x, y) in px): ``w`` px wide; ``hollow``: only its two rails."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    for t in np.linspace(0.0, 1.0, n):
        x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        x0, y0 = int(round(x - w / 2)), int(round(y - w / 2))
        img[y0:y0 + w, x0:x0 + w] = np.maximum(img[y0:y0 + w, x0:x0 + w], ink)
    if hollow:  # the middle of the stroke is paper (a ballpoint that rides on its rim)
        for t in np.linspace(0.08, 0.92, n):
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            img[int(round(y - 2)):int(round(y + 2)), int(round(x - 2)):int(round(x + 2))] = 0.0


def _bowl_letter(bar: str = "", hollow: bool = False) -> tuple[np.ndarray, SimpleNamespace, SimpleNamespace]:
    """A «в» drawn with strokes (line at y = 200): stem, bowl on the line, and the stroke by which it
    leaves the bowl towards the top of the next letter: "" none, "bar" rising slowly, "up" nearly upright."""
    img = np.zeros((300, 260), np.float32)
    _stroke(img, (40, 60), (40, 200))  # the stem, 1.75 x-heights tall
    _stroke(img, (40, 150), (80, 150))  # the bowl: top,
    _stroke(img, (80, 150), (80, 200))  # right side,
    _stroke(img, (40, 200), (80, 200))  # bottom
    cut = 110
    if bar == "bar":
        _stroke(img, (84, 172), (150, 128), hollow=hollow)  # leaves the bowl at a third of a letter, ends 0.9 up
        cut = 148
    elif bar == "up":
        _stroke(img, (92, 198), (120, 90), hollow=hollow)  # from the foot of the bowl to the top of a «к»: 1.4 x-heights up
        cut = 122
    s = SimpleNamespace(chars=list("вн"), edges=[30, cut, 250], pen=12.0, base_at=lambda x: 200.0)
    rb = Boundary("join" if bar == "bar" else "lift", cut, 130 if bar == "bar" else 150, cut - 3, cut + 1)
    return img, s, SimpleNamespace(k0=0, k1=1, src=s, right=rb)


def _behind(img: np.ndarray, foot: int) -> int:
    """Ink behind the foot of the letter, between 0.4 and 1.6 x-heights over the line (px)."""
    return int((img[int(200 - 1.6 * XH):int(200 - 0.4 * XH), foot + 8:] > 0.3).sum())


def test_the_bar_of_a_bowl_letter_is_taken_back_to_its_bowl():
    """A «в» that ran on to the top of the next letter of its word carries a bar; his words end
    with the bowl («телевізорів» with a line behind it - the user).  The stroke is followed from its
    tip, also when it is hollow or nearly upright, and nothing of the letter goes with it."""
    for kind in ("bar", "up"):
        for hollow in (False, True):
            img, s, u = _bowl_letter(kind, hollow)
            letter = img.copy()
            assert _behind(img, 86) > 300
            foot = WordSynth._cut_bar(img, s, u)
            assert foot is not None and 80 <= foot <= 112, (kind, hollow, foot)  # (the first bit of an upstroke that began on the line stays at the foot)
            assert _behind(img, 86) < 40, (kind, hollow, _behind(img, 86))
            # stem and bowl untouched; of the side of the bowl that the stroke leaves (columns 74-85)
            # no more than the soft end of the cut: its outer edge paler, nothing gone
            assert np.array_equal(img[:, :80], letter[:, :80]), (kind, hollow)
            assert (img[:, 80:84] > 0.3).sum() == (letter[:, 80:84] > 0.3).sum(), (kind, hollow)
            assert WordSynth._parts(img) == 1
    # a letter without a bar stays as it is
    img, s, u = _bowl_letter("")
    before = img.copy()
    assert WordSynth._cut_bar(img, s, u) is None and np.array_equal(img, before)
    # ... and a bar that ends no higher than the next letter begins is kept (it leads to that letter)
    img, s, u = _bowl_letter("bar")
    before = img.copy()
    assert WordSynth._cut_bar(img, s, u, over=1.2 * XH) is None and np.array_equal(img, before)
    assert WordSynth._cut_bar(img, s, u, over=0.5 * XH) is not None
    # only в, ь, б: the same strokes as an «о» are no bar
    img, s, u = _bowl_letter("bar")
    s.chars[0] = "о"
    assert WordSynth._cut_bar(img, s, u) is None


def test_a_bit_of_ink_behind_a_word_is_no_full_stop():
    """What the cut leaves of the stroke that began the next letter of the written word stands low
    behind the last letter: «перевищує.» - the user read a sentence end.  It goes; a dot over a
    letter and the letter itself stay.  ``_specks`` counts what is left of that kind in a word."""
    img, s, u = _bowl_letter("")
    img[40:52, 30:42] = 1.6  # a dot high over the letter
    letter = img.copy()
    img[196:208, 104:116] = 1.6  # the bit behind it, on the line
    assert WordSynth._specks(img, 200.0) == 1
    WordSynth._drop_end_specks(img, s, u)
    assert np.array_equal(img, letter) and WordSynth._specks(img, 200.0) == 0
    # not a bit: pale ink, ink a hair's breadth from the letter, a mark above the letters
    pale = letter.copy()
    pale[196:208, 104:116] = 0.4
    near = letter.copy()
    near[196:208, 90:102] = 1.6
    assert WordSynth._specks(pale, 200.0) == 0 and WordSynth._specks(near, 200.0) == 0 and WordSynth._specks(letter, 200.0) == 0
    # The same bit joined to the letter by a pale trace of ink (the pen hardly left the paper): one
    # piece of ink, and still a full stop to the reader.  It is the first stroke of the hook of
    # an л, м, я that followed in the written word («перевищує.» once more, with the «є» of
    # «застосовуємо» - a proofreader): after such a letter firm ink that stands apart goes too.
    joined = letter.copy()
    joined[196:208, 104:116] = 1.6
    joined[200:204, 84:106] = 0.2  # the trace
    for nxt, gone in (("м", True), ("н", False)):
        img = joined.copy()
        s.chars[1] = nxt
        WordSynth._drop_end_specks(img, s, u)
        assert (img[196:208, 104:116] > 0.5).any() != gone, nxt
        assert np.array_equal(img[:, :84], letter[:, :84])  # (the letter itself is never touched)


def test_a_stroke_that_ends_beside_the_ink_before_it_is_bent_to_it_or_dropped():
    """Two pieces that a stroke joins meet in both directions: a stroke that ends a little above or
    below the ink before it is bent there; one that ends far from it leads nowhere («С п...»: the
    connection line of the «п» in the air over the lip of the «С» - the user)."""
    up_h = 200
    before = np.zeros((300, 400), bool)
    before[188:200, 60:100] = True  # the lip of the letter before: ends at column 100, on the line

    def piece(rise: int, slope: float = 0.5) -> dict:
        img = np.zeros((300, 200), np.float32)
        _stroke(img, (10, 194 - rise), (70, 194 - rise - 60 * slope), w=10)  # the stroke the piece begins with
        _stroke(img, (70, 120), (70, 200))  # ... into the stem of its letter
        return dict(img=img, c0=5, c1=80, base=200.0, zl=5, u=None)

    x_off = 101 - 5  # set right beside the lip
    res = WordSynth._meet(before, piece(0), x_off, up_h, 12.0)
    assert res is None  # at the height of the lip: they touch
    res = WordSynth._meet(before, piece(14), x_off, up_h, 12.0)
    assert res is not None and res[0] == "bend" and 9 <= res[1] <= 19 and res[3] >= 20, res
    res = WordSynth._meet(before, piece(30, slope=1.6), x_off, up_h, 12.0)  # a steep stroke, far above the lip
    assert res is not None and res[0] == "drop", res
    assert WordSynth._meet(np.zeros_like(before), piece(14), x_off, up_h, 12.0) is None  # nothing near


def test_a_pale_breve_is_known():
    """The mark over an «й» is a stroke like any other; one written in passing is a pale smear
    («його» with the «й» of «ймовірності», page W4: "a bit blurry" - the user)."""
    up = np.zeros((200, 120), np.float32)
    up[80:150, 20:34] = 1.7
    up[80:150, 60:74] = 1.7
    marks = np.zeros(up.shape, np.int32)
    for level, want in ((1.9, 1.1), (0.5, 0.3)):
        up[40:50, 25:70] = level
        marks[40:50, 25:70] = 7
        s = SimpleNamespace(up=up, marks=marks, mark_owner={7: 0}, dark=[1.7])
        pale, where = Source.breve(s, 0)
        assert abs(pale - want) < 0.05 and where is not None and where.sum() == 450
    assert Source.breve(SimpleNamespace(up=up, marks=marks, mark_owner={}, dark=[1.7]), 0) == (1.0, None)


def test_the_word_audit_names_what_a_reader_sees():
    """``tools.word_audit.defects``: from what ``assemble`` notes about a word (``meta``)."""
    from tools.word_audit import defects
    word = lambda **meta: SimpleNamespace(meta=meta)  # noqa: E731
    assert defects(word(seams=["join", "gap"], air=[0.0, 30.0])) == []  # (a gap is a lifted pen: air is meant)
    assert defects(word(specks=2)) == ["speck x2"]
    assert defects(word(end_bar=0.5 * XH)) == ["bar 40 px"] and defects(word(end_bar=0.2 * XH)) == []
    assert defects(word(seams=["join", "touch", "lead"], air=[4.0, 0.0, 3.0])) == ["apart join 4 px", "apart lead 3 px"]
