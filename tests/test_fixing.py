"""What a user corrects in a library (``handwriter/fixing.py``): recorded in the library's own
files, in the format the author's corrections have, without disturbing what stands there."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from handwriter import fixing, libraries, making, places, review
import inkpage


@pytest.fixture()
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    yield libraries.create("Test")
    places.use(None)


def test_a_glyph_is_excluded_and_taken_back(place):
    f = place.harvest / "exclude.txt"
    f.write_text("# glyphs not to be used\nA1/L2/3   # a blot\n", encoding="utf-8")
    assert fixing.excluded(place) == {"A1/L2/3"}
    assert fixing.exclude(place, "W3/L2/3", "reads as another letter") and not fixing.exclude(place, "W3/L2/3")
    assert fixing.excluded(place) == {"A1/L2/3", "W3/L2/3"}
    text = f.read_text(encoding="utf-8")
    assert text.startswith("# glyphs not to be used\nA1/L2/3   # a blot\n") and "reads as another letter" in text
    # the build reads it the way it always did
    from handwriter.build import _load_excluded
    with_place = places.use(place)
    assert _load_excluded() == {"A1/L2/3", "W3/L2/3"} and with_place is place
    assert fixing.include(place, "W3/L2/3") and not fixing.include(place, "W3/L2/3")
    assert fixing.excluded(place) == {"A1/L2/3"} and "# a blot" in f.read_text(encoding="utf-8")


def test_letters_of_a_word_are_struck_off_and_the_renderer_sees_it_at_once(place):
    from handwriter import wordsynth
    f = place.harvest / "badletters.txt"
    f.write_text("W1/L8/1: 6-7   # tied by hand\n", encoding="utf-8")
    places.use(place)
    assert wordsynth._bad_letters() == {} and wordsynth._tied_letters() == {"W1/L8/1": {7}}
    fixing.strike(place, "W3/L7/2", [1, 2], "an a like an o")
    fixing.strike(place, "W3/L7/2", [2, 4])
    assert fixing.struck(place, "W3/L7/2") == {1, 2, 4}
    assert wordsynth._bad_letters() == {"W3/L7/2": {1, 2, 4}}  # no restart needed
    fixing.unstrike(place, "W3/L7/2", [2])
    assert fixing.struck(place, "W3/L7/2") == {1, 4} and wordsynth._bad_letters() == {"W3/L7/2": {1, 4}}
    fixing.unstrike(place, "W3/L7/2", [1, 4])
    assert fixing.struck(place, "W3/L7/2") == set() and wordsynth._tied_letters() == {"W1/L8/1": {7}}
    assert f.read_text(encoding="utf-8").startswith("W1/L8/1: 6-7   # tied by hand\n")


def test_cuts_of_a_word_are_set_and_taken_back(place):
    from handwriter.wordcut import load_overrides
    places.use(place)
    fixing.set_cuts(place, "W1/L1/0", [110, 225, 316], "Задача")
    fixing.set_cuts(place, "W2/L9/1", [-1])
    assert load_overrides() == {"W1/L1/0": [110, 225, 316], "W2/L9/1": [-1]} == fixing.cuts_by_hand(place)
    fixing.set_cuts(place, "W1/L1/0", [100, 220, 316])
    fixing.set_cuts(place, "W2/L9/1", None)
    assert load_overrides() == {"W1/L1/0": [100, 220, 316]}


def test_erased_ink_is_kept_as_a_mask_and_applied_to_a_built_library(place):
    a = np.full((20, 30), 1.5, np.float32)
    g = SimpleNamespace(origin="A1/L2/3", a=a.copy())
    other = SimpleNamespace(origin="A1/L2/4", a=a.copy())
    mask = np.zeros(a.shape, bool)
    mask[:5, :10] = True
    fixing.erase(place, g.origin, mask)
    assert np.array_equal(fixing.erased(place, g.origin), mask) and fixing.erased(place, other.origin) is None
    lib = SimpleNamespace(glyphs=[g, other])
    assert fixing.apply_edits(lib, place) == []
    assert (g.a[mask] == 0).all() and (g.a[~mask] == 1.5).all() and np.array_equal(other.a, a)
    # the glyph was cropped differently since: the edit is not applied, and said so
    g2 = SimpleNamespace(origin="A1/L2/3", a=np.ones((21, 30), np.float32))
    assert fixing.apply_edits(SimpleNamespace(glyphs=[g2]), place) == ["A1/L2/3"] and (g2.a == 1).all()
    fixing.erase(place, g.origin, np.zeros(a.shape, bool))
    assert fixing.erased(place, g.origin) is None


def test_ink_is_moved_between_the_symbols_of_a_row(place):
    f = place.harvest / "A1.txt"
    f.write_text("# A1\nL1: $0@3$   $1@4$   $2@5+6$\nL2: $" + chr(92) + "frac@9{a@7}{b@-}$   $x@10$\nJ: 1 2 11\n", encoding="utf-8")
    got = fixing.entries(place, "A1", 1)
    assert [(e.what, e.ids) for e in got] == [("0", [3]), ("1", [4]), ("2", [5, 6])]
    assert [e.ids for e in fixing.entries(place, "A1", 2)] == [[9], [7], [], [10]]
    fixing.assign(place, "A1", 1, 1, [4, 5])  # piece 5 belongs to the «1», not the «2»
    assert [e.ids for e in fixing.entries(place, "A1", 1)] == [[3], [4, 5], [6]]
    fixing.assign(place, "A1", 2, 2, [11])  # the «b» is the piece that was taken for junk
    assert [e.ids for e in fixing.entries(place, "A1", 2)] == [[9], [7], [11], [10]]
    assert fixing.junk_of(place, "A1") == {1, 2}
    fixing.assign(place, "A1", 1, 2, [])  # nothing of the «2» is usable
    assert "$2@-$" in f.read_text(encoding="utf-8")
    fixing.junk(place, "A1", [6])
    assert fixing.junk_of(place, "A1") == {1, 2, 6}
    fixing.junk(place, "A1", [1, 2, 6], on=False)
    assert fixing.junk_of(place, "A1") == set() and "J:" not in f.read_text(encoding="utf-8")
    # the alignment reader of the build takes the file as it now is
    from handwriter.harvest import load_alignment
    al = load_alignment(f)
    assert not al.errors and [leaf.comps for leaf in al.lines[0].leaves] == [[3], [4, 5], None]
    with pytest.raises(KeyError):
        fixing.entries(place, "A1", 7)


def _state(place, page="W2"):
    files = [place.harvest / f"{page}.txt", place.harvest / "hints" / f"{page}.kept.txt"]
    return [f.read_text(encoding="utf-8") if f.exists() else None for f in files]


def test_one_piece_of_ink_that_is_two_things_is_cut(place):
    """Two letters that ran into each other, a dot sitting on a letter: the user draws a line, the
    page is divided again, every other piece keeps its number, and the rows follow."""
    first = inkpage.make(place)
    both, dotted = inkpage.piece_at(place, "W2", "Б"), inkpage.piece_at(place, "W2", "Г")
    making.keep_row(place, "W2", 1)  # (the row was corrected by hand before: its copy follows too)
    start = _state(place)
    prep_bytes = (place.cache / "W2.prep.npz").read_bytes()
    # a line over white paper, and one that ends inside a letter, divide nothing: nothing is recorded
    x, y = inkpage.SPOTS["paper"]
    with pytest.raises(ValueError, match="touches no ink"):
        fixing.cut_ink(place, "W2", [inkpage.cells(x, y), inkpage.cells(x + 60, y)])
    x, y = inkpage.SPOTS["А"]
    with pytest.raises(ValueError, match="divides nothing"):
        fixing.cut_ink(place, "W2", [inkpage.cells(x - 10, y), inkpage.cells(x + 10, y)])
    assert _state(place) == start and fixing.ink_cuts(place, "W2") == []
    assert (place.cache / "W2.prep.npz").read_bytes() == prep_bytes and not list(place.cache.glob("*before*"))
    assert not (place.harvest / "cuts.txt").exists()
    # 1. a line across the bridge between the two letters, from paper to paper
    x, y = inkpage.SPOTS["bridge"]
    cut = fixing.cut_ink(place, "W2", [inkpage.cells(x, y - 25), inkpage.cells(x + 1, y + 25)])
    b, v = inkpage.piece_at(place, "W2", "Б"), inkpage.piece_at(place, "W2", "В")
    assert b != v and b and v
    entries = fixing.entries(place, "W2", 1)
    assert entries[1].ids == [b] and cut.new == [v] and cut.dropped == []  # the bigger letter stays the symbol's ink
    assert cut.renamed in ({}, {both: b})
    assert making.kept_rows(place, "W2")[1] == (place.harvest / "W2.txt").read_text(encoding="utf-8").splitlines()[1]
    assert len(fixing.ink_cuts(place, "W2")) == 1
    with making.working_on(place):
        from handwriter import harvest
        now = harvest.prepare("W2")
    same = [k for k in first.comps if k != both]
    assert all(k in now.comps and now.comps[k].area == first.comps[k].area for k in same)  # nothing else moved
    # ... the part cut off belongs to nothing: it is given to the letter that had no ink
    fixing.assign(place, "W2", 1, 2, [v])
    making.keep_row(place, "W2", 1)
    # 2. a line once around the dot on the next letter (drawn through its neck)
    x, y = inkpage.SPOTS["dot"]
    ring = [(x + 34 * np.cos(t), y + 4 + 22 * np.sin(t)) for t in np.linspace(0.3, 2 * np.pi + 0.1, 40)]
    cut2 = fixing.cut_ink(place, "W2", [inkpage.cells(px, py) for px, py in ring])
    dot = inkpage.piece_at(place, "W2", "dot")
    assert inkpage.piece_at(place, "W2", "Г") == dotted != dot and cut2.new == [dot] and cut2.renamed == {}
    assert [e.ids for e in fixing.entries(place, "W2", 1)] == [[entries[0].ids[0]], [b], [v], [dotted], [], [entries[5].ids[0]]]
    assert len(fixing.ink_cuts(place, "W2")) == 2
    # the row picture knows where a point lies on the page, and shows what was cut off as loose
    pic = review.row_picture(place, "W2", 1, also_loose={dot})
    px, py = (x - pic.box[0]) * pic.view, (y - pic.box[1]) * pic.view
    assert pic.blob_at(px, py) == dot and dot not in pic.owner
    u, w_ = pic.cells(px, py)
    assert abs(u - inkpage.cells(x, y)[0]) < 0.02 and abs(w_ - inkpage.cells(x, y)[1]) < 0.02
    assert tuple(pic.image.getpixel((int(px), int(py)))) == review.LOOSE
    # 3. taken back, the last cut first: the dot is part of its letter again ...
    back = fixing.undo_cut(place, "W2")
    assert inkpage.piece_at(place, "W2", "dot") == dotted and back.new == [] and len(fixing.ink_cuts(place, "W2")) == 1
    # ... and the two letters are one piece again, under the number the symbol has; the «В» has no ink again
    back = fixing.undo_cut(place, "W2")
    one = inkpage.piece_at(place, "W2", "Б")
    assert one == inkpage.piece_at(place, "W2", "В") and back.dropped == [v]
    assert [e.ids for e in fixing.entries(place, "W2", 1)][1:3] == [[one], []]
    with making.working_on(place):
        again = harvest.prepare("W2")
    assert (again.labels > 0).sum() == (first.labels > 0).sum() and len(again.comps) == len(first.comps)
    with pytest.raises(ValueError, match="No cut"):
        fixing.undo_cut(place, "W2")
    # a new photo of the page forgets what was cut on the old one
    x, y = inkpage.SPOTS["bridge"]
    fixing.cut_ink(place, "W2", [inkpage.cells(x, y - 25), inkpage.cells(x, y + 25)])
    (place.harvest / "cuts.txt").write_text((place.harvest / "cuts.txt").read_text(encoding="utf-8") + "W3: 1 2 3 4\n", encoding="utf-8")
    making.forget_analysis(place, "W2")
    assert fixing.ink_cuts(place, "W2") == [] and "W3: 1 2 3 4" in (place.harvest / "cuts.txt").read_text(encoding="utf-8")


def test_a_cut_that_cannot_be_followed_leaves_everything_as_it_was(place, monkeypatch):
    inkpage.make(place)
    start, prep_bytes = _state(place), (place.cache / "W2.prep.npz").read_bytes()
    sig = (place.harvest / "W2.comps.json").read_bytes()
    from handwriter import harvest

    def broken(name):
        (place.harvest / "W2.comps.json").write_text("{}", encoding="utf-8")
        (place.cache / "W2.prep.npz").write_bytes(b"half written")
        raise RuntimeError("the ink extraction changed")
    monkeypatch.setattr(harvest, "prepare_again", broken)
    x, y = inkpage.SPOTS["bridge"]
    with pytest.raises(ValueError, match="Nothing was changed"):
        fixing.cut_ink(place, "W2", [inkpage.cells(x, y - 25), inkpage.cells(x, y + 25)])
    assert _state(place) == start and (place.cache / "W2.prep.npz").read_bytes() == prep_bytes
    assert (place.harvest / "W2.comps.json").read_bytes() == sig and fixing.ink_cuts(place, "W2") == []
    assert harvest._MAY_VANISH == 0


def test_cuts_set_in_the_window_are_kept_apart_from_the_reviewed_ones(place):
    """The author's file holds the cuts of every word, checked by eye.  A cut moved in the window
    replaces a line of it without losing it, and can be taken back."""
    from handwriter.wordcut import _read_overrides
    places.use(place)
    f = place.harvest / "wordcuts.txt"
    reviewed = "# reviewed by eye\nW1/L1/0: 110 225 316  # ok Задача\nW1/L1/1: 80 160  # ok три\n"
    f.write_text(reviewed, encoding="utf-8")
    assert not fixing.cuts_by_user(place, "W1/L1/0") and fixing.cuts_exact(place) == set()
    fixing.set_cuts(place, "W1/L1/0", [112, 240, 316], "Задача", exact=True)
    assert f.read_text(encoding="utf-8").splitlines() == [
        "# reviewed by eye", "#was# W1/L1/0: 110 225 316  # ok Задача",
        "W1/L1/0: exact 112 240 316   # by the user Задача", "W1/L1/1: 80 160  # ok три"]
    over, exact, was = _read_overrides()
    assert over == {"W1/L1/0": [112, 240, 316], "W1/L1/1": [80, 160]} == fixing.cuts_by_hand(place)
    assert exact == {"W1/L1/0"} == fixing.cuts_exact(place) and was == {"W1/L1/0": [110, 225, 316]}
    assert fixing.cuts_by_user(place, "W1/L1/0") and not fixing.cuts_by_user(place, "W1/L1/1")
    # moved again, then "do not take it apart": what is kept is the line that stood there first
    fixing.set_cuts(place, "W1/L1/0", [115, 240, 316], "Задача", exact=True)
    fixing.set_cuts(place, "W1/L1/0", [-1], "Задача", exact=True)
    text = f.read_text(encoding="utf-8")
    assert text.count("#was#") == 1 and "W1/L1/0: exact -1 " in text and _read_overrides()[2] == {"W1/L1/0": [110, 225, 316]}
    assert fixing.cuts_by_hand(place)["W1/L1/0"] == [-1]
    # taken back: the reviewed line stands again, letter for letter
    assert fixing.restore_cuts(place, "W1/L1/0") and not fixing.restore_cuts(place, "W1/L1/0")
    assert f.read_text(encoding="utf-8") == reviewed
    # a word the program cut itself: the user's line comes and goes, nothing is left behind
    fixing.set_cuts(place, "W3/L2/1", [70, 140], "так", exact=True)
    assert "#was#" not in f.read_text(encoding="utf-8") and fixing.cuts_exact(place) == {"W3/L2/1"}
    fixing.set_cuts(place, "W3/L2/1", None)
    assert f.read_text(encoding="utf-8") == reviewed
    fixing.set_cuts(place, "W1/L1/1", None)  # (a line that is not the user's: there is nothing of his to take back)
    assert f.read_text(encoding="utf-8") == reviewed


def test_cuts_set_in_the_window_change_their_own_word_only(place):
    """Cuts given by hand are the anchors the letter templates are learned from: one corrected
    word moved the cuts of 22 others of a library of 195.  What the user sets in the window
    stands exactly where he put it - and no other word is cut or judged differently for it,
    neither in a library the program cut itself nor in one whose words have reviewed cuts."""
    import inkwords
    from handwriter.wordcut import cut_words
    places.use(place)
    f = place.harvest / "wordcuts.txt"

    def cut() -> dict:
        lib = inkwords.library()
        cut_words(lib)
        return {g.origin: (list(g.cuts), g.meta.get("cuts"), g.meta.get("fit"), g.meta.get("body")) for g in lib.glyphs}
    a = cut()
    assert all(v[1] == "auto" and len(v[0]) == len(t) - 1 for v, t in zip(a.values(), inkwords.WORDS))
    x, y = "W3/L2/0", "W3/L2/2"
    moved = [a[x][0][0], a[x][0][1] + 13, a[x][0][2]]  # (13 px: further than a cut by hand is moved to a thin place)
    fixing.set_cuts(place, x, moved, "олош", exact=True)
    b = cut()
    assert b[x][0] == moved and b[x][1] == "hand" and b[x][2] != a[x][2]
    assert {k: v for k, v in b.items() if k != x} == {k: v for k, v in a.items() if k != x}
    fixing.restore_cuts(place, x)
    assert cut() == a
    # ... in a library with reviewed cuts: they anchor the templates (other words ARE cut by them)
    f.write_text("".join(f"{o}: {' '.join(str(c - 4) for c in a[o][0])}  # ok\n" for o in (x, y)), encoding="utf-8")
    c = cut()
    assert c[x][1] == c[y][1] == "hand" and c != a
    fixing.set_cuts(place, x, moved, "олош", exact=True)
    d = cut()
    assert d[x][0] == moved and d[x][1] == "hand"
    assert {k: v for k, v in d.items() if k != x} == {k: v for k, v in c.items() if k != x}
    fixing.set_cuts(place, x, [-1], "олош", exact=True)  # "do not take this word apart"
    e = cut()
    assert e[x] == ([], "bad", None, None)
    assert {k: v for k, v in e.items() if k != x} == {k: v for k, v in c.items() if k != x}
    assert fixing.restore_cuts(place, x) and cut() == c
    # cuts that are no cuts of the word (too few, or not inside it) are said and not used
    f.write_text(f"{x}: exact 40 30 900\n{y}: exact 50\n", encoding="utf-8")
    lib, log = inkwords.library(), []
    cut_words(lib, log=log)
    assert sum("ignored" in ln for ln in log) == 2 and {g.origin: g.cuts for g in lib.glyphs} == {k: v[0] for k, v in a.items()}


def test_a_function_name_written_in_one_go_is_one_thing_of_its_row(place):
    """«sin» stood in the tab Rows as three letters s, i, n: "When I click s, nothing is
    highlighted in the row ... Same with i. But when I click n, the whole "sin" is highlighted"
    (user, 2026-12-17).  The alignment gives every letter of such a name ALL its pieces (the
    letters are not cut apart); to the user it is one thing with one lot of ink."""
    bs = chr(92)
    f = place.harvest / "A3.txt"
    f.write_text("# A3\nL1: $" + bs + "fn{s@4+5+6 i@4+5+6 n@4+5+6}$   $" + bs + "fn{c@7 o@8 s@9}$   $" + bs + "fn{l@- i@- m@-}_{n@10 "
                 + bs + "to@11 0@12}$   $x@13$\n", encoding="utf-8")
    got = fixing.entries(place, "A3", 1)
    assert [(e.index, e.what, e.ids, e.more) for e in got] == [
        (0, "sin", [4, 5, 6], 2),  # one piece: one thing
        (3, "c", [7], 0), (4, "o", [8], 0), (5, "s", [9], 0),  # letters that stand apart: each its own
        (6, "lim", [], 2),  # no ink yet: the name is still one thing
        (9, "n", [10], 0), (10, bs + "to", [11], 0), (11, "0", [12], 0), (12, "x", [13], 0)]
    # ink given to the name is given to every letter of it - and taken from what had it
    fixing.assign(place, "A3", 1, 0, [4, 5, 6, 13])
    fixing.assign(place, "A3", 1, 6, [20, 21])
    text = f.read_text(encoding="utf-8")
    assert bs + "fn{s@4+5+6+13 i@4+5+6+13 n@4+5+6+13}" in text and bs + "fn{l@20+21 i@20+21 m@20+21}" in text and "$x@-$" in text
    fixing.assign(place, "A3", 1, 4, [8, 30])  # (a letter of a name whose letters stand apart)
    assert bs + "fn{c@7 o@8+30 s@9}" in f.read_text(encoding="utf-8")
    fixing.junk(place, "A3", [5])  # a piece that is no writing goes from every letter
    assert bs + "fn{s@4+6+13 i@4+6+13 n@4+6+13}" in f.read_text(encoding="utf-8")
    again = fixing.entries(place, "A3", 1)
    assert [(e.what, e.ids) for e in again][:1] == [("sin", [4, 6, 13])] and again[4].what == "lim" and again[4].ids == [20, 21]
    # a name of which one letter was given a piece alone (by the window as it was): still one thing, with all of it
    f.write_text("# A3\nL1: $" + bs + "fn{s@4+5 i@4+5 n@4+5+6}$\n", encoding="utf-8")
    assert [(e.what, e.ids, e.more) for e in fixing.entries(place, "A3", 1)] == [("sin", [4, 5, 6], 2)]
    # the reader of the build takes such a file
    from handwriter.harvest import load_alignment
    assert not load_alignment(f).errors


def test_the_picture_of_a_row_holds_all_its_ink_and_names_it_under_the_ink(place, monkeypatch):
    """"There's a row with "F(x) =" and a big curly brace that joins 3 expressions ... only two
    expressions are visible, the third one and the bottom of the brace are cut off, so in the Rows
    tab it's physically impossible to select the third expression" (user, 2026-12-17).  The row
    was whole; its picture was a band four cells tall."""
    ppc, bs = 128, chr(92)
    labels = np.zeros((12 * ppc, 14 * ppc), np.int32)
    comps = {}

    def piece(i: int, x: int, y: int, w: int = 90, h: int = 90) -> None:
        labels[y:y + h, x:x + w] = i
        comps[i] = SimpleNamespace(id=i, line=1, area=w * h, x0=x, x1=x + w, y0=y, y1=y + h, cx=x + w / 2, cy=y + h / 2)
    piece(1, 200, 700)  # F
    piece(2, 420, 380, w=40, h=780)  # the brace: over three lines of writing
    piece(3, 520, 400)  # the first line, above the band of a plain row ...
    piece(4, 520, 720)
    piece(5, 520, 1050)  # ... and the third, below it
    piece(6, 700, 1050)
    prep = SimpleNamespace(comps=comps, labels=labels, amount=(labels > 0).astype(np.float32) * 1.2, lines=[2.0, 6.0],
                           ppc=ppc, u0=0.0, v0=0.0)
    monkeypatch.setattr(review, "_prep", lambda place, page: prep)
    (place.harvest / "F2.txt").write_text("# F2\nL1: $F@1 = " + bs + "begin@2{cases} a@3 " + bs + bs + " b@4 " + bs + bs + " c@5 ,@6 "
                                          + bs + "end{cases}$\n", encoding="utf-8")
    pic = review.row_picture(place, "F2", 1)
    x0, y0, x1, y1 = pic.box
    assert y0 <= 380 - 30 and y1 >= 1140 + 30  # all of the brace, the first line and the third
    assert (6.0 - 2.1) * ppc > 400 and (6.0 + 1.9) * ppc < 1050  # (the band of a plain row holds neither)
    at = lambda i: ((comps[i].cx - x0) * pic.view, (comps[i].cy - y0) * pic.view)
    assert [pic.blob_at(*at(i)) for i in (1, 2, 3, 4, 5, 6)] == [1, 2, 3, 4, 5, 6]  # every piece can be clicked
    # the names: «a», «b», «c» stand one under the other, as their ink does - three lines of names
    ink_h = int((y1 - y0) * pic.view)
    assert pic.image.height == ink_h + 30 + 2 * 20
    # a plain row is the band it was, with one line of names
    comps.clear()
    labels[:] = 0
    for k in range(4):
        piece(10 + k, 200 + 220 * k, 700)
    (place.harvest / "F2.txt").write_text("# F2\nL1: $a@10$   $b@11$   $c@12$   $d@13$\n", encoding="utf-8")
    plain = review.row_picture(place, "F2", 1)
    assert plain.box[1] == int((6.0 - 2.1) * ppc) and plain.box[3] == int((6.0 + 1.9) * ppc)
    assert plain.image.height == int((plain.box[3] - plain.box[1]) * plain.view) + 30
