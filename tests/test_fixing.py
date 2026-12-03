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
