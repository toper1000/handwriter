"""Making a library without the window (``handwriter/making.py``) and the lookups of the review
(``handwriter/review.py``): the parts that need no photo."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from handwriter import fixing, libraries, making, places, review
from handwriter.gui_library import page_for_file


@pytest.fixture()
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    yield libraries.create("Test")
    places.use(None)


def test_the_template_is_the_manifest():
    pages = [p.id for p in making.template_pages()]
    assert pages == ["W1", "W2", "W3", "W4", "W5", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "F1", "F2"]
    assert {"F3", "A9"} <= {p.id for p in making.template_pages(extras=True)}
    rows = making.row_texts("W2")
    assert rows[1].split() == list("АБВГҐДЕЄЖЗИ") and len(rows) == 18
    assert making.row_texts("W1") == {}  # running text: its rows are the writer's own
    with pytest.raises(KeyError):
        making.template_page("Z9")


def test_a_photo_says_which_page_it_is_by_its_name():
    ids = [p.id for p in making.template_pages()]
    assert page_for_file("W2.jpg", ids) == "W2" and page_for_file("a3_2.PNG", ids) == "A3"
    assert page_for_file("F1 (2).jpeg", ids) == "F1" and page_for_file("W1-second.jpg", ids) == "W1"
    assert page_for_file("IMG_0012.jpg", ids) is None and page_for_file("W12.jpg", ids) is None
    assert page_for_file("A10.jpg", ids) is None  # (not page A1 with a zero)


def test_a_photo_is_copied_into_the_library_and_a_new_one_forgets_the_old_analysis(place, tmp_path):
    shot = tmp_path / "IMG_1.JPG"
    shot.write_bytes(b"first")
    dst = making.set_photo(place, "W2", shot)
    assert dst == place.root / "photos" / "W2.jpg" and dst.read_bytes() == b"first"
    assert making.photos(place) == {"W2": "W2.jpg"} and making.analysed(place) == []
    # the harvest module finds it there
    with making.working_on(place):
        from handwriter.harvest import find_photo, template_photos
        assert template_photos() == {"W2": "W2.jpg"} and find_photo("W2") == dst
    # an analysis, what the user said, a correction by hand
    (place.harvest / "W2.txt").write_text("L1: А@4 Б@5\n", encoding="utf-8")
    (place.cache / "W2.prep.npz").write_bytes(b"x")
    making.set_row(place, "W2", 2, "~")
    making.keep_row(place, "W2", 1)
    assert making.analysed(place) == ["W2"] and making.kept_rows(place, "W2") == {1: "L1: А@4 Б@5"}
    other = tmp_path / "better.png"
    other.write_bytes(b"second")
    making.set_photo(place, "W2", other)
    assert making.photos(place) == {"W2": "W2.png"} and not (place.root / "photos" / "W2.jpg").exists()
    assert making.analysed(place) == [] and not (place.cache / "W2.prep.npz").exists()
    assert making.said(place, "W2") == {2: "~"}  # what he said about the page is kept ...
    assert making.kept_rows(place, "W2") == {}  # ... blob numbers of the old photo are not
    for bad in (tmp_path / "x.pdf", tmp_path / "missing.jpg"):
        with pytest.raises((ValueError, FileNotFoundError)):
            making.set_photo(place, "W2", bad)
    with pytest.raises(KeyError):
        making.set_photo(place, "Z9", other)


def test_running_text_is_dealt_to_the_rows_by_their_length():
    """W1: the words are known, the writer's line breaks are not."""
    text = "один два три чотири пять шість сім вісім девять десять"
    words = text.split()
    from tools.template_align import expected_width
    need = [expected_width(w, 1.0) for w in words]

    def prep_for(breaks: list[int], unit: float = 0.9):
        comps, lines, at = {}, [0.0], 0
        for row, upto in enumerate(breaks, 1):
            width = sum(need[at:upto]) * unit + (upto - at - 1) * 1.0
            comps[row] = SimpleNamespace(line=row, area=2000, x0=2 * 128, x1=int((2 + width) * 128))
            lines.append(float(row * 2))
            at = upto
        return SimpleNamespace(comps=comps, lines=lines, ppc=128)

    for breaks in ([3, 6, 10], [4, 7, 10], [2, 5, 8, 10]):
        got = making.flow(prep_for(breaks), text)
        want, at = {}, 0
        for row, upto in enumerate(breaks, 1):
            want[row] = " ".join(words[at:upto])
            at = upto
        assert got == want, breaks
    assert making.flow(prep_for([10], unit=1.4), text) == {1: text}  # (a wider hand: the letter width is taken from the page)
    assert making.flow(SimpleNamespace(comps={}, lines=[0.0], ppc=128), text) == {}


def test_only_what_is_far_off_is_doubted():
    assert not making._worth_a_look("'а' is 1.2 cells wide, expected 0.8")  # a single letter: hands differ
    assert not making._worth_a_look("'—' is 1.7 cells wide, expected 1.0")
    assert making._worth_a_look("'М' is 3.7 cells wide, expected 1.3")  # a crossed-out letter beside it
    assert making._worth_a_look("'Дано:' is 7.8 cells wide, expected 3.5") and making._worth_a_look("no blob left for ','")


def test_rows_corrected_by_hand_survive_a_new_analysis(place):
    f = place.harvest / "A1.txt"
    f.write_text("# A1\nL1: $0@3$   $1@4$   $2@5+6$\nL2: $x@10$   $y@11$\nJ: 1\n", encoding="utf-8")
    fixing.assign(place, "A1", 1, 1, [4, 5])
    making.keep_row(place, "A1", 1)
    fixing.junk(place, "A1", [11], True)
    making.keep_junk(place, "A1", [11], True)
    assert "$y@-$" in f.read_text(encoding="utf-8")  # what is no writing belongs to no symbol
    # a new analysis writes the page as the program sees it ...
    f.write_text("# A1\nL1: $0@3$   $1@4$   $2@5+6$\nL2: $x@10$   $y@11$\nJ: 1\n", encoding="utf-8")
    making._put_back(place, "A1")
    text = f.read_text(encoding="utf-8")
    assert "L1: $0@3$   $1@4+5$   $2@6$" in text and "$y@-$" in text and fixing.junk_of(place, "A1") == {1, 11}
    # ... and when the user says the row holds something else, its old correction goes
    making.set_row(place, "A1", 1, "~")
    assert making.kept_rows(place, "A1") == {} and making.kept_junk(place, "A1") == {11}
    assert making.said(place, "A1") == {1: "~"}


def test_a_click_on_a_rendered_page_finds_the_glyph_and_where_it_comes_from():
    def glyph(label, w, h, **kw):
        base = dict(label=label, a=np.ones((h, w), np.float32), ox=0, oy=h - 10, text="", origin="", source="template", meta={})
        base.update(kw)
        return SimpleNamespace(**base)
    word = glyph("word", 384, 128, text="телевізорів",
                 meta={"units": [("твій", "W3/L13/1", 0, 1), ("дорівнює", "W3/L17/2", 2, 5)]})
    paren = glyph("lparen", 40, 300, origin="A6/L2/4")
    alpha = glyph("alpha", 60, 70, origin="A4/L1/7")
    made = glyph("leq", 60, 60, source="synth", origin="recipe:leq")
    ink = lambda g, x, y=0.0: SimpleNamespace(g=g, x=x, y=y, sx=1.0, sy=1.0, fixed=False)  # noqa: E731
    layout = SimpleNamespace(lines=[
        SimpleNamespace(u=2.0, v=5.0, slope=0.0, src_line=7, box=SimpleNamespace(inks=[ink(word, 0.0), ink(paren, 512.0), ink(alpha, 530.0)])),
        SimpleNamespace(u=2.0, v=9.0, slope=0.0, src_line=9, box=SimpleNamespace(inks=[ink(made, 0.0)]))])
    hits = review.inks_at(layout, 3.0, 4.6)
    assert [h.glyph for h in hits] == [word] and hits[0].src_line == 7
    assert 1.99 < hits[0].box[0] < 2.01 and 4.99 < hits[0].box[2] < 5.01  # three cells wide from u = 2
    both = review.inks_at(layout, 6.3, 4.7)  # the alpha stands inside the tall bracket's box
    assert [h.glyph for h in both] == [alpha, paren]  # the smaller one first
    assert review.inks_at(layout, 12.0, 5.0) == [] and review.inks_at(layout, 3.0, 7.0) == []
    o = review.origin_of(word)
    assert o.kind == "assembled" and o.pieces == [("т", "твій", "W3/L13/1", 0, 1), ("рів", "дорівнює", "W3/L17/2", 2, 5)]
    assert review.origin_of(alpha).kind == "symbol" and review.origin_of(alpha).origin == "A4/L1/7"
    assert review.origin_of(made).kind == "made" and review.origin_of(made).origin == ""
    whole = glyph("word", 300, 120, text="задача", origin="W1/L1/0")
    assert review.origin_of(whole).kind == "written" and review.origin_of(whole).origin == "W1/L1/0"
