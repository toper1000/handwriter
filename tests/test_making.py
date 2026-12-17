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


def test_rows_of_the_template_that_are_not_on_the_photo_are_said_in_words(place):
    """A page of words on which fewer rows are found than the template has - two rows taken for
    one, a row not written, the foot of the page not in the picture - is analysed all the same:
    the rows that are there are dealt out, and the page says in words what is the matter.
    (Asking for the missing row ended the analysis with "IndexError: list index out of range".)"""
    import inkpage
    inkpage.make(place)  # the page W2 with its code and two rows; the template has eighteen
    rep = making.analyse(place, "W2")
    assert [r.line for r in rep.rows] == [1, 2]
    assert len(rep.notes) == 1 and rep.notes[0].startswith("2 rows of writing were found on the photo")
    assert "the template has 18" in rep.notes[0]
    assert not rep.ok
    again = making.report(place, "W2")  # (and it stays said when the page is looked at again)
    assert again.notes == rep.notes


def test_a_page_that_was_never_analysed_to_the_end_is_divided_anew(place, monkeypatch):
    """A page whose analysis failed keeps its prepared rows and pieces in the cache.  When it is
    analysed again they are made anew from the ink that was read - else a page that failed once
    kept its wrong rows whatever was mended in the program.  A page that HAS an alignment is
    not touched: the numbers of its pieces stand in that file."""
    import inkpage
    from handwriter import harvest
    inkpage.make(place)
    calls = []
    real = harvest.prepare_again
    monkeypatch.setattr(harvest, "prepare_again", lambda name, **how: (calls.append((name, how)), real(name, **how))[1])
    making.analyse(place, "W2")
    assert calls == []  # (analysed before: the prepared page is the one its alignment speaks of)
    (place.harvest / "W2.txt").unlink()  # as after an analysis that failed
    making.analyse(place, "W2")
    assert calls == [("W2", {"anew": True})]  # ... its rows found the way rows are found today
    assert (place.harvest / "W2.txt").exists()


def test_a_row_that_was_left_out_can_be_used_again(place):
    """A stranger: "if you cancel the use of a row it is then impossible to return it to use".
    What the user said about a row can be taken back - the row is then what the template has
    there, as if he had said nothing."""
    making.set_row(place, "A3", 11, "~")
    making.set_row(place, "A3", 4, "5")
    assert making.said(place, "A3") == {4: "5", 11: "~"}
    assert making.unset_row(place, "A3", 11) and making.said(place, "A3") == {4: "5"}
    assert not making.unset_row(place, "A3", 11)  # (nothing to take back)
    assert making.unset_row(place, "A3", 4) and making.said(place, "A3") == {}
    assert not making._hints_file(place, "A3").exists()
    # a page of words: left out, the row is "~"; taken back, it is the row of the template again
    import inkpage
    inkpage.make(place)
    first = making.analyse(place, "W2")
    wanted = first.rows[1].text
    assert wanted and wanted != making.SKIP
    making.set_row(place, "W2", 2, making.SKIP)
    assert making.analyse(place, "W2").rows[1].text == making.SKIP
    assert making.unset_row(place, "W2", 2)
    assert making.analyse(place, "W2").rows[1].text == wanted


def _files(place) -> dict[str, bytes]:
    """Every file of a library, byte for byte."""
    return {f.relative_to(place.root).as_posix(): f.read_bytes() for f in sorted(place.root.rglob("*")) if f.is_file()}


def test_a_row_the_user_says_is_right_is_no_longer_doubted_and_nothing_else_changes(place):
    """"When a row is flagged ... and I look at it and everything is actually correct, how do I tell
    the program the row is fine so the flag goes away? ... I hope that button won't break anything"
    (user, 2026-12-18).  The row is given without its doubts; what is said is one file more in the
    library and not a byte anywhere else; it holds when the page is analysed again; taken back,
    the library is what it was."""
    import inkpage
    inkpage.make(place)
    first = making.analyse(place, "W2")
    assert [r.ok for r in first.rows] == [False, False] and not any(r.right for r in first.rows)
    before = _files(place)
    making.say_right(place, "W2", 2)
    rep = making.report(place, "W2")
    r1, r2 = rep.rows
    assert not r1.ok and not r1.right and r1.notes == first.rows[0].notes and r1.hidden == []
    assert r2.ok and r2.right and r2.notes == [] and r2.hidden == first.rows[1].notes
    assert [r.line for r in rep.doubtful] == [1]
    after = _files(place)
    assert set(after) - set(before) == {"harvest/hints/W2.ok.txt"} and all(after[k] == v for k, v in before.items())
    again = making.analyse(place, "W2")  # the page analysed again: the row reads as it did, the word holds
    assert again.rows[1].ok and again.rows[1].right and again.rows[1].hidden == first.rows[1].notes and not again.rows[0].ok
    making.say_right(place, "W2", 2, on=False)  # taken back
    assert _files(place) == before
    back = making.report(place, "W2")
    assert [(r.ok, r.right, r.notes, r.hidden) for r in back.rows] == [(r.ok, r.right, r.notes, r.hidden) for r in first.rows]
    making.say_right(place, "W2", 2, on=False)  # (nothing to take back: nothing happens)
    assert _files(place) == before


def test_what_was_said_to_be_right_is_the_row_as_it_stood_and_never_hides_an_error(place):
    """The mark is for the row the user LOOKED AT: a row that reads otherwise later is doubted
    again as far as there is a doubt, a piece of ink that does not exist is said whatever was
    marked, a row that is left out needs no mark, a new photo drops the marks with the rest."""
    import inkpage
    inkpage.make(place)  # (with an alignment written by hand: nothing is doubted)
    d = inkpage.piece_at(place, "W2", "Д")
    assert all(r.ok and not r.right for r in making.report(place, "W2").rows)
    fixing.assign(place, "W2", 1, 0, [])  # the first letter loses its ink: a piece of the row belongs to nothing
    loose = ["1 piece of ink in this row belongs to nothing"]
    assert making.report(place, "W2").rows[0].notes == loose
    making.say_right(place, "W2", 1)
    r1 = making.report(place, "W2").rows[0]
    assert r1.ok and r1.right and r1.hidden == loose and making.right_rows(place, "W2") == {1}
    # the row is corrected by hand: it is not the row that was looked at any more
    fixing.assign(place, "W2", 1, 5, [])  # (the last letter loses its ink too)
    r1 = making.report(place, "W2").rows[0]
    assert not r1.ok and not r1.right and r1.hidden == [] and making.right_rows(place, "W2") == set()
    assert r1.notes == ["2 pieces of ink in this row belong to nothing"]
    fixing.assign(place, "W2", 1, 5, [d])  # ... and as it was again: what was said holds again
    r1 = making.report(place, "W2").rows[0]
    assert r1.ok and r1.right and r1.hidden == loose
    # an error is no doubt
    f = place.harvest / "W2.txt"
    f.write_text(f.read_text(encoding="utf-8").replace(f"Д@{d}", "Д@999"), encoding="utf-8")
    making.say_right(place, "W2", 1)
    r1 = making.report(place, "W2").rows[0]
    assert r1.right and not r1.ok and r1.notes == ["blob 999 does not exist"]
    assert r1.hidden == ["2 pieces of ink in this row belong to nothing"]
    assert "not on the page any more" in r1.words[0]
    # a row that is left out
    making.set_row(place, "W2", 1, making.SKIP)
    r1 = making.report(place, "W2").rows[0]
    assert r1.text == making.SKIP and not r1.right and r1.hidden == []
    # a new photo of the page: nothing of the old reading holds
    assert making._right_file(place, "W2").exists()
    making.forget_analysis(place, "W2")
    assert not making._right_file(place, "W2").exists()


def test_the_doubts_of_a_row_are_said_in_words_of_the_page():
    """"Tell me what the program is unsure about in that row" - the window said "4: ? cost 1.0 (2 blobs
    for 1 symbols)".  The remark stays as the tool wrote it; the window is given words."""
    say = making.in_words
    assert say("4: ? cost 1.0 (2 blobs for 1 symbols) | «4» is in 2 pieces of ink (usually 1)") == "«4» is in 2 pieces of ink (usually 1)"
    old = say("p_i: ? cost 0.8 (3 blobs for 2 symbols)")  # (a page analysed before the reasons were written down)
    assert old.startswith("«p_i»: 3 pieces of ink for 2 symbols") and "cost" not in old and "blob" not in old
    assert say("4: ? cost 1.0 (2 blobs for 1 symbols)").startswith("«4»: 2 pieces of ink for 1 symbol (")
    for note in ("L: 3 blobs (14 15 16) for 1 symbols - NOT ASSIGNED", "11 blobs for the 12 cells of the table", "3 blobs for 8 items",
                 "the items are not clearly apart (ratio 1.3): check where the row was cut", "no row of the manifest left for it (5 blobs)",
                 "1 row(s) of the manifest were not found on the page", "7 blobs cannot be distributed over 9 chunks",
                 "'Дано:' is 7.8 cells wide, expected 3.5", "no blob left for ',' in 'так,'", "blob 31 does not exist"):
        words = say(note)
        assert words != note and not any(w in words for w in ("blob", "chunk", "manifest", "cost", "NOT ASSIGNED", "ratio")), words
    assert say("1 row(s) of the manifest were not found on the page") == "1 row of the template was not found on the page"
    assert "«Дано:» is 7.8 cells wide" in say("'Дано:' is 7.8 cells wide, expected 3.5")
    assert "«п'ять»" in say("\"п'ять\" is 7.8 cells wide, expected 3.5")
    for plain in ("a symbol of this row has no ink", "looks crossed out (one stroke through the whole row): it was left out",
                  "something nobody has heard of"):
        assert say(plain) == plain
    # ... and what else reads the remarks reads them as they were
    assert making._worth_a_look("'М' is 3.7 cells wide, expected 1.3") and not making._worth_a_look("'а' is 1.2 cells wide, expected 0.8")
    r = making.RowReport(3, "x", ["4: ? cost 1.0 (2 blobs for 1 symbols) | «4» is in 2 pieces of ink (usually 1)"])
    assert r.words == ["«4» is in 2 pieces of ink (usually 1)"] and not r.ok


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


def test_the_letters_of_a_written_word_are_shown_as_the_renderer_takes_them(place):
    """The picture of the letter editor: every letter's ink in its colour, a cut as a line that
    leans like the writing; from a point of the picture to a cut and back."""
    import inkwords
    from handwriter.wordcut import cut_words
    places.use(place)
    lib = inkwords.library()
    cut_words(lib)
    g = lib.words["олош"][0]
    pic = review.letters_picture(g, scale=1.5)
    assert pic.ok and pic.chars == list("олош") and pic.cuts == g.cuts and pic.starved == [] and pic.tied == []
    assert pic.span[0] == 0 and pic.span[1] > g.cuts[-1]
    for c in pic.cuts:  # a cut is a line: lower down it lies further left, and every point of it is that cut
        x0, y0, x1, y1 = pic.line(c)
        assert y1 > y0 and abs((x0 - x1) - 0.5 * (y1 - y0)) < 1e-6
        assert pic.cut_at(x0, y0) == pic.cut_at(x1, y1) == pic.cut_at((x0 + x1) / 2, (y0 + y1) / 2) == c
    assert pic.limits(1) == (g.cuts[0] + review.LETTER_MIN, g.cuts[2] - review.LETTER_MIN)
    assert pic.limits(0)[0] == review.LETTER_MIN and pic.limits(2)[1] == pic.span[1] - review.LETTER_MIN
    centres = [pic.centre(k) for k in range(4)]
    assert centres == sorted(centres) and 0 < centres[0] and centres[-1] < pic.image.width
    # the ink right above the middle of every letter has that letter's colour
    rgb = np.asarray(pic.image).astype(int)
    y_line = int((pic.oy + pic.pad) * pic.scale)

    def colour_near(k: int) -> tuple:
        x = int(pic.centre(k))
        col = rgb[y_line - 40:y_line + 4, x - 30:x + 30].reshape(-1, 3)
        dark = col[col.sum(1) < 600]  # (ink, not paper)
        best = min(review.COLOURS[:4], key=lambda c: np.abs(dark - np.array(c)).sum(1).mean())
        return best
    assert [colour_near(k) for k in range(4)] == review.COLOURS[:4]
    # a cut moved to the right gives the letter before it more ink
    def ink_of(p, k: int) -> int:
        a = np.asarray(p.image).astype(int)
        return int((np.abs(a - np.array(review.COLOURS[k])).sum(2) < 60).sum())
    moved = review.letters_picture(g, [g.cuts[0], g.cuts[1] + 25, g.cuts[2]], scale=1.5)
    assert moved.ok and ink_of(moved, 1) > ink_of(pic, 1) + 50 and ink_of(moved, 2) < ink_of(pic, 2) - 50
    assert ink_of(moved, 0) == ink_of(pic, 0) and ink_of(moved, 3) == ink_of(pic, 3)
    # cuts that are none, and a word that has none: shown, said, never an error
    none = review.letters_picture(g, [300, 200, 100])
    assert not none.ok and none.image.size[0] > 0
    g.cuts = []
    start = review.proposed_cuts(g)
    assert len(start) == 3 and start == sorted(start) and review.letters_picture(g, start).ok
    one = inkwords.word("о", "W3/L9/0")
    assert review.proposed_cuts(one) == [] and review.letters_picture(one, []).chars == ["о"]
