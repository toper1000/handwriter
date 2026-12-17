"""The rows of a page of symbols (``rows.find_form_rows``): a form whose rows the template
knows - on pages drawn here."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from handwriter import libraries, making, places
from handwriter.rows import find_form_rows, find_rows, split_rows

PPC = 128
WIDE = 22  # cells


def paper(tall: float) -> np.ndarray:
    return np.zeros((int(tall * PPC), WIDE * PPC), bool)


def box(body: np.ndarray, x: float, top: float, wide: float, tall: float) -> None:
    """A block of ink; everything in cells."""
    body[int(round(top * PPC)):int(round((top + tall) * PPC)), int(round(x * PPC)):int(round((x + wide) * PPC))] = True


def code(body: np.ndarray, base: float) -> None:
    box(body, 2.0, base - 1.0, 0.7, 1.0)
    box(body, 2.9, base - 0.8, 0.5, 0.8)


def letters(body: np.ndarray, base: float, n: int = 10, tall: float = 0.9) -> None:
    for k in range(n):
        box(body, 2.0 + 1.8 * k, base - tall, 0.6, tall)


def sums(body: np.ndarray, base: float, n: int = 6) -> None:
    """Signs with a limit over and a limit under each: clear paper between sign and limit."""
    for k in range(n):
        x = 2.0 + 2.6 * k
        box(body, x, base - 1.2, 0.9, 1.4)
        box(body, x + 0.25, base - 1.75, 0.4, 0.4)
        box(body, x + 0.1, base + 0.4, 0.7, 0.45)


def roots(body: np.ndarray, base: float, n: int = 6) -> None:
    """A bar over what stands under the root, paper between them."""
    for k in range(n):
        x = 2.0 + 2.6 * k
        box(body, x + 0.3, base - 0.8, 1.0, 0.8)
        box(body, x, base - 1.15, 1.5, 0.08)


def system(body: np.ndarray, base: float) -> None:
    """Two lines behind a brace."""
    box(body, 2.0, base - 1.7, 0.08, 2.7)
    for line in (base - 1.0, base + 0.9):
        for k in range(4):
            box(body, 2.5 + 1.2 * k, line - 0.6, 0.6, 0.6)


def a_form():
    """A page code and five rows of a page of symbols as the template lays them out, and what the
    template says about them: (lines below the row before, height)."""
    body = paper(24)
    code(body, 2.0)
    letters(body, 5.0)
    sums(body, 9.0)
    roots(body, 13.0)
    system(body, 17.0)
    letters(body, 21.0)
    return body, [(3, 1.3), (3, 1.3), (4, 3.15), (4, 2.2), (4, 3.6), (4, 1.3)]


def at(band: np.ndarray, x: float, v: float) -> int:
    return int(band[int(v * PPC), int(x * PPC)])


def test_a_row_of_symbols_is_one_row_whatever_stands_over_and_under_its_signs():
    """The rows of a page of words are the bumps of its ink profile.  A row of sums is three of
    them - the limits above, the signs, the limits under them - a row of roots two, a system
    two: a stranger's page of integrals and sums came out with three rows too many, and every
    row after the first of them was dealt to the wrong row of the template.  A page of symbols
    is divided as the form it is."""
    body, form = a_form()
    assert len(find_rows(body, PPC)) > 6  # (as rows of words: more rows than were written)
    rows, zones = find_form_rows(body, PPC, form)
    assert len(rows) == 6 and len(zones) == 5
    cut, rows, seams, band, crossed = split_rows(body, body.astype(np.float32) * 1.5, PPC, form)
    assert at(band, 2.2, 1.5) == 0 and at(band, 2.2, 4.5) == 1
    assert at(band, 2.4, 7.4) == at(band, 2.3, 8.5) == at(band, 2.3, 9.6) == 2  # a limit above, the sign, a limit under it
    assert at(band, 2.5, 11.9) == at(band, 2.6, 12.5) == 3  # the bar of a root and what is under it
    assert at(band, 2.02, 15.5) == at(band, 2.7, 15.7) == at(band, 2.7, 17.6) == 4  # the brace and both lines
    assert at(band, 2.2, 20.5) == 5
    assert not crossed.any() and np.array_equal(cut, body)  # (every seam found its way through paper)
    # the line of a row is level and runs through the middle of its ink
    assert all(r.b == 0.0 for r in rows)
    assert abs(rows[2].y(0) / PPC - 8.5) < 0.2 and abs(rows[1].y(0) / PPC - 4.55) < 0.05


def test_tails_and_tall_letters_between_two_rows_are_no_row_and_no_paper_is_needed_between_rows():
    """Three lines apart, the tails of one row end where the tall letters of the next begin: no
    band of clear paper lies between them, and their ink is a bump of its own between the two
    rows - a row, for the finder of rows of words (a stranger: "the last 2 rows got connected")."""
    body = paper(13)
    code(body, 2.0)
    for base in (5.0, 8.0, 11.0):
        for k in range(8):
            box(body, 2.0 + 2.3 * k, base - 0.6, 1.3, 0.6)
    for k in (1, 3, 4, 6):  # tails under the first row ...
        box(body, 2.3 + 2.3 * k, 5.0, 0.08, 1.2)
    for k in (0, 2, 5, 7):  # ... and tall letters of the second: they end where the tails do, beside them
        box(body, 2.9 + 2.3 * k, 8.0 - 1.9, 0.08, 1.3)
    form = [(3, 1.3)] * 4
    rows, zones = find_form_rows(body, PPC, form)
    assert len(rows) == 4
    _, _, _, band, crossed = split_rows(body, body.astype(np.float32) * 1.5, PPC, form)
    assert all(at(band, 2.34 + 2.3 * k, 6.1) == 1 for k in (1, 3, 4, 6))  # every tail, down to its tip, is the first row's
    assert all(at(band, 2.94 + 2.3 * k, 6.15) == 2 for k in (0, 2, 5, 7))  # every tall letter, up to its tip, the second's
    assert not crossed.any()


def rows_at(bases: list[float], struck: float | None = None) -> np.ndarray:
    body = paper(max(bases) + 3)
    for base in bases:
        letters(body, base)
    if struck is not None:
        box(body, 1.8, struck - 0.5, 18.2, 0.07)  # one long stroke through the row
    return body


def test_a_row_written_again_a_row_left_out_and_a_page_without_its_top():
    """The number of rows on a page is not always the template's: a row is struck out and
    written again on the next free line (the instructions ask for it), a row is left out, the
    top of the page is not in the photo.  The rows that are there are the rows - none of them
    joined to its neighbour, none cut in two, to make the number right."""
    form = [(3, 1.3)] * 6

    def found(body: np.ndarray, bases: list[float]) -> bool:
        rows, _ = find_form_rows(body, PPC, form)
        _, _, _, band, _ = split_rows(body, body.astype(np.float32) * 1.5, PPC, form)
        return len(rows) == len(bases) and [at(band, 2.2, b - 0.4) for b in bases] == list(range(len(bases)))

    whole = rows_at([5, 8, 11, 14, 17])
    code(whole, 2.0)
    assert found(whole, [2, 5, 8, 11, 14, 17])
    again = rows_at([5, 8, 11, 14, 17, 20], struck=8)  # the second row struck out, and written again under it
    code(again, 2.0)
    assert found(again, [2, 5, 8, 11, 14, 17, 20])
    fewer = rows_at([5, 8, 14, 17])  # the third row was not written; its place is empty
    code(fewer, 2.0)
    assert found(fewer, [2, 5, 8, 14, 17])
    assert found(rows_at([5, 8, 11, 14]), [5, 8, 11, 14])  # no page code: the top of the page was not in the photo
    # a system at the foot of a page that lacks a row: its two lines stay one row
    body, tall = a_form()
    body[:int(6.5 * PPC)] = False  # (the code and the first row are gone)
    rows, _ = find_form_rows(body, PPC, tall)
    assert len(rows) == 4


def test_ink_left_of_the_rows_and_at_the_edge_of_the_page_is_no_row():
    """Beside the fold a photo shows a strip of the facing page: what is left of its printed lines
    are short dashes down the left edge - between the rows, and further down than the last row,
    where three of them were three rows of a stranger's page.  A corner of the desk is no row."""
    body, form = a_form()
    for v in np.arange(3.0, 27.5, 1.0):
        if int(v * PPC) + 10 < body.shape[0]:
            box(body, 0.2, v, 0.5, 0.06)
    taller = paper(28)
    taller[:body.shape[0]] = body
    for v in (24.5, 25.5, 26.5):
        box(taller, 0.2, v, 0.5, 0.06)
    box(taller, 0.0, 0.0, 0.5, 0.3)  # the desk in the corner
    assert len(find_rows(taller, PPC)) > 6
    rows, _ = find_form_rows(taller, PPC, form)
    assert len(rows) == 6
    _, _, _, band, _ = split_rows(taller, taller.astype(np.float32) * 1.5, PPC, form)
    assert [at(band, 2.2, v) for v in (1.5, 4.5, 8.5, 12.5, 17.6, 20.5)] == [0, 1, 2, 3, 4, 5]


# ---- a prepared page keeps the way it was divided ----------------------------------------------------

@pytest.fixture()
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    yield libraries.create("Test")
    places.use(None)


def put_layer(place, page: str, body: np.ndarray) -> None:
    """The ink layer of a page, as if its photo had been read (see tests/inkpage.py)."""
    h, w = body.shape
    matte = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    colour = {"grid": [0.0, 1.0, 2.0], "dens": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.3], [1.0, 1.0, 0.6]]}
    place.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(place.cache / f"{page}.layer.npz", amount=(body * 1.2).astype(np.float16), matte=matte, body=body,
                        light=np.ones((h // 8 + 1, w // 8 + 1), np.float32),
                        meta=json.dumps(dict(colour=colour, u0=1.0, v0=2.0, ppc=PPC)))
    Image.new("RGB", (w // 4, h // 4), "white").save(place.cache / f"{page}.rect.jpg")
    making._write_photos(place, {**making.photos(place), page: f"{page}.jpg"})


def test_a_prepared_page_is_divided_again_the_way_it_was_divided(place, monkeypatch):
    """The lines of an alignment, and everything a user corrected by hand, name the rows and the
    pieces of ink of the page as it was divided.  A page prepared before pages of symbols were
    divided as forms must come out the same when it is divided again (a cut by hand in the
    window does that) - only a page that is prepared for the first time, or one nothing refers
    to yet, gets the rows of today."""
    from handwriter import harvest
    body, form = a_form()
    monkeypatch.setattr(harvest, "form_of", lambda name: form if name == "A7" else None)

    def way(page: str) -> int:
        return int(json.loads(str(np.load(place.cache / f"{page}.prep.npz")["meta"])).get("rows", 1))

    with making.working_on(place):
        # a page prepared in the days of one way for all pages: as rows of words, and nothing says so in its file
        monkeypatch.setattr(harvest, "ROWS_NOW", 1)
        put_layer(place, "A7", body)
        old = harvest.prepare_again("A7")
        monkeypatch.setattr(harvest, "ROWS_NOW", 2)
        assert way("A7") == 1 and harvest.rows_method("A7") == 1 and len(old.lines) > 6
        again = harvest.prepare_again("A7")  # (after a cut by hand, say)
        assert again.lines == old.lines and np.array_equal(again.labels, old.labels) and way("A7") == 1
        # ... until the page is analysed anew: nothing refers to its rows then
        new = harvest.prepare_again("A7", anew=True)
        assert len(new.lines) == 6 and way("A7") == 2 and harvest.rows_method("A7") == 2
        assert harvest.prepare_again("A7").lines == new.lines and way("A7") == 2  # ... and it stays a form from then on
        # a page that is prepared for the first time is divided the way of today
        put_layer(place, "A8", body)
        assert harvest.rows_method("A8") == 2  # (no prepared page yet)
        monkeypatch.setattr(harvest, "form_of", lambda name: form)
        assert len(harvest.prepare_again("A8").lines) == 6 and way("A8") == 2
        # a page of words is divided as it always was, and its file is as it always was
        monkeypatch.setattr(harvest, "form_of", lambda name: None)
        put_layer(place, "W2", body)
        assert len(harvest.prepare_again("W2").lines) == len(old.lines) and way("W2") == 2


def test_the_template_says_what_the_rows_of_a_page_of_symbols_are():
    from handwriter import harvest
    form = harvest.form_of("A7")
    assert form is not None and len(form) == 10 and form[0][0] == 3 and all(3 <= step <= 6 for step, _ in form)
    assert all(1.0 < tall < 6.5 for _, tall in form) and form[8][1] > 2.5  # (a row of sums with their limits is a tall one)
    assert harvest.form_of("W2") is None and harvest.form_of("W1") is None  # pages of words
    assert harvest.form_of("X9") is None  # a page the template does not have


def test_pale_ink_before_the_rows_is_the_shadow_of_the_printed_lines_and_no_writing():
    """Beside the fold the printed lines lie in shadow: faint dashes, a cell long, right in front
    of the first symbol of a row.  They were given to that symbol - on a stranger's page of
    integrals eight first symbols had a dash before them and would have been written with it."""
    from types import SimpleNamespace as Piece
    from tools.template_math import left_of_the_rows
    comps, rows_of = {}, {}

    def put(number, row, x0, x1, peak=2.4, area=2000):
        comps[number] = Piece(x0=x0 * PPC, x1=x1 * PPC, area=area, peak=peak)
        rows_of[number] = row
    put(1, 0, 3.0, 3.8)  # the page code
    for row in (1, 2, 3, 4):  # four rows that begin three cells from the edge
        put(10 * row, row, 3.0, 3.6)
        put(10 * row + 1, row, 4.6, 5.2)
    put(50, 1, 2.0, 2.9, peak=0.55, area=480)  # a faint dash that ends just before the first symbol
    put(51, 2, 0.4, 1.0, peak=0.6, area=300)  # another, far left
    put(52, 3, 0.5, 1.2, peak=2.3, area=900)  # a staple: dark, but far from the rows
    put(53, 4, 2.1, 2.8, peak=2.2, area=700)  # a symbol written before the usual start of a row: dark - writing
    put(54, 4, 3.9, 4.4, peak=0.6, area=300)  # pale ink INSIDE a row (a light stroke of the pen): writing
    assert left_of_the_rows(comps, rows_of, PPC) == {50, 51, 52}
    # with fewer than three rows nothing is known about where rows begin
    few = {k: v for k, v in rows_of.items() if v <= 2}
    assert left_of_the_rows(comps, few, PPC) == set()


def test_a_doubt_about_a_symbol_says_which_symbol_and_what_about_it():
    """The window said "4: ? cost 1.0 (2 blobs for 1 symbols)" of a «4» written in two strokes and
    "p_i: ? cost 0.8 (3 blobs for 2 symbols)" of an index that stands a little high (user,
    2026-12-18: "tell me what the program is unsure about in that row").  The reason is read off
    the way the ink was dealt out - the price and the dealing are what they were."""
    from types import SimpleNamespace as Piece
    from tools.template_math import Blob, assign_item, deal, item_syms, match_item, order

    def blobs(*boxes):  # (x0, y0, x1, y1) in cells
        comps = {i + 1: Piece(x0=int(b[0] * PPC), y0=int(b[1] * PPC), x1=int(b[2] * PPC), y1=int(b[3] * PPC), area=900) for i, b in enumerate(boxes)}
        prep = Piece(comps=comps, ppc=PPC)
        return [Blob(prep, i) for i in comps]
    vc = 5.0  # the middle of the row's writing
    # a «4» in two strokes that do not touch
    _, syms = item_syms("4", True)
    four = blobs((1.0, 4.4, 1.3, 5.2), (1.35, 4.5, 1.6, 5.6))
    assert assign_item(syms, four, vc) == 1.0 and syms[0].blobs == [1, 2]
    assert syms[0].doubt == ["«4» is in 2 pieces of ink (usually 1)"]
    # ... in one piece: no price, no doubt
    assert assign_item(syms, four[:1], vc) == 0.0 and syms[0].doubt == []
    # p with an index i - its stem and its dot - that stands high: the middle of its ink over the middle of the row
    _, syms = item_syms("p_i", True)
    high = blobs((1.0, 4.6, 1.5, 5.9), (1.7, 4.75, 1.85, 5.25), (1.7, 4.45, 1.85, 4.6))
    cost = assign_item(syms, high, vc)
    assert 0.5 < cost < 1.5 and [sorted(s.blobs) for s in syms] == [[1], [2, 3]]
    assert [s.doubt for s in syms] == [[], ["the index «i» stands higher than an index usually does"]]
    assert cost == deal(syms, order(high), vc)[0]  # (the price is the price of the dealing)
    # ... standing where an index stands: nothing to say
    low = blobs((1.0, 4.6, 1.5, 5.9), (1.7, 5.15, 1.85, 5.65), (1.7, 4.85, 1.85, 5.0))
    assert assign_item(syms, low, vc) == 0.0 and all(s.doubt == [] for s in syms)
    # two letters that ran into each other: one piece of ink for both
    _, syms = item_syms("ab", True)
    assert assign_item(syms, blobs((1.0, 4.5, 2.0, 5.4)), vc) == 1.5 and [s.blobs for s in syms] == [[1], [1]]
    assert syms[0].doubt == [] and "«b» has no ink of its own: it touches the symbol before it" in syms[1].doubt[0]
    # a comma that hangs in the air
    _, syms = item_syms("0{,}1", True)
    air = blobs((1.0, 4.5, 1.4, 5.4), (1.5, 4.6, 1.6, 4.8), (1.7, 4.5, 2.0, 5.4))
    assert assign_item(syms, air, vc) > 0.5 and syms[1].doubt == ["the comma stands higher than it usually does"]
    # a function name is one piece: nothing is doubted in it
    _, syms = item_syms("\\sin", True)
    assert assign_item(syms, blobs((1.0, 4.5, 1.3, 5.4), (1.4, 4.3, 1.5, 5.4), (1.6, 4.5, 2.0, 5.4)), vc) == 0.0
    assert all(s.doubt == [] for s in syms) and all(s.blobs == [1, 2, 3] for s in syms)
    # an item with a structure (a fraction): the bar found, an «=» in one piece where it is usually two
    clean, syms = item_syms("\\frac{1}{2} = x", True)
    frac = blobs((1.0, 4.95, 1.8, 5.05), (1.25, 4.0, 1.5, 4.8), (1.25, 5.2, 1.55, 6.0), (2.2, 4.85, 2.7, 5.15), (3.1, 4.6, 3.6, 5.4))
    cost = match_item(clean, syms, frac)
    said = [d for s in syms for d in s.doubt]
    assert cost == 0.5 and said == ["«=» is in 1 piece of ink (usually 2)"]


def test_a_table_is_read_as_a_table_and_its_rule_is_no_strike():
    """A row of the template that is a table (F2, F3): "the whole row is grey, nothing is detected
    ... looks crossed out (one stroke through the whole row): it was left out ... but it's a table,
    not a crossed-out row" (user, 2026-12-17).  The strokes that rule it are found and are no
    writing; where they stand says which cell a piece of ink is in, the top row first."""
    from types import SimpleNamespace as Piece
    from tools.template_math import Blob, crossed_out, table_items

    def page(rules: str):
        """A table of two rows and four columns, 9 cells wide; ``rules``: how it is ruled."""
        labels = np.zeros((7 * PPC, 12 * PPC), np.int32)
        comps: dict[int, Piece] = {}

        def ink(number: int, x0: int, y0: int, x1: int, y1: int) -> None:
            labels[y0:y1, x0:x1] = number
            old = comps.get(number)
            if old is not None:
                x0, y0, x1, y1 = min(x0, old.x0), min(y0, old.y0), max(x1, old.x1), max(y1, old.y1)
            comps[number] = Piece(x0=x0, y0=y0, x1=x1, y1=y1, area=int((labels == number).sum()))
        cells = {}
        number = 10
        for r, y in enumerate((170, 520)):  # the two rows of cells: something like «x_i», then three numbers
            for c, x in enumerate((180, 480, 760, 1040)):
                cells[(r, c)] = [number + 1, number + 2]
                ink(number + 1, x, y, x + 70, y + 110)  # a letter or a digit ...
                ink(number + 2, x + 95, y + (60 if c == 0 else 85), x + 115, y + (130 if c == 0 else 125))  # ... its index, or a comma
                if r == 1 and c:  # (0,1: a second digit behind the comma)
                    ink(number + 3, x + 135, y, x + 190, y + 110)
                    cells[(r, c)].append(number + 3)
                number += 10
        across = lambda n: [ink(n, x, 395 + (x - 120) // 45, x + 15, 403 + (x - 120) // 45) for x in range(120, 1290, 15)]  # (not level: 26 px lower at its end)
        down = lambda n, x, top=110, foot=700: ink(n, x, top, x + 8, foot)
        if rules == "grid":  # the strokes touch: ONE piece of ink
            across(1)
            for x in (400, 690, 970):
                down(1, x)
        elif rules == "strokes":  # seven strokes that do not touch: the columns are parted row by row
            across(1)
            for k, x in enumerate((400, 690, 970)):
                down(2 + k, x, 110, 380)
                down(5 + k, x, 440, 700)
        elif rules == "frame":  # the grid, and a frame round the table
            across(1)
            for x in (400, 690, 970, 110, 1290):
                down(1, x)
            for y in (100, 700):
                ink(1, 110, y, 1298, y + 8)
        elif rules == "one":  # only the stroke between the two rows
            across(1)
        prep = Piece(labels=labels, comps=comps, ppc=PPC)
        return prep, [Blob(prep, i) for i in sorted(comps)], cells

    for rules, strokes in (("grid", [1]), ("strokes", [1, 2, 3, 4, 5, 6, 7]), ("frame", [1]), ("one", [1])):
        prep, blobs, cells = page(rules)
        assert crossed_out(blobs, 8), rules  # (the rule IS one stroke through the whole row: what the table was taken for)
        read = table_items(prep, blobs, 2, 4)
        assert read is not None, rules
        items, found, stands = read
        assert sorted(found) == strokes, rules
        assert [sorted(b.id for b in it) for it in items] == [cells[(r, c)] for r in (0, 1) for c in range(4)], rules
        assert abs(stands[0] - 225 / PPC) < 0.05 and abs(stands[1] - 575 / PPC) < 0.05  # the line of each row of cells: the middle of its writing
    # fewer pieces of ink than cells: no table can be read
    prep, blobs, cells = page("grid")
    assert table_items(prep, [b for b in blobs if b.id in (1, 11, 12, 21, 22)], 2, 4) is None
