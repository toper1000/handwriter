"""The ink of a glyph edited in the window (``handwriter/glyphedit.py``: what is drawn and erased;
``fixing.put_ink`` / ``take_ink_back`` / ``apply_edits``: how it is kept and applied).

"Besides erasing, you should be able to draw missing ink onto a glyph.  It has to look like the
real ink of that glyph: the same colour, the same stroke thickness, the same texture.  It must
not look like a pasted-on patch" (user, 2026-12-13) - and what is saved should count without
"Build library".  The glyphs here come from no photo (``tests/inkwords.py``)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from handwriter import fixing, glyphedit as ge, libraries, places
from handwriter.build import words_into_letters
from handwriter.library import EDITED, Library
from handwriter.wordsynth import WordSynth, as_seen
import inkwords

WORDS = ["лошл", "шолош", "ололо", "ошло", "шошл", "лол", "шоло", "олол", "лошош", "ошошо"]  # none is in the library
ROOM = ge.ROOM


@pytest.fixture()
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    place = libraries.create("Test")
    places.use(place)
    yield place
    places.use(None)


def build(place) -> Library:
    """"Build library", as far as the written words go - with what the user did to their ink."""
    lib = inkwords.library()
    words_into_letters(lib, [])
    assert fixing.apply_edits(lib, place) == []
    lib.save(place.library)
    return Library.load(place.library)


def write(lib: Library, seed: int = 3) -> tuple[list, float]:
    synth = WordSynth(lib, np.random.default_rng(seed))
    made = [synth.make(w)[0] for w in WORDS]
    assert all(g is not None for g in made)
    return made, float(synth.rng.random())


def pieces(made: list) -> list:
    return [[tuple(u[1:]) for u in g.meta["units"]] for g in made]


def word(lib: Library, origin: str):
    return next(g for g in lib.glyphs if g.origin == origin)


def ink_of(a: np.ndarray) -> np.ndarray:
    return a > 0.25


# ---- what is drawn and erased ------------------------------------------------------------------------

def test_the_strokes_of_a_glyph_are_measured_and_followed():
    g = inkwords.word("шолош", "W3/L1/0")
    like = ge.strokes_of(g.a)
    assert like.measured >= 50 and abs(like.width - inkwords.PEN) <= 2.0 and 1.2 <= like.core <= 1.6
    assert np.isclose(like.profile.max(), 1.0) and like.profile[0] < 0.05 and like.profile[-1] < 0.05
    lines = ge.trace(g.a)
    assert len(lines) >= 5 and max(len(p) for p, _, _ in lines) >= 40
    for pts, _, _ in lines:  # every line runs on ink, about a pixel a step
        step = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        assert 0.3 < np.median(step) < 1.6
        on = [g.a[int(round(y)), int(round(x))] for x, y in pts[2:-2]]
        assert np.mean(np.asarray(on) > 0.4) > 0.9
    # a dot: nothing to measure - the usual stroke of a ball pen
    dot = np.zeros((20, 20), np.float32)
    dot[8:12, 8:12] = 1.4
    assert ge.strokes_of(dot).measured == 0 and 4.0 < ge.strokes_of(dot).width < 8.0


def test_drawn_ink_is_made_of_the_glyph_s_own_strokes():
    g = inkwords.word("шолош", "W3/L1/0")
    like = ge.strokes_of(g.a)
    ribbons = ge.Ribbons.for_glyph(g.a)
    assert ribbons.real and ribbons.own >= ge.ENOUGH and ribbons.length >= ge.ENOUGH
    assert all(b.shape[0] == 2 * ge.R + 1 and b.shape[1] >= 24 for b in ribbons.bodies) and ribbons.starts and ribbons.ends
    assert all(0.8 < float(np.median(b.max(0))) < 1.25 for b in ribbons.bodies)  # one level of ink
    sheet = ge.Sheet(g.a, ribbons, seed=5)
    # a stroke under the word, on clear paper: 120 px, drawn in eleven movements of the mouse
    y = g.oy + ROOM + 22
    xs = np.linspace(ROOM + 30, ROOM + 150, 12)
    sheet.press("draw", xs[0], y)
    seen = []
    for x in xs[1:]:
        sheet.move(x, y + 0.6 * np.sin(x / 9.0))
        seen.append(sheet.a.copy())
    assert sheet.busy and sheet.release() and not sheet.busy
    drawn = sheet.a - sheet.start
    assert np.array_equal(sheet.a[:y - 14], sheet.start[:y - 14])  # (nothing else was touched)
    made = ge.strokes_of(drawn)
    # as wide and as dark as the strokes of the glyph - it IS their ink
    assert made.measured > 30 and abs(made.width - like.width) < 0.25 * like.width and abs(made.core - like.core) < 0.2 * like.core
    cols = np.nonzero(ink_of(drawn).any(0))[0]
    assert abs(cols.min() - xs[0]) <= 4 and abs(cols.max() - xs[-1]) <= 4
    # ... with a beginning and an end of its own: the ink fades towards both
    row = drawn[y - 6: y + 7]
    assert row[:, cols.min(): cols.min() + 3].max() < row[:, cols.min() + 20: cols.max() - 20].max()
    # while it was drawn, the ink that lay behind the pen did not change under the hand
    first, last = seen[4], seen[-1]
    still = slice(int(xs[0]) + 4, int(xs[4]) - 34)
    assert np.allclose(first[:, still], last[:, still], atol=1e-5)


def test_a_stroke_that_goes_on_from_ink_has_no_blob_and_ink_on_ink_adds_little():
    g = inkwords.word("шолош", "W3/L1/0")
    sheet = ge.Sheet(g.a, seed=2)
    like = sheet.like
    # the foot of the first letter: on its ink, and from there 40 px down onto clear paper
    ys, xs = np.nonzero(sheet.a[:, ROOM: ROOM + 60] > 0.8 * like.core)
    k = int(np.argmax(ys))
    x0, y0 = float(xs[k] + ROOM), float(ys[k] - 2)
    sheet.press("draw", x0, y0)
    for t in np.linspace(0.1, 1.0, 10):
        sheet.move(x0 + 6 * t, y0 + 44 * t)
    sheet.release()
    part = sheet.a[int(y0) - 6: int(y0) + 7, int(x0) - 8: int(x0) + 9]
    before = sheet.start[int(y0) - 6: int(y0) + 7, int(x0) - 8: int(x0) + 9]
    assert part.max() <= max(1.3 * like.core, float(before.max())) + 1e-6  # no knot where it leaves the letter
    assert (sheet.a >= sheet.start - 1e-6).all()  # (drawing takes nothing away)
    below = sheet.a[int(y0) + 20: int(y0) + 40] - sheet.start[int(y0) + 20: int(y0) + 40]
    assert below.max() > 0.7 * like.core  # ... and it is a full stroke on the paper below
    # a single click: a dot about as wide as a stroke
    sheet.press("draw", ROOM + 200.0, 20.0)
    sheet.release()
    dot = ink_of(sheet.a[:40] - sheet.start[:40])
    assert 6 <= dot.sum() <= 12 * like.width ** 2 / 4


def test_the_eraser_takes_ink_away_and_every_step_can_be_taken_back():
    g = inkwords.word("шолош", "W3/L1/0")
    sheet = ge.Sheet(g.a, seed=1)
    a0 = sheet.a.copy()
    assert not sheet.changed and not sheet.undo() and not sheet.redo()
    cols = np.nonzero(ink_of(a0).any(0))[0]
    x, y = float(cols.min() + 30), float(g.oy + ROOM - 30)
    sheet.press("erase", x, y, size=24)
    sheet.move(x + 40, y)
    assert sheet.release() and sheet.changed
    a1 = sheet.a.copy()
    assert a1[int(y), int(x): int(x) + 40].max() < 1e-6 and (a1 <= a0 + 1e-6).all()
    assert np.array_equal(a1[:int(y) - 16], a0[:int(y) - 16]) and np.array_equal(a1[int(y) + 17:], a0[int(y) + 17:])
    rim = a1[int(y) - 14: int(y) + 15, int(x): int(x) + 40]  # the rim of what is left is soft: no step from ink to nothing
    assert ((rim > 0.05) & (rim < 0.6 * sheet.like.core)).sum() > 20
    sheet.press("draw", x, y + 60.0)
    sheet.move(x + 50, y + 62.0)
    sheet.release()
    a2 = sheet.a.copy()
    assert not np.array_equal(a2, a1) and len(sheet.past) == 2
    assert sheet.undo() and np.array_equal(sheet.a, a1) and sheet.undo() and np.array_equal(sheet.a, a0) and not sheet.changed
    assert not sheet.undo() and sheet.redo() and np.array_equal(sheet.a, a1) and sheet.redo() and np.array_equal(sheet.a, a2)
    assert not sheet.redo() and sheet.undo()
    ys, xs = np.nonzero(sheet.a > 1.0)
    sheet.press("erase", float(xs[0]), float(ys[0]), size=10)  # a new step: what was taken back cannot come again
    assert sheet.release() and not sheet.redo()
    # a movement of the mouse that changes nothing is no step
    n = len(sheet.past)
    sheet.press("erase", 3.0, 3.0, size=4)
    assert not sheet.release() and len(sheet.past) == n
    # "as it was when the editing began" is a step too, and can be taken back
    kept = sheet.a.copy()
    assert sheet.start_over() and np.array_equal(sheet.a, a0) and sheet.undo() and np.array_equal(sheet.a, kept)


def test_what_is_saved_is_the_glyph_s_picture_larger_only_where_ink_was_drawn_past_it():
    g = inkwords.word("оло", "W3/L1/0")
    sheet = ge.Sheet(g.a, seed=4)
    ink, dx, dy = sheet.result()
    assert (dx, dy) == (0, 0) and np.array_equal(ink, g.a)
    h, w = g.a.shape
    ys, xs = np.nonzero(g.a > 1.0)
    sheet.press("erase", ROOM + float(xs[len(xs) // 2]), ROOM + float(ys[len(xs) // 2]), size=20)
    sheet.release()
    ink, dx, dy = sheet.result()
    assert (dx, dy) == (0, 0) and ink.shape == g.a.shape and ink.sum() < g.a.sum()
    # a tail drawn out of the picture to the left and below it
    sheet.press("draw", ROOM + 30.0, ROOM + h - 20.0)
    sheet.move(ROOM - 20.0, ROOM + h + 20.0)
    sheet.release()
    ink, dx, dy = sheet.result()
    assert dx >= 20 and dy == 0 and ink.shape[1] == w + dx and ink.shape[0] > h
    assert np.array_equal(ink[dy: dy + h, dx + 60: dx + w], sheet.a[ROOM: ROOM + h, ROOM + 60: ROOM + w])
    # the glyph as it was written comes back into the picture of today
    assert sheet.start_over(g.a) and np.array_equal(sheet.result()[0], g.a)


def test_a_library_without_a_stroke_to_take_still_draws():
    dot = np.zeros((24, 24), np.float32)
    dot[9:14, 9:14] = 1.4
    ribbons = ge.Ribbons.for_glyph(dot)
    assert not ribbons.real and ribbons.bodies and ribbons.starts and ribbons.ends
    sheet = ge.Sheet(dot, ribbons)
    sheet.press("draw", ROOM + 2.0, ROOM + 20.0)
    sheet.move(ROOM + 22.0, ROOM + 21.0)
    assert sheet.release() and (sheet.a - sheet.start).max() > 0.7 * sheet.like.core
    # ... and a glyph with too little stroke of its own borrows from the glyphs beside it
    near = [inkwords.word("шолош", "W3/L1/1").a]
    borrowed = ge.Ribbons.for_glyph(dot, near=near)
    assert borrowed.real and borrowed.own == 0 and borrowed.length >= ge.ENOUGH
    # ... made as wide as its own stroke when it is drawn with (the neighbour's pen was half as wide again)
    body = borrowed.body(np.random.default_rng(0), 300)
    across = np.arange(-ge.R, ge.R + 1.0)
    assert abs(ge._width(np.median(body / np.maximum(body.max(0), 1e-3), 1), across) - borrowed.width) < 1.5
    assert abs(ge._width(np.median(borrowed.bodies[0] / np.maximum(borrowed.bodies[0].max(0), 1e-3), 1), across) - inkwords.PEN) < 2.0


def test_a_stroke_is_drawn_with_ink_like_the_ink_it_goes_on_from():
    """His strokes differ: a heavy downstroke is dark and wide, a hairline pale and thin.  A
    reader found drawn ink by that - "smooth, dark" beside a pale ragged stroke.  A stroke that
    goes on from a hairline is drawn with what the glyph has of hairlines."""
    import cv2
    a = np.zeros((150, 420), np.float32)
    cv2.line(a, (20, 40), (300, 44), 1.0, 11, cv2.LINE_AA)   # a heavy stroke ...
    thin = np.zeros_like(a)
    cv2.line(thin, (20, 110), (300, 106), 1.0, 5, cv2.LINE_AA)  # ... and a hairline, half as dark
    rng = np.random.default_rng(3)
    grain = 1.0 + 0.2 * cv2.GaussianBlur(rng.normal(0, 1, a.shape).astype(np.float32), (0, 0), 1.0)
    a = cv2.GaussianBlur((1.6 * a + 0.8 * thin) * grain, (0, 0), 0.9)
    ribbons = ge.Ribbons.for_glyph(a)
    kinds = np.asarray(ribbons.kinds["bodies"])
    assert kinds[:, 0].max() > 1.3 and kinds[:, 0].min() < 0.9 and kinds[:, 1].max() > 1.6 * kinds[:, 1].min()  # both are there
    pale = ribbons._alike("bodies", 0.75, 5.0)
    dark = ribbons._alike("bodies", 1.6, 11.0)
    assert kinds[int(np.argmax(pale)), 0] < 0.9 and kinds[int(np.argmax(dark)), 0] > 1.3
    assert pale[kinds[:, 0] < 0.9].sum() > 0.95 and dark[kinds[:, 0] > 1.3].sum() > 0.95

    def on_from(x: float, y: float) -> ge.Strokes:
        sheet = ge.Sheet(a, ribbons, seed=6)
        sheet.press("draw", ROOM + x, ROOM + y)
        for k in range(1, 12):
            sheet.move(ROOM + x + 9 * k, ROOM + y - 0.13 * k)
        sheet.release()
        drawn = (sheet.a - sheet.start)[:, ROOM + int(x) + 20:]  # (what lies on paper, past the end of the old stroke)
        return ge.strokes_of(drawn)
    heavy, hair = on_from(296, 44), on_from(296, 106)
    assert heavy.measured > 20 and hair.measured > 20
    # each goes on as what it was - measured the way the two written strokes are measured
    was_heavy, was_hair = ge.strokes_of(np.where(np.arange(150)[:, None] < 75, a, 0.0)), ge.strokes_of(np.where(np.arange(150)[:, None] >= 75, a, 0.0))
    assert was_heavy.core > 1.8 * was_hair.core and was_heavy.width > 1.6 * was_hair.width
    assert abs(heavy.width - was_heavy.width) < 1.5 and abs(hair.width - was_hair.width) < 1.5
    assert abs(heavy.core - was_heavy.core) < 0.2 * was_heavy.core and abs(hair.core - was_hair.core) < 0.2 * was_hair.core


# ---- how it is kept and applied ----------------------------------------------------------------------

def edited(g, erase=None, draw=None, seed: int = 1):
    """(ink, at) of the glyph ``g`` with a stroke of the eraser and / or of the pen (points in
    the glyph's own picture)."""
    sheet = ge.Sheet(g.a, seed=seed)
    for tool, way, size in (("erase", erase, 22), ("draw", draw, 1.0)):
        if way:
            sheet.press(tool, way[0][0] + ROOM, way[0][1] + ROOM, size=size)
            for x, y in way[1:]:
                sheet.move(x + ROOM, y + ROOM)
            sheet.release()
    ink, dx, dy = sheet.result()
    return ink, (dx, dy)


def test_ink_edited_in_the_window_is_in_the_built_library_at_once_and_a_build_writes_the_same(place):
    lib = build(place)
    index, ink_file, side = place.library / "index.json", place.library / "ink.npz", place.library / EDITED
    start = index.read_bytes(), ink_file.read_bytes()
    assert not side.exists()
    A, next_a = write(lib)
    x = "W3/L3/1"  # «шолол»: pieces of it are in five of the words
    g = word(lib, x)
    cols = np.nonzero(ink_of(g.a).any(0))[0]
    # the first stem of its first letter rubbed out (it leans: its head stands 36 px right of its
    # foot), and a tail drawn under its last letter, out of the picture
    h = g.a.shape[0]
    ink, at = edited(g, erase=[(cols.min() + 4, g.oy - 2), (cols.min() + 22, g.oy - 38), (cols.min() + 42, g.oy - 76)],
                     draw=[(cols.max() - 12, g.oy - 6), (cols.max() - 6, g.oy + 10), (cols.max() + 2, h + 14)])
    assert at == (0, 0) and ink.shape[0] > h
    got = fixing.put_ink(place, x, ink, g.a, at)
    assert got is not None and side.exists() and (place.harvest / "edits" / "W3_L3_1.npz").exists()
    assert ink_file.read_bytes() == start[1]  # (the large file of ink is not written for one glyph)
    saved = json.loads(index.read_text(encoding="utf-8"))
    after = Library.load(place.library)
    e = word(after, x)
    assert np.allclose(e.a, ink, atol=2e-4) and np.allclose(e.was, g.a, atol=2e-4)
    assert e.meta["as_written"] == [g.ox, g.oy, g.w, g.asc, g.desc]
    assert e.ox > g.ox and e.w < g.w and e.desc > g.desc and e.asc == g.asc and e.oy == g.oy  # the box follows the ink
    assert e.cuts == g.cuts and e.meta["cut_from"] < 0  # ... and the cuts stay where they were put, in the picture
    from handwriter.wordcut import ink_span, prepare_word
    assert prepare_word(e).x0 == prepare_word(g).x0 and ink_span(prepare_word(e).up)[0] > ink_span(prepare_word(g).up)[0]
    # the word goes on being chosen as it was written: every word from the pieces it had
    assert as_seen(e) is not None and np.array_equal(as_seen(e).a, e.was) and as_seen(e).ox == g.ox and "cut_from" not in as_seen(e).meta
    B, next_b = write(after)
    assert pieces(B) == pieces(A) and next_b == next_a
    using = [i for i, p in enumerate(pieces(A)) if any(u[0] == x for u in p)]
    assert using and all(np.array_equal(a.a, b.a) for i, (a, b) in enumerate(zip(A, B)) if i not in using)
    assert any(not np.array_equal(A[i].a, B[i].a) for i in using)  # ... written with the ink as it is now
    # BUILD LIBRARY writes the same glyph: its entry, its picture, the words written with it
    built = build(place)
    b = word(built, x)
    assert np.array_equal(b.a, e.a) and np.array_equal(b.was, e.was)
    now = json.loads(index.read_text(encoding="utf-8"))
    assert now == saved
    assert side.exists() and set(np.load(side).files) == {"was_W3_L3_1"}  # (the picture itself is in ink.npz now)
    C, next_c = write(built)
    assert pieces(C) == pieces(B) and next_c == next_b and all(np.array_equal(p.a, q.a) for p, q in zip(B, C))
    # taken back at once: the library is the library of the beginning, byte for byte
    back = fixing.take_ink_back(place, x)
    assert back is not None and np.allclose(back.a, g.a, atol=2e-4) and back.was is None
    assert fixing.ink_edit(place, x) is None and fixing.take_ink_back(place, x) is None
    assert index.read_bytes() == start[0] and not list(place.library.glob("*.new*"))
    plain = Library.load(place.library)
    assert np.allclose(word(plain, x).a, g.a, atol=2e-4) and word(plain, x).was is None
    build(place)
    assert (index.read_bytes(), ink_file.read_bytes()) == start and not side.exists()


def test_a_symbol_s_ink_is_edited_and_a_stale_edit_is_said(place):
    lib = build(place)
    # (a "symbol": any glyph that is no word is treated alike - here a word glyph relabelled)
    g = word(lib, "W3/L1/0")
    ink, at = edited(g, draw=[(-20, g.oy - 10), (30, g.oy - 12)])  # a stroke that begins left of the picture
    assert at[0] >= 20 and at[1] == 0
    got = fixing.put_ink(place, g.origin, ink, g.a, at)
    e = word(Library.load(place.library), g.origin)
    assert e.a.shape == ink.shape and e.ox < g.ox + at[0] and e.w > g.w and e.oy == g.oy
    assert got.entry["ox"] == e.ox and got.entry["meta"]["as_written"][0] == g.ox
    # edited again, from where it is: the edit is counted from the glyph as it was WRITTEN
    kept = fixing.ink_edit(place, g.origin)
    ink2, at2 = edited(e, erase=[(at[0] + 100, e.oy - 30), (at[0] + 100, e.oy)])
    fixing.put_ink(place, g.origin, ink2, kept.was, (kept.at[0] + at2[0], kept.at[1] + at2[1]))
    again = fixing.ink_edit(place, g.origin)
    assert np.allclose(again.was, g.a, atol=2e-4) and again.at == at and again.ink.sum() < kept.ink.sum()
    assert word(Library.load(place.library), g.origin).meta["as_written"] == [g.ox, g.oy, g.w, g.asc, g.desc]
    # the page is analysed anew and the glyph is cut out of it differently: the edit is not
    # laid on another picture - the build says so and leaves the glyph as it is written
    fresh = inkwords.library()
    words_into_letters(fresh, [])
    other = word(fresh, g.origin)
    other.a = np.pad(other.a, ((0, 0), (0, 3)))
    assert fixing.apply_edits(fresh, place) == [g.origin] and "as_written" not in other.meta
    # no built library: recorded, and only a build can put it there
    import shutil
    shutil.rmtree(place.library)
    assert fixing.put_ink(place, "W3/L1/1", word(lib, "W3/L1/1").a * 0.5, word(lib, "W3/L1/1").a) is None
    assert fixing.ink_edit(place, "W3/L1/1") is not None


def test_ink_that_was_only_erased_with_an_older_version_is_still_applied(place):
    lib = build(place)
    g = word(lib, "W3/L1/2")
    mask = np.zeros(g.a.shape, bool)
    mask[:, :40] = True
    fixing.erase(place, g.origin, mask)
    built = build(place)
    m = word(built, g.origin)
    assert m.a[:, :40].max() == 0 and np.array_equal(m.a[:, 40:], g.a[:, 40:]) and "as_written" not in m.meta
    # edited further in the window: counted from the glyph as THAT build made it
    ink, at = edited(m, draw=[(10, m.oy + 14), (60, m.oy + 15)])
    assert fixing.put_ink(place, g.origin, ink, m.a, at) is not None
    again = word(build(place), g.origin)
    assert np.allclose(again.a, ink, atol=2e-4) and np.allclose(again.was, m.a, atol=2e-4)
