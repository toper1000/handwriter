"""A cut of a written word moved in the window (``fixing.set_cuts(exact=True)``, ``fixing.apply_cuts``,
``wordsynth.as_seen``, ``wordsynth.again``, ``review.word_again``).

A user saw a badly written word on a rendered page, mended the cut of one of its pieces, rendered
the page again with the same seed - and the word was written from OTHER pieces: he could not see
what he had done.  So: a cut moved in the window changes the ink that is taken, never the choice;
Save puts it into the built library at once; and the window shows the word as the next render
writes it.  The written words here come from no photo (``tests/inkwords.py``); what a build does
to them is the real code (``build.words_into_letters``)."""
from __future__ import annotations

import numpy as np
import pytest

from handwriter import fixing, libraries, places, review
from handwriter.build import words_into_letters
from handwriter.library import Library
from handwriter.wordsynth import WordSynth, again, as_seen
import inkwords

WORDS = ["лошл", "шолош", "ололо", "ошло", "шошл", "лол", "шоло", "олол", "лошош", "ошошо"]  # none is in the library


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
    """"Build library", as far as the written words go."""
    lib = inkwords.library()
    words_into_letters(lib, [])
    lib.save(place.library)
    return Library.load(place.library)


def write(lib: Library, seed: int = 3) -> tuple[list, float]:
    """The words written one after the other, as a render writes the words of a page - and the
    next number of the random generator (is it where it was?)."""
    synth = WordSynth(lib, np.random.default_rng(seed))
    made = [synth.make(w)[0] for w in WORDS]
    assert all(g is not None for g in made)
    return made, float(synth.rng.random())


def pieces(made: list) -> list:
    return [[tuple(u[1:]) for u in g.meta["units"]] for g in made]


def word(lib: Library, origin: str):
    return next(g for g in lib.glyphs if g.origin == origin)


def save(place, lib: Library, origin: str, cut: int, by: int) -> list[int]:
    """What Save does in the editor of a word's letters."""
    g = word(lib, origin)
    moved = list(g.cuts)
    moved[cut] += by
    fixing.set_cuts(place, origin, moved, g.text, exact=True)
    assert fixing.apply_cuts(place, origin) is not None
    return moved


@pytest.mark.parametrize("origin,cut,by", [("W3/L3/1", 1, 14), ("W3/L1/3", 0, -14), ("W3/L2/0", 0, 10)])
def test_a_cut_moved_in_the_window_changes_the_ink_never_the_choice(place, origin, cut, by):
    lib = build(place)
    assert all(as_seen(g) is None for g in lib.glyphs)  # (nobody moved a cut: no word is read as it was "before")
    A, next_a = write(lib)
    was = list(word(lib, origin).cuts)
    moved = save(place, lib, origin, cut, by)
    after = Library.load(place.library)
    g = word(after, origin)
    assert g.cuts == moved and g.meta["cuts"] == "hand" and g.meta["seen"]["cuts"] == was and as_seen(g).cuts == was
    B, next_b = write(after)
    assert pieces(B) == pieces(A) and next_b == next_a  # every word from the pieces it had; the generator where it was
    using = [i for i, p in enumerate(pieces(A)) if any(u[0] == origin for u in p)]
    assert using and all(np.array_equal(a.a, b.a) for i, (a, b) in enumerate(zip(A, B)) if i not in using)
    assert any(not np.array_equal(A[i].a, B[i].a) for i in using)  # ... and the cut is seen in the words that use it
    # Without the memory of how the word was cut - as it was until this was written - other pieces
    # are the cheapest: what the user ran into.  (The fit of the new cuts, as a build gives it.)
    old = Library.load(place.library)
    words_into_letters(old, [])
    for h in old.glyphs:
        h.meta.pop("seen", None)
    assert pieces(write(old)[0]) != pieces(A)


def test_the_planner_reads_the_word_as_it_was_and_the_ink_is_taken_as_it_is(place):
    lib = build(place)
    moved = save(place, lib, "W3/L3/1", 1, 14)
    was = list(word(lib, "W3/L3/1").cuts)
    synth = WordSynth(Library.load(place.library), np.random.default_rng(0))
    s = next(s for s in synth.sources if s.g.origin == "W3/L3/1")
    assert s.seen is not s and s.seen.g.cuts == was and s.g.cuts == moved and s.seen.index == s.index
    assert s.edges != s.seen.edges and s.seen.fit == word(lib, "W3/L3/1").meta["fit"]
    assert all(t.seen is t for t in synth.sources if t is not s)


def test_save_writes_into_the_library_what_the_next_build_writes(place):
    """Save needs no "Build library": what it puts into index.json is what a build puts there, as
    far as a render reads it - words written after the one are the words written after the other."""
    import json
    lib = build(place)
    index = place.library / "index.json"
    start = index.read_bytes()
    save(place, lib, "W3/L3/1", 1, 14)
    save(place, lib, "W3/L1/3", 0, -14)
    save(place, lib, "W3/L1/3", 0, -10)  # (moved once more: "before" stays what it was before the first)
    fixing.set_cuts(place, "W3/L2/0", [-1], "олош", exact=True)  # "Do not take this word apart"
    assert fixing.apply_cuts(place, "W3/L2/0") is not None
    text = (place.harvest / "wordcuts.txt").read_text(encoding="utf-8")
    assert text.count("#seen# ") == 3 and "#seen# W3/L1/3: " + " ".join(map(str, word(lib, "W3/L1/3").cuts)) in text
    saved = json.loads(index.read_text(encoding="utf-8"))
    after_save = Library.load(place.library)
    A = write(after_save)
    assert word(after_save, "W3/L2/0").meta["cuts"] == "bad" and word(after_save, "W3/L2/0").cuts == []
    built = build(place)  # Build library, with what the file says now
    B = write(built)
    assert pieces(A[0]) == pieces(B[0]) and A[1] == B[1] and all(np.array_equal(a.a, b.a) for a, b in zip(A[0], B[0]))
    now = json.loads(index.read_text(encoding="utf-8"))
    for a, b in zip(saved["glyphs"], now["glyphs"]):
        if a["origin"] in ("W3/L3/1", "W3/L1/3", "W3/L2/0"):
            # (how well the letters fit their kind at the new cuts, which of them have no ink there:
            # only a build works that out, and no render reads it of such a word)
            only_built = {k: v for k, v in b["meta"].items() if k not in ("fit", "starved")}
            assert a["cuts"] == b["cuts"] and a["meta"] == only_built and a["meta"]["seen"]["how"] == "auto", a["origin"]
        else:
            assert a == b, a["origin"]
    # taken back, one after the other: the library is the one of the beginning, byte for byte
    for origin in ("W3/L3/1", "W3/L1/3", "W3/L2/0"):
        assert fixing.restore_cuts(place, origin) and fixing.apply_cuts(place, origin) is not None
    assert fixing.cuts_by_hand(place) == {} and "#seen#" not in (place.harvest / "wordcuts.txt").read_text(encoding="utf-8")
    assert json.loads(index.read_text(encoding="utf-8")) == json.loads(start.decode("utf-8"))
    build(place)
    assert index.read_bytes() == start


def test_what_only_a_build_can_do_is_left_to_the_build(place):
    """Cuts given to a word the library has none of (nothing says how it was chosen: it was not),
    and cuts taken back that were set before the library knew what the word was like before."""
    f = place.harvest / "wordcuts.txt"
    x = "W3/L2/0"
    f.write_text(f"{x}: -1  # not to be taken apart\n", encoding="utf-8")
    lib = build(place)
    index = place.library / "index.json"
    start = index.read_bytes()
    assert word(lib, x).meta["cuts"] == "bad"
    fixing.set_cuts(place, x, [68, 150, 232], "олош", exact=True)
    assert "#seen#" not in f.read_text(encoding="utf-8") and fixing.apply_cuts(place, x) is None and index.read_bytes() == start
    lib = build(place)
    assert word(lib, x).cuts == [68, 150, 232] and "seen" not in word(lib, x).meta
    # ... set in the window before (no "#seen#" line), built; taken back: the program has to cut the word anew
    y = "W3/L3/1"
    f.write_text(f"{y}: exact 102 190 266 347   # by the user шолол\n", encoding="utf-8")
    lib = build(place)
    start = index.read_bytes()
    assert word(lib, y).cuts == [102, 190, 266, 347] and "seen" not in word(lib, y).meta
    assert fixing.restore_cuts(place, y) and fixing.apply_cuts(place, y) is None and index.read_bytes() == start
    # moved again instead: "before" is what he had set then - and that cannot be taken back at once either
    f.write_text(f"{y}: exact 102 190 266 347   # by the user шолол\n", encoding="utf-8")
    fixing.set_cuts(place, y, [102, 180, 266, 347], "шолол", exact=True)
    assert f"#seen# {y}: exact 102 190 266 347" in f.read_text(encoding="utf-8")
    d = fixing.apply_cuts(place, y)
    assert d["cuts"] == [102, 180, 266, 347] and d["meta"]["seen"]["how"] == "user" and d["meta"]["seen"]["cuts"] == [102, 190, 266, 347]
    after = index.read_bytes()
    assert fixing.restore_cuts(place, y) and fixing.apply_cuts(place, y) is None and index.read_bytes() == after
    # cuts that are no cuts of the word: the build says so, nothing is written
    fixing.set_cuts(place, "W3/L1/0", [150, 68], "оло", exact=True)
    assert fixing.apply_cuts(place, "W3/L1/0") is None and index.read_bytes() == after
    assert fixing.apply_cuts(place, "W9/L9/9") is None


def test_the_word_is_shown_as_the_next_render_writes_it(place):
    """``wordsynth.again`` / ``review.word_again``: a word of a rendered page put together once
    more - the same ink while nothing was moved; with a cut moved, the ink the render then takes."""
    lib = build(place)
    A, _ = write(lib)
    for g in A:
        assert np.array_equal(again(lib, g).a, g.a), g.text
    origin = "W3/L3/1"
    was = list(word(lib, origin).cuts)
    moved = [was[0], was[1] + 14, was[2], was[3]]
    using = [i for i, p in enumerate(pieces(A)) if any(u[0] == origin for u in p)]
    told = {i: review.word_again(lib, A[i], {origin: moved}) for i in using}  # before anything is saved
    assert all(t.glyph is not None and t.note == "" for t in told.values())
    assert word(lib, origin).cuts == was and "seen" not in word(lib, origin).meta  # (the library in memory is not touched)
    save(place, lib, origin, 1, 14)
    after = Library.load(place.library)
    B, _ = write(after)
    for i in using:
        assert np.array_equal(told[i].glyph.a, B[i].a), WORDS[i]  # what was shown is what is written
        assert np.array_equal(review.word_again(after, A[i]).glyph.a, B[i].a)  # ... also from the library as it is now
    assert any(not np.array_equal(told[i].glyph.a, A[i].a) for i in using)
    # where the renderer itself will look for another way there is no picture, and words say why
    i = using[0]
    gone = review.word_again(lib, A[i], {origin: [-1]})
    assert gone.glyph is None and "not taken apart any more" in gone.note and "other pieces" in gone.note
    k0 = next(u[1] for u in pieces(A)[i] if u[0] == origin)
    struck = review.word_again(lib, A[i], {}, {origin: {k0}})
    assert struck.glyph is None and "not reused any more" in struck.note
    assert review.word_again(lib, A[i], {}, {origin: {99}}).glyph is not None
    # a cut that leaves a letter without ink of its own: such a piece is never written
    thin = [was[0], was[0] + review.LETTER_MIN, was[2], was[3]]
    lost = [review.word_again(lib, A[i], {origin: thin}) for i in using]
    assert any(t.glyph is None and "other pieces" in t.note for t in lost)


def test_cuts_saved_and_never_built_are_not_what_the_word_was_before(place):
    """A line the window wrote when cuts still waited for a build, and no build since: the word in
    the library is as the program cut it - THAT is "before", and it can be had back at once."""
    lib = build(place)
    index = place.library / "index.json"
    start = index.read_bytes()
    x = "W3/L3/1"
    was = list(word(lib, x).cuts)
    f = place.harvest / "wordcuts.txt"
    f.write_text(f"{x}: exact {was[0]} {was[1] + 9} {was[2]} {was[3]}   # by the user шолол\n", encoding="utf-8")
    moved = [was[0], was[1] + 14, was[2], was[3]]
    fixing.set_cuts(place, x, moved, "шолол", exact=True)
    assert f"#seen# {x}: {' '.join(map(str, was))}\n" in f.read_text(encoding="utf-8")
    d = fixing.apply_cuts(place, x)
    assert d["cuts"] == moved and d["meta"]["seen"]["how"] == "auto" and d["meta"]["seen"]["cuts"] == was
    assert fixing.restore_cuts(place, x) and fixing.apply_cuts(place, x) is not None and index.read_bytes() == start
    assert not list(place.library.glob("*.new"))


def test_an_exact_line_written_by_hand_is_what_the_word_was_before(place):
    """A line ``name: exact ...`` that somebody wrote into wordcuts.txt (the author's library has
    one) is no cut moved in the window: it is kept as the line the window's replaced, the word
    goes on being chosen by it, and when the window's cuts are taken back the library is the one
    it was - at once, byte for byte."""
    x = "W3/L3/1"
    f = place.harvest / "wordcuts.txt"
    hand = f"# cut by eye\n{x}: exact 102 190 266 347   # written squeezed\n"
    f.write_text(hand, encoding="utf-8")
    lib = build(place)
    index = place.library / "index.json"
    start = index.read_bytes()
    assert word(lib, x).cuts == [102, 190, 266, 347] and "seen" not in word(lib, x).meta
    A, next_a = write(lib)
    fixing.set_cuts(place, x, [102, 176, 266, 347], "шолол", exact=True)
    assert f.read_text(encoding="utf-8").splitlines() == [
        "# cut by eye", f"#was# {x}: exact 102 190 266 347   # written squeezed", f"#seen# {x}: exact 102 190 266 347",
        f"{x}: exact 102 176 266 347   # by the user шолол"]
    d = fixing.apply_cuts(place, x)
    assert d["cuts"] == [102, 176, 266, 347] and d["meta"]["seen"]["how"] == "user"
    B, next_b = write(Library.load(place.library))
    assert pieces(B) == pieces(A) and next_b == next_a and any(not np.array_equal(a.a, b.a) for a, b in zip(A, B))
    built = build(place)  # ... and Build library says the same of it
    assert word(built, x).cuts == [102, 176, 266, 347] and word(built, x).meta["seen"] == d["meta"]["seen"]
    assert fixing.restore_cuts(place, x) and f.read_text(encoding="utf-8") == hand
    assert fixing.apply_cuts(place, x) is not None and index.read_bytes() == start
