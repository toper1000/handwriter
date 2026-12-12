"""Letter cuts and word assembly: the pure parts on small arrays, the rest on the built library (if any)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from handwriter.wordcut import XH, find_marks, footprint
from handwriter.wordsynth import _connection, _half_path, entry_kind, exit_kind

ROOT = Path(__file__).resolve().parents[1]


def test_footprint_skips_apostrophes_only():
    assert footprint("об'єм") == [0, 1, 3, 4]
    assert footprint("по-перше") == list(range(8))  # a hyphen takes room on the line
    assert footprint("п’ять") == [0, 2, 3, 4]


def test_marks_are_blobs_above_the_small_letters():
    a = np.zeros((300, 400), np.float32)
    base = 200
    a[base - int(XH):base, 50:300] = 1.0  # the body of a word
    a[base - int(1.6 * XH):base - int(1.3 * XH), 120:135] = 1.0  # a dot
    a[base - int(0.95 * XH) - 30:base - int(0.4 * XH), 340:350] = 1.0  # an apostrophe: a short tick that ends above the line
    a[base - 10:base + 40, 380:395] = 1.0  # a comma-like blob on the line: not a mark
    lab, marks = find_marks(a, base)
    assert len(marks) == 2
    assert sorted(round(m["cx"]) for m in marks) == [127, 344]
    assert lab[base - int(1.45 * XH), 127] > 0 and lab[base - 5, 385] == 0


def test_connection_ends_where_the_stroke_turns_back():
    # a stroke that falls to the line and rises again (the hook of an «л» after the join): the
    # connection seen from the bottom of the dip reaches up both sides ...
    ys = np.r_[np.linspace(40, 0, 30), np.linspace(0, 50, 40)]
    assert _connection(ys, 30) == (0, len(ys))
    # ... but seen from a point on the falling side it stops at the turn
    a, b = _connection(ys, 10)
    assert a == 0 and 30 <= b <= 36
    # and it never reaches further than its limit
    flat = np.zeros(400)
    a, b = _connection(flat, 200, reach=50)
    assert (a, b) == (150, 251)


def test_boundary_path_goes_around_ink():
    cost = np.zeros((40, 60), np.float32)
    cost[0:25, 28:33] = 10.0  # a stem standing in the way above the starting point
    path = _half_path(cost, 30, 30, -1, 0, 60)
    assert len(path) == 31
    for y, (x0, x1) in zip(range(30, -1, -1), path):
        if y < 24:
            assert x1 < 28 or x0 > 32  # it passes beside the stem, not through it


def test_kinds_of_joins():
    assert entry_kind("о") == "oval" and entry_kind("М") == "hook" and entry_kind("и") == "top"
    assert exit_kind("о") == "high" and exit_kind("у") == "loop" and exit_kind("а") == "base"


# --------------------------------------------------------------------------------------
# on the real library
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def lib():
    import reflib
    from handwriter.library import Library
    return Library.load(reflib.folder())


_MADE: dict = {}  # id of a library -> (the library, the WordSynth made of it, every array of its sources as first seen)


def synth(lib, seed: int, own: bool = False):
    """What ``WordSynth(lib, np.random.default_rng(seed))`` gives - without making it anew.

    Making one takes a quarter of a minute (the sources of all written words), and each source
    then works out, the first time it is asked, where its letters begin and end: a minute for
    all of them.  Twenty tests each paid that minute.  The sources depend on the library alone,
    so they are made once; a test gets a copy that shares them and has its own random generator
    and nothing written yet (what ``__init__`` sets for a new one).

    ``own``: a WordSynth made for this test alone - for a test that DAMAGES a source to see what
    the assembly makes of it (the ink of a letter taken away).  The shared sources must stay as
    the library gives them: every test after such a one would see the damage."""
    import copy

    from handwriter.wordsynth import WordSynth
    if own:
        return WordSynth(lib, np.random.default_rng(seed))
    if id(lib) not in _MADE:
        _MADE[id(lib)] = (lib, WordSynth(lib, np.random.default_rng(0)), {})
    _, shared, seen = _MADE[id(lib)]
    # (the tests before this one have left the shared sources as they were?  Every array of every
    # source is weighed when it is first seen and again each time a copy is handed out)
    for s in shared.sources:
        for name, v in vars(s).items():
            if isinstance(v, np.ndarray):
                mark = (v.shape, float(v.sum(dtype=np.float64)))
                if seen.setdefault((s.index, name), mark) != mark:
                    raise AssertionError(f"a test before this one changed «{s.text}» {s.g.origin}: its {name} is no longer what it was "
                                         f"- a test that damages a source asks for synth(lib, seed, own=True)")
    ws = copy.copy(shared)
    ws.rng = np.random.default_rng(seed)
    ws._apos, ws._over_cache, ws.used, ws.banned, ws.made, ws.debug = None, {}, {}, set(), [], None
    return ws


def test_every_word_is_cut_between_all_its_letters(lib):
    cut = total = 0
    for gs in lib.words.values():
        for g in gs:
            n = len(footprint(g.text))
            if n < 2:
                continue
            total += 1
            if g.meta.get("cuts") == "bad":
                continue
            assert len(g.cuts) == n - 1, (g.text, g.origin)
            assert all(b > a for a, b in zip(g.cuts, g.cuts[1:])), (g.text, g.origin, g.cuts)
            if "fit" in g.meta or not g.meta.get("seen"):
                # (a word whose cuts were moved in the window: how well its letters fit their kind
                # at the new cuts the next build says - ``fixing.apply_cuts``)
                assert len(g.meta.get("fit") or []) == n
            cut += 1
    assert total == 0 or cut >= 0.95 * total


def test_any_ukrainian_word_can_be_assembled_and_seeds_repeat(lib):
    from handwriter.wordsynth import WordSynth
    words = "кіт зошит ручку розв'язок п'ять Тільки-но щойно їжак ґанок фігуру".split()
    first = {}
    for run in range(2):
        ws = synth(lib, 5)
        if len(ws.sources) < 100:
            pytest.skip("the word pages of the template are not in the library")
        for w in words:
            g, notes = ws.make(w)
            assert g is not None, (w, notes)
            assert g.text == w and g.meta.get("assembled")
            ink = g.a > 0.3
            assert ink.sum() > 300 * len(footprint(w))
            n = len(footprint(w))
            assert 0.45 * n * XH < g.w < 2.4 * n * XH, (w, g.w)
            if run == 0:
                first[w] = g.a.copy()
            else:
                assert first[w].shape == g.a.shape and np.array_equal(first[w], g.a), w
    ok, why = ws.can_write("xyz")
    assert not ok and "x" in why


def test_no_letter_is_lost_between_its_neighbours(lib):
    """Content fidelity inside words: every letter of every written word owns ink of its own, and no
    boundary has wandered away from the cut that was reviewed.  (A boundary once ran through a
    whole «л» after a «у»: the «л» owned a sliver of ink and «лапи» was written as «апи».)"""
    from handwriter.wordsynth import WordSynth
    ws = synth(lib, 0)
    if len(ws.sources) < 100:
        pytest.skip("the word pages of the template are not in the library")
    starved, strayed = [], []
    for s in ws.sources:
        for k in range(1, s.n):
            if abs(s.bounds[k].cut - s.edges[k]) > 0.62 * XH:
                strayed.append((s.text, s.g.origin, k))
        for k in s.starved():
            if k not in s.bad:
                starved.append((s.text, s.g.origin, k, s.chars[k]))
    assert not strayed, strayed
    assert not starved, starved


def test_a_piece_without_ink_is_never_written(lib):
    """If a letter has no ink after all, the word is assembled another way instead of being written without it."""
    from handwriter.wordsynth import LostLetter, Unit, WordSynth
    ws = synth(lib, 1, own=True)  # (a source is damaged here)
    if len(ws.sources) < 100:
        pytest.skip("the word pages of the template are not in the library")
    s = next(s for s in ws.sources if s.n >= 4)
    lab = s.labels()
    lab[lab == 1] = 0  # take the second letter's ink away
    with pytest.raises(LostLetter):
        ws.assemble([Unit(s, 1, 2)], set())
    g, notes = ws.make("".join(s.chars[1:3]))
    assert g is not None and not any((s.text, s.g.origin, 1, 2) == u for u in g.meta["units"])


def test_ink_under_the_line_stays_with_its_letter(lib):
    """What dips under the line inside a letter is that letter's own unless it is the loop or the
    tail of the letter before.  (The foot of an «і» after a «д» and the bottom of an «е» after a
    «р» were once counted to the letter before: a dark dash under every word that «д» was used
    in, a bite out of every word the «е» was used in; the stem of a «р» went to the «У» before it.)"""
    import cv2

    from handwriter.wordsynth import WordSynth
    ws = synth(lib, 0)
    if len(ws.sources) < 100:
        pytest.skip("the word pages of the template are not in the library")
    wrong = []
    for s in ws.sources:
        lab = s.labels()
        for k in range(s.n - 1):
            if s.chars[k] not in "рРфФ" or k in s.bad:
                continue
            # a р or ф owns nothing under the line that lies apart from it under the next letter
            n, _, stats, cent = cv2.connectedComponentsWithStats((s.ink & (lab == k)).astype(np.uint8), connectivity=8)
            main = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1 if n > 1 else 0
            for i in range(1, n):
                cx, cy = cent[i]
                detached = i != main and stats[i, cv2.CC_STAT_AREA] >= 40
                if detached and cx > s.edges[k + 1] + 0.1 * XH and cy > s.base_at(int(cx)):
                    wrong.append((s.text, s.g.origin, k, s.chars[k]))
    assert not wrong, wrong
    by_name = {s.g.origin: s for s in ws.sources}
    if "W2/L16/1" in by_name:  # «тоді»: the foot of the «і» is its own
        s = by_name["W2/L16/1"]
        lab = s.labels()
        x0 = s.edges[3] + 4
        foot = s.ink[:, x0:] & (np.arange(lab.shape[0])[:, None] > s.base_at(x0) + 0.1 * XH)
        assert foot.sum() > 20 and (lab[:, x0:][foot] == 3).mean() > 0.9
    if "W2/L9/4" in by_name:  # «Ура»: the stem of the «р» is its own, down to its end
        s = by_name["W2/L9/4"]
        lab = s.labels()
        below = s.ink & (np.arange(lab.shape[0])[:, None] > np.array([s.base_at(x) for x in range(lab.shape[1])])[None, :] + 0.1 * XH)
        assert below.sum() > 100 and (lab[below] == 1).mean() > 0.9


def test_a_word_stands_on_its_letters_not_on_a_flag():
    """The baseline of a word is the row its small letters stand on.  A long flat stroke above them
    (the flag of a «б», a hyphen, the dots of «її») ends more columns on one row than the feet do
    and was once taken for the feet: «щоб» was written hanging under the line."""
    from handwriter.glyphops import feet_row
    ink = np.zeros((260, 300), bool)
    base = 200
    for x0 in (20, 70, 120, 170):  # four slanted stems with round feet: the feet end on several rows
        for i, y in enumerate(range(base - int(XH), base)):
            ink[y, x0 + i // 4: x0 + i // 4 + 9] = True
        ink[base: base + 3, x0 + 14: x0 + 24] = True
    ink[60:68, 150:290] = True  # a flag: 140 columns that all end on one row
    ink[base: base + 90, 60:69] = True  # and a descender
    row = feet_row(ink)
    assert row is not None and abs(row - (base + 3)) <= 6, row


def test_an_apostrophe_is_never_left_out(lib):
    """Content fidelity: a word with an apostrophe is written with it, whatever pieces it is made of.
    (The mark used to be skipped without a word when it did not fit on the canvas of the word:
    «дев'ять» was written «девять».)"""
    import cv2

    from handwriter.wordcut import find_marks
    from handwriter.wordsynth import WordSynth
    words = "дев'ять п'ять м'ячів розв'язок пам'ять об'єм з'явиться ім'я здоров'я в'язати сім'ї".split()
    for seed in range(4):
        ws = synth(lib, seed)
        if len(ws.sources) < 100:
            pytest.skip("the word pages of the template are not in the library")
        for w in words:
            own = [g for g in lib.words.get(w, []) if not g.meta.get("assembled")]
            g, notes = ws.make(w, avoid=own or None)
            assert g is not None, (w, notes)
            at_seams, inside = g.meta["apostrophes"]
            tied = sum(1 for text, origin, k0, k1 in g.meta["units"] for src in ws.sources
                       if src.g.origin == origin for k in src.apos if k0 < k < k1 and k not in src.apos_mark)
            assert at_seams + inside + tied == 1, (w, seed, g.meta["apostrophes"], tied)
            if not at_seams:
                continue
            # An apostrophe written at a seam stands on its own: a blob above the small letters that
            # touches neither neighbour.  (Ink over the gap is not enough: the mark used to land on
            # the leaning head of a «в» and on the top of the «я», and the word read «девять».)
            k = g.meta["seams"].index("apos")
            x = g.meta["seam_x"][k]
            n, _, stats, cent = cv2.connectedComponentsWithStats((g.a > 0.3).astype(np.uint8), connectivity=8)
            # (his apostrophe is a long tick: it may begin a third of a letter above the line)
            alone = [i for i in range(1, n)
                     if stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] <= g.oy - 0.25 * XH
                     and stats[i, cv2.CC_STAT_AREA] >= 25 and stats[i, cv2.CC_STAT_HEIGHT] <= 1.2 * XH
                     and stats[i, cv2.CC_STAT_WIDTH] <= 0.7 * XH
                     and x - 0.3 * XH <= cent[i][0] <= x + 1.2 * XH]
            assert alone, (w, seed, g.meta["units"], stats[1:].tolist())


def _sources(lib, own: bool = False):
    ws = synth(lib, 0, own=own)
    if len(ws.sources) < 100:
        pytest.skip("the word pages of the template are not in the library")
    return ws, {s.g.origin: s for s in ws.sources}


def test_a_part_of_a_letter_is_not_given_to_its_neighbour(lib):
    """The last stroke of a letter meets the next letter through the joining stroke; that does not
    make it the next letter's.  (The leg of a «к» written lightly where it leaves the stem went to the
    «у» after it - «залік» ended in «ir» -, the stem of an «а» to the «д» after it - «випаде» read
    «випо.де».)  No letter owns ink of the small letters far inside its neighbour's stretch."""
    ws, by = _sources(lib)
    wrong = []
    for s in ws.sources:
        if s.n < 2:
            continue
        lab = s.labels()
        H = s.ink.shape[0]
        for k, ch in enumerate(s.chars):
            base = s.base_at(0.5 * (s.edges[k] + s.edges[k + 1]))
            band = np.zeros_like(s.ink)
            band[int(max(0, base - 1.15 * XH)):int(min(H, base + 0.08 * XH))] = True
            xs = np.nonzero((lab == k) & s.ink & band & (s.marks == 0))[1]
            if len(xs) and max(s.edges[k] - xs.min(), xs.max() - s.edges[k + 1]) > 0.62 * XH:
                wrong.append((s.text, s.g.origin, k, ch))
    assert not wrong, wrong
    if "W5/L11/0" in by:  # «очікування»: the leg of the «к» down to the line
        s = by["W5/L11/0"]
        xs = np.nonzero((s.labels() == 3) & s.ink)[1]
        assert xs.max() >= s.edges[4] - 6
    if "W4/L5/0" in by:  # «випадкової»: the stem of the «а»
        s = by["W4/L5/0"]
        lab = s.labels()
        base = int(s.base_at(s.edges[4]))
        stem = s.ink[base - int(0.5 * XH):base, s.edges[4] - int(0.35 * XH):s.edges[4]]
        own = (lab == 3)[base - int(0.5 * XH):base, s.edges[4] - int(0.35 * XH):s.edges[4]]
        assert stem.sum() > 80 and own[stem].mean() > 0.9


def test_a_connection_does_not_climb_the_stem_of_the_letter_it_leaves(lib):
    """An «а» is left along the line: its joining stroke begins at the foot of its stem, low.  (Read
    0.7 of a letter high, it was "joined" to a «п» at that height and the «п» stood in the «а».)"""
    from handwriter.wordsynth import Unit
    ws, by = _sources(lib)
    high = []
    for s in ws.sources:
        for k in range(1, s.n):
            b = s.bounds[k]
            if b.kind == "join" and exit_kind(s.chars[k - 1]) == "base" and float(b.ys.min()) < 0.35 * XH \
                    and float(b.ys[0]) > float(b.ys.min()) + 0.22 * XH and b.xa < b.cut:
                high.append((s.text, s.g.origin, k))
    assert not high, high[:10]
    if "W3/L12/2" in by and "W4/L12/0" in by:  # «на» of «наша» + «пис» of «описує»
        g = ws.assemble([Unit(by["W3/L12/2"], 0, 2), Unit(by["W4/L12/0"], 1, 4)], set())
        assert g.meta["seams"] == ["touch"] and max(g.meta["clash"]) < 40


def test_a_letter_from_the_middle_of_a_word_begins_and_ends_a_word_as_his_words_do(lib):
    """At a word start the stroke that came from the old neighbour goes (as far as it was traced, never
    into the letter); a у, д, з at a word end loses the stroke that ran on above the line."""
    from handwriter.wordsynth import Unit
    ws, by = _sources(lib)
    if "W4/L15/1" in by:  # «ці» of «таблиці»: the «ц» was reached by a stroke coming up from the line
        s = by["W4/L15/1"]
        lb = s.bounds[5]
        g = ws.assemble([Unit(s, 5, 7)], set())
        assert min(g.meta["kept"]) > 0.6                      # the letters are all there ...
        raw = s.piece(5, 7)
        base = int(s.base_at(lb.cut))
        spur = raw[base - int(0.45 * XH):base + 8, lb.cut:max(lb.cut + 1, lb.xb - 6)] > 0.3
        if spur.sum() > 60:                                   # ... and the spur in front of them is not
            assert g.a.sum() < raw.sum() - 0.5 * float(raw[base - int(0.45 * XH):base + 8, lb.cut:lb.xb - 6].sum())
    if "W5/L14/4" in by:  # «раз» from «разу»: the stroke coming up from the loop of the «з» ran on towards the «у»
        s = by["W5/L14/4"]
        img = s.piece(0, 3)
        rb = s.bounds[3]
        level = int(s.base_at(rb.cut) - 0.1 * XH)
        before = float((img[:level, rb.cut - int(0.6 * XH):rb.cut + 2] > 0.3).sum())
        total = float((img > 0.3).sum())
        ws._cut_upstroke(img, s, rb)
        after = float((img[:level, rb.cut - int(0.6 * XH):rb.cut + 2] > 0.3).sum())
        assert before - after > 60                            # the stroke above the line is gone ...
        assert float((img > 0.3).sum()) > 0.85 * total        # ... and nothing else


def test_no_letter_is_mutilated_when_a_word_is_assembled(lib):
    """Whatever tidies the ends of a piece, every letter keeps most of the ink it owns in its word; a
    piece in which one does not is not written (a rule once ate the «м» at the end of «Протягом»)."""
    from handwriter.wordsynth import LostLetter, Unit
    ws, by = _sources(lib, own=True)  # (a source is damaged further down, and mended)
    words = ("Протягом ніж слово число третього шести очок раз написане залік підкидають карточку "
             "перемішування розкидала буквар читати випаде Складальник ретельного кратне просте").split()
    for w in words:
        g, notes = ws.make(w)
        assert g is not None, (w, notes)
        assert min(g.meta["kept"]) >= 0.45, (w, g.meta["kept"], g.origin)
        assert float(np.mean(g.meta["kept"])) > 0.85, (w, g.meta["kept"])
    # a piece that has lost a letter's ink is refused
    s = next(s for s in ws.sources if s.n >= 4 and not s.bad and not s.tied)
    lab = s.labels()
    keep = s.up.copy()
    try:
        s.up[lab == 1] = 0.0  # (the ink of the second letter is gone from what is cut out)
        s.body[lab == 1] = 0.0
        with pytest.raises(LostLetter):
            ws.assemble([Unit(s, 0, 3)], set())
    finally:
        s.up[:] = keep
        s.body[:] = np.where(s.marks > 0, 0, keep)


def test_a_part_of_a_letter_is_not_a_mark():
    """A dot is detached from everything.  The bar of an «н» written as a stroke of its own, the head
    of a loop that pales, hang on to their letter by pale ink: they are not marks.  (Taken for dots,
    they went to the nearest «і» or to no letter at all, and the «н» was written without its bar.)"""
    a = np.zeros((300, 400), np.float32)
    base = 200
    a[base - int(XH):base, 50:300] = 1.0                       # the body of a word
    top = base - int(1.5 * XH)
    a[top:top + 14, 120:136] = 1.0                             # a dot: mark
    a[top:top + 14, 200:260] = 1.0                             # a stroke up there ...
    a[top + 14:base - int(XH), 228:234] = 0.2                  # ... that hangs on to the body by pale ink: no mark
    lab, marks = find_marks(a, base)
    assert [round(m["cx"]) for m in marks] == [128]
    assert lab[top + 5, 230] == 0
    # a low tick is an apostrophe only where the word has one
    b = np.zeros((300, 400), np.float32)
    b[base - int(XH):base, 50:300] = 1.0
    b[base - int(0.95 * XH) - 30:base - int(0.4 * XH), 340:350] = 1.0
    assert len(find_marks(b, base)[1]) == 1 and len(find_marks(b, base, ticks=False)[1]) == 0


def test_no_ink_of_a_word_is_left_without_a_letter(lib):
    ws, by = _sources(lib)
    dropped = [(s.text, s.g.origin, m["area"]) for s in ws.sources for m in s.mark_list if s.mark_owner.get(m["id"]) == -1]
    assert len(dropped) <= 3, dropped


def test_letters_written_in_one_stroke_are_whole(lib):
    """A д, у or з is a body above the line, a loop under it and the stem between them.  The stem
    leans past the cut as often as not; left with the next letter it cuts the letter in two (and
    runs through the side of the next one).  No one-stroke letter may fall into two parts of
    comparable size - pale joins aside."""
    import cv2

    from handwriter.wordcut import solid
    ws, by = _sources(lib)
    one = set("авгдезилмнопрстуцчшщьяєґАВГЗЛМОРСУЦЧШЩЯ")
    split = []
    for s in ws.sources:
        if s.n < 2:
            continue
        lab = s.labels()
        firm = solid(s.body)
        for k, ch in enumerate(s.chars):
            if k in s.bad or ch not in one:
                continue
            n, _, st, _ = cv2.connectedComponentsWithStats((firm & (lab == k)).astype(np.uint8), connectivity=8)
            areas = sorted((int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n)), reverse=True)
            if len(areas) >= 2 and areas[1] >= max(150, 0.5 * areas[0]):
                split.append((s.text, s.g.origin, k, ch, areas[:2]))
    assert len(split) <= 2, split
    for name, k in (("sample-6/L11/2", 0), ("W5/L3/1", 1), ("W1/L12/0", 0)):  # «дотичної», «було», «зошит»
        if name in by:
            s = by[name]
            assert (name, k) not in {(o, kk) for _, o, kk, _, _ in split}


def test_letters_that_share_a_stroke_are_not_taken_apart(lib):
    """``harvest/badletters.txt``: "a-b" ties two letters of a written word (the round of a «д» written
    over the «о» before it): no piece begins or ends between them."""
    from handwriter.wordcut import load_tied_letters
    ws, by = _sources(lib)
    tied = load_tied_letters()
    assert all(all(k >= 1 for k in v) for v in tied.values())
    for name, places in tied.items():
        if name not in by:
            continue
        s = by[name]
        assert places <= s.tied, (name, places, s.tied)
    name = next((n for n in tied if n in by), None)
    if name is not None:
        s = by[name]
        k = min(tied[name])
        word = "".join(s.chars[k - 1:k + 1])
        for _ in range(4):
            g, _ = ws.make(word)
            assert g is not None
            for text, origin, k0, k1 in g.meta["units"]:
                if origin == name:
                    assert not (k0 == k or k1 == k), (word, g.meta["units"])



def test_joined_letters_are_divided_straight_down_across_their_stroke(lib):
    """The boundary between two joined letters crosses their stroke along the column of the
    reviewed cut - the line from which the stroke is rewritten when a piece is used.  (It used to
    leave a steep stroke sideways: the wedge between the two lines was a white slit across the
    stroke in one piece and a speck in front of the other.)  Other rules may move ink near a
    cut afterwards - the loop of a у, д, з, the head of a «в» - so a few boundaries differ."""
    from handwriter.wordsynth import _stroke_run
    ws, _ = _sources(lib)
    n = straight = 0
    for s in ws.sources:
        lab = s.labels()
        for k in range(1, s.n):
            b = s.bounds[k]
            if b.kind != "join" or not (0 < b.cut < lab.shape[1] - 1):
                continue
            run = _stroke_run(s.body[:, int(b.cut)], int(b.row), s.pen)
            rows = [] if run is None else [r for r in range(run[0], run[1] + 1) if s.ink[r, b.cut]]
            if not rows:
                continue
            n += 1
            left = lab[rows, b.cut]
            beyond = s.ink[rows, b.cut + 1]
            ok = np.mean((left >= 0) & (left <= k - 1)) >= 0.9
            if beyond.any():
                ok = ok and np.mean(lab[rows, b.cut + 1][beyond] >= k) >= 0.9
            straight += bool(ok)
    assert n > 1000 and straight >= 0.97 * n, (straight, n)


def test_feet_are_not_cut_off_with_a_loop_stub(lib):
    """What hangs under the line at the start of a piece that was written after a у, д, з is the
    end of the loop stroke - but the feet of the letter stand under the line too.  Nothing is
    taken away where feet are.  (The feet of «влучити», «мішень» were cut off along a ruler.)"""
    from handwriter.wordsynth import DESCENDERS, FOOT_DEPTH, LOOPED, Unit, WordSynth
    ws, _ = _sources(lib)
    tried = cut = 0
    for s in ws.sources:
        for k0 in range(1, s.n):
            if s.chars[k0 - 1] not in LOOPED or s.chars[k0] in DESCENDERS:
                continue
            img = s.piece(k0, k0 + 1)
            before = img.copy()
            WordSynth._cut_loop_stub(img, s, Unit(s, k0, k0 + 1))
            gone = (before > 0.15) & (img <= 0.15)
            tried += 1
            if gone.any():
                cut += 1
                ys, xs = np.nonzero(gone)
                assert float((ys - s.base_at(xs)).min()) >= FOOT_DEPTH - 1.0, (s.text, k0)
    assert tried > 100 and cut >= 5, (tried, cut)  # (stubs do exist, and are still removed)


def test_the_last_stroke_of_a_word_does_not_stay_in_the_air(lib):
    """A letter from the middle of a word that ends a word: the stroke that ran on up to the next
    letter is taken back to the height at which his words end, also where the cut was set high
    on it.  («хоча» ended in a line up to the top of a «т», a final «ь» read «б».)"""
    from handwriter.wordsynth import LOOPED, WORD_END_HIGH, _stroke_run, exit_kind
    ws, _ = _sources(lib)
    high = 0
    for s in ws.sources:
        for k in range(s.n - 1):
            b = s.bounds[k + 1]
            ch = s.chars[k].lower()
            if b.kind != "join" or b.open or exit_kind(ch) != "base" or ch in LOOPED:
                continue
            img = s.piece(k, k + 1)
            run = _stroke_run(img[:, int(b.cut)], int(b.row), s.pen)
            level = s.base_at(b.cut) - WORD_END_HIGH * XH
            if run is None or run[0] >= level:
                continue
            high += 1
            ws._cut_upstroke(img, s, b, above=WORD_END_HIGH)
            top = int(max(0, level - 0.08 * XH))
            assert not (img[max(0, run[0] - 2):top, int(b.cut)] > 0.3).any(), (s.text, k)
    assert high > 200, high


def test_sharpening_a_blurred_word_does_not_turn_grain_into_texture():
    """A glyph from a blurred part of its photo needs strong sharpening; the grain of the photo
    must not be multiplied with it (a word mottled from end to end: «які»)."""
    import cv2

    import handwriter.build as B
    rng = np.random.default_rng(3)
    a = np.zeros((160, 420), np.float32)
    pts = np.array([(30, 120), (120, 40), (200, 120), (290, 40), (390, 120)], np.int32).reshape(-1, 1, 2)
    cv2.polylines(a, [pts], False, 1.6, 11, cv2.LINE_AA)
    soft = cv2.GaussianBlur(a, (0, 0), 3.2)
    noisy = np.clip(soft * (1 + 0.18 * rng.standard_normal(a.shape).astype(np.float32)), 0, None)
    s0 = B._sharpness(noisy)[0]
    out = B._restore(noisy, s0)
    inside = cv2.erode((soft > 0.6).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def grain(v):
        return float(np.abs(v - cv2.GaussianBlur(v, (0, 0), 0.9))[inside].mean())
    assert B._sharpness(out)[0] > s0 + 0.05  # it is sharpened ...
    assert grain(out) <= 2.5 * grain(noisy)  # ... and its grain is not (it was more than fourfold)


def test_a_blurred_written_word_is_put_together_from_sharp_letters_first(lib):
    from handwriter.prose import SOFT_WORD, Prose
    soft = [w for w, gs in lib.words.items() if len(w) > 2 and gs
            and all(g.meta.get("sharp", 1.0) < SOFT_WORD for g in gs if not g.meta.get("assembled"))]
    if not soft:
        pytest.skip("no blurred word in the library")
    asked = []
    pr = Prose(lib, np.random.default_rng(0), synth=lambda w, hand, avoid: asked.append((w, avoid)) or None)
    assert pr.rested(soft[0]) == []  # not taken whole while it can be assembled ...
    assert pr.instances(soft[0])  # ... but still there to fall back on


# ---- 2026-12-02: bowl letters end with their bowl; loop letters stay whole; flags; letters unlike their kind

def test_a_bowl_letter_loses_its_bar_and_nothing_else(lib):
    """A в, ь, б from the middle of a word ran on to the top of its old neighbour; anywhere else
    that stroke is a line behind the letter («телевізорів», «навмання», «трьох» - the user).
    Wherever the rule takes it away, the letter stays in one part and its bowl closed; where it
    takes nothing, nothing changes."""
    from handwriter.wordsynth import BAR_HIGH, BOWL, Unit, WordSynth
    ws, by = _sources(lib)
    tried = cut = 0
    for s in ws.sources:
        for k in range(s.n - 1):
            if s.chars[k] not in BOWL:
                continue
            u = Unit(s, k, k + 1)
            if u.right is None or u.right.open:
                continue
            img = s.piece(k, k + 1)
            before = img.copy()
            foot = WordSynth._cut_bar(img, s, u)
            tried += 1
            if foot is None:
                assert np.array_equal(img, before), (s.text, k)
                continue
            cut += 1
            firm = 0.3 * float(np.percentile(before[before > 0.15], 90))
            assert (img <= np.maximum(before, 0.0) + 1e-6).all(), (s.text, k)  # ink is only taken away
            assert (img > 0.15).sum() >= 0.66 * (before > 0.15).sum(), (s.text, k, s.g.origin)
            assert WordSynth._parts(img) <= WordSynth._parts(before), (s.text, k, s.g.origin)
            assert WordSynth._holes(img > firm) >= WordSynth._holes(before > firm), (s.text, k, s.g.origin)
    assert tried > 80 and cut >= 15, (tried, cut)  # (such bars exist, and are still taken)
    # the three the user saw: «в» of «помилився», «ь» of «Оскільки», «в» of «дорівнює»
    for origin, k in (("W1/L8/1", 6), ("W2/L18/0", 5), ("W3/L17/2", 4)):
        if origin not in by:
            continue
        s = by[origin]
        img = s.piece(k, k + 1)
        before = img.copy()
        foot = WordSynth._cut_bar(img, s, Unit(s, k, k + 1))
        assert foot is not None, origin
        base = float(s.base_at(0.5 * (s.edges[k] + s.edges[k + 1])))
        r0, r1 = int(max(0, base - 1.7 * XH)), int(base - BAR_HIGH)
        behind = lambda a: int((a[r0:r1, foot + 6:] > 0.3).sum())  # noqa: E731
        assert behind(before) > 300 and behind(img) < 0.25 * behind(before), (origin, behind(before), behind(img))


def test_a_loop_letter_is_not_cut_in_two_with_its_upstroke(lib):
    """The stroke that runs on from the loop of a у, д, з is taken back at a word end; the cut and
    its soft end must not go through the letter («від»: the head of the «д» apart from its tail,
    a tiny gap - the user)."""
    from handwriter.wordsynth import LOOPED, WordSynth
    ws, by = _sources(lib)
    tried = 0
    for s in ws.sources:
        for k in range(s.n - 1):
            b = s.bounds[k + 1]
            if s.chars[k].lower() not in LOOPED or b.kind != "join" or b.open:
                continue
            img = s.piece(k, k + 1)
            parts = WordSynth._parts(img)
            ws._cut_upstroke(img, s, b)
            tried += 1
            assert WordSynth._parts(img) <= parts, (s.text, k, s.g.origin)
    assert tried > 100, tried


def test_what_hangs_under_the_line_is_not_taken_away_at_the_end_of_a_word(lib):
    """A piece from the middle of a written word may end a word.  The stroke that ran on to its
    old neighbour is cut off, what is left of it behind the word - a speck at the line - goes.
    Not the loop of a «у», «д», «з», not the tail of a «р» in the piece: what hangs deep under
    the line is the letters' own.  (The band of the cut stroke holds the stem of a «у» too
    where the stroke comes back up through it: the loop hung apart and went as a speck -
    «порядку» with the «у» of «кулі», "almost fully erased", the user.  The tail of the «р»
    of «отримаємо», pale where it leaves the line, went the same way in every «при», «три».)"""
    from handwriter.wordsynth import LostLetter, Unit

    def under(a: np.ndarray, base: int) -> int:
        return int((a[base + int(0.5 * XH):] > 0.25).sum())

    ws, by = _sources(lib)
    tried, lost = 0, []
    for s in ws.sources:
        for k1 in range(1, s.n):
            b = s.bounds[k1]
            if b is None or b.kind != "join" or b.open or k1 in s.tied:
                continue
            for k0 in (k1 - 1, k1 - 2):
                if k0 < 0 or any(k in s.bad for k in range(k0, k1)) or any(k in s.tied for k in range(k0 + 1, k1)):
                    continue
                piece = s.piece(k0, k1)
                deep = under(piece, int(s.base_at(0.5 * (s.edges[k0] + s.edges[k1]))))
                if deep < 150:
                    continue  # (nothing under the line worth the name)
                try:
                    g = ws.assemble([Unit(s, k0, k1)], set())
                except LostLetter:
                    continue  # (such a piece is not written at all)
                tried += 1
                left = under(np.asarray(g.a, np.float32), int(g.oy))
                if left < 0.6 * deep:
                    lost.append(("".join(s.chars[k0:k1]), s.text, s.g.origin, deep, left))
    assert tried > 150, tried
    assert not lost, lost


def test_every_б_has_its_flag(lib):
    """The flag of a «б» is the letter's, also where a hairline of paper breaks the stem under it
    («область» with a «б» without its hat, from «обмеженої» - the user)."""
    ws, by = _sources(lib)
    seen = 0
    for s in ws.sources:
        if "б" not in s.chars:
            continue
        lab = s.labels()
        for k in range(s.n):
            if s.chars[k] != "б" or k in s.bad:
                continue
            own = (lab == k) & s.ink
            rows, cols = np.flatnonzero(own.any(1)), np.flatnonzero(own.any(0))
            top = float(s.base_at(float(cols.mean())) - rows.min()) / XH
            seen += 1
            assert top >= 1.5, (s.text, k, s.g.origin, round(top, 2))
    assert seen >= 20, seen


def test_letters_unlike_the_others_of_their_letter_are_found():
    """``tools.letter_audit``: a fragment, a letter that carries a neighbour's stroke, a tall letter
    without its top - measured against the other instances of the same letter."""
    from types import SimpleNamespace

    from tools.letter_audit import outliers
    word = SimpleNamespace(text="слово")
    usual = [(1000 + 10 * i, 1.0 * XH, word, 1) for i in range(8)]
    table = {"с": usual + [(300, 1.0 * XH, word, 2)],                       # a hook left of an «с»
             "о": usual + [(2600, 1.0 * XH, word, 3)],                      # with the bar of its neighbour
             "б": [(a, 2.0 * XH, w, k) for a, t, w, k in usual] + [(900, 1.0 * XH, word, 4)],  # no flag
             "а": usual + [(1000, 1.7 * XH, word, 5), (1000, 1.7 * XH, word, 0)],  # high (not a first letter)
             "ж": [(100, 1.0 * XH, word, 1), (2000, 1.0 * XH, word, 2)]}    # too few to say what is usual
    found = {(ch, k): why for sev, ch, s, k, why in outliers(table)}
    assert set(found) == {("с", 2), ("о", 3), ("б", 4), ("а", 5)}
    assert found[("с", 2)].startswith("small") and found[("о", 3)].startswith("large")
    assert found[("б", 4)].startswith("low") and found[("а", 5)].startswith("high")


def test_the_letters_of_the_library_are_letters(lib):
    """No letter that may be used is a fragment of one: less than a third of the ink of the other
    instances of its letter («пострілу» without its «с»: the «с» of «помилився» was a hook under
    the bar of the «в» before it).  Such a letter is struck off or tied to its neighbour in
    harvest/badletters.txt; ``tools.letter_audit --sheet`` shows them."""
    from tools.letter_audit import measure, outliers
    ws, _ = _sources(lib)
    table = measure(ws.sources)
    assert sum(len(v) for v in table.values()) > 1500
    crumbs = []
    for ch, rows in table.items():
        if len(rows) < 5:
            continue
        usual = float(np.median([r[0] for r in rows]))
        crumbs += [(ch, s.text, k, s.g.origin) for a, t, s, k in rows if a < 0.33 * usual]
    assert not crumbs, crumbs
    assert len(outliers(table)) <= 30  # (what is listed has been looked at: his writing, kept)


def test_a_cut_moved_in_the_window_changes_the_ink_never_the_choice(lib):
    """A user mended the cut of a piece he saw in a badly written word, rendered the page again
    with the same seed - and the word was written from OTHER pieces, often other words of the page
    too (of 25 cuts moved 6 to 14 px in this library: the mended piece was gone in 10, other words
    changed in 9).  The pieces of a word are the cheapest way to cover its letters, and the price
    was measured on the written word as it is cut.  Now a word whose cuts were moved in the window
    is read by the planner as it was cut before (``wordsynth.as_seen``, ``Source.seen``), its ink
    is taken as it is cut now, and chance decides what it decided before (``WordSynth._write``).
    And the window can show the word as the next render writes it (``wordsynth.again``)."""
    import copy

    from handwriter import review
    from handwriter.wordsynth import Source, again
    words = "кіт зошит п'ять м'яч Тільки-но щойно їжак підпису сторінку".split()
    a = synth(lib, 7)
    if len(a.sources) < 100:
        pytest.skip("the word pages of the template are not in the library")
    A = [a.make(w)[0] for w in words]
    next_a = float(a.rng.random())
    assert all(g is not None for g in A)
    chance = [d[0] for g in A for d in g.meta["chance"]]
    assert "gap" in chance and "apos" in chance and "usual" in chance  # (what chance decides is kept with the word)
    for g in A:  # nothing moved: the word put together again is the word, array for array
        assert np.array_equal(again(lib, g).a, g.a), g.text
    # one cut in each of three written words, at an end of a piece that was taken from it
    by = {s.g.origin: s for s in a.sources}
    edits: dict[str, list[int]] = {}
    for g in A:
        for _, origin, k0, k1 in g.meta["units"]:
            s = by[origin]
            if origin in edits or len(edits) == 3 or (k0 == 0 and k1 == s.n):
                continue
            c = k0 - 1 if k0 > 0 else k1 - 1
            cuts = list(s.g.cuts)
            lo, hi = review.letters_picture(s.g, cuts, 1.0).limits(c, cuts)
            cuts[c] = int(np.clip(cuts[c] + (10 if len(edits) % 2 else -10), lo, hi))
            if cuts != list(s.g.cuts):
                edits[origin] = cuts
    assert len(edits) == 3
    b = synth(lib, 7)
    b.sources = list(b.sources)
    for origin, cuts in edits.items():
        s = by[origin]
        g = copy.copy(s.g)  # the written word as ``fixing.apply_cuts`` leaves it in the library
        g.cuts, g.meta = cuts, {k: v for k, v in s.g.meta.items() if k not in ("fit", "starved")}
        now = Source(g, s.index)
        now.load()
        assert now.ok
        now.seen = s  # ... and as it was cut before: what ``WordSynth`` makes of its ``meta["seen"]``
        b.sources[s.index] = now
    B = [b.make(w)[0] for w in words]
    assert [g.meta["units"] for g in B] == [g.meta["units"] for g in A]  # every word from the pieces it had
    assert float(b.rng.random()) == next_a  # ... and the random generator where it was: the page around them is the same
    changed = 0
    for g0, g1 in zip(A, B):
        if any(u[1] in edits for u in g0.meta["units"]):
            changed += not np.array_equal(g0.a, g1.a)
            assert np.array_equal(again(lib, g0, edits).a, g1.a), g0.text  # what the window shows is what is written
        else:
            assert np.array_equal(g0.a, g1.a), g0.text
    assert changed >= 2
