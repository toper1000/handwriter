"""The room between words: the writer's own where his library holds it, usual widths where it
holds none, and "Word spacing" - every typed space wider or narrower, as it is unless asked for."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from handwriter import pipeline
from handwriter.compose import Composer
from handwriter.document import parse_document
from handwriter.ink import PPC
from handwriter.layout import WORD_SPACE, WORD_SPACE_RANGE, Hand

from test_layout import hand
from test_showthrough import L, R, Rendering

C = float(PPC)
WORD = ("word", "word")
OWN = [0.6, 0.66, 0.7, 0.74, 0.8, 0.86, 0.9]  # cells: the room a writer left between his words, as a library holds it


def with_own_spaces(seed: int = 0) -> Hand:
    """The test hand with a library that holds measured word spaces."""
    h = hand(seed)
    h.st = {"gaps": {"m:=word>word": list(OWN), "m:word>word": list(OWN)}}
    return h


def atoms_of(h: Hand, text: str):
    return Composer(h, h.rng).text_atoms(parse_document(text + chr(10)).blocks[0].lines[0].segs)


def test_a_library_without_measured_word_spaces_gets_the_usual_ones():
    """A library made from the template pages alone holds no word space (they are measured on
    pages of running text).  The general guess, 0.14 cell, was caught by the lower limit of the
    line: EVERY space was exactly 0.45 cell (a stranger, 2026-12-11: "the spaces between words
    are too narrow").  Now: 0.5 cell the smallest, 0.95 the middle, 1.30 the largest (the
    user's values), spread as in writing, a line a little closer or wider as a whole."""
    low, mid, high = WORD_SPACE[0][1], WORD_SPACE[len(WORD_SPACE) // 2][1], WORD_SPACE[-1][1]
    assert (low, mid, high) == (0.5, 0.95, 1.3)
    seen, by_line = [], []
    for seed in range(40):
        h = hand(seed)
        for _ in range(5):
            h.new_line()
            gaps = [at.gap / C for at in atoms_of(h, "тоді тоді 5 тоді x тоді")[1:]]  # (a number and a letter are words here)
            seen += gaps
            by_line.append(float(np.mean(gaps)))
        assert h.usual_spaces == 5 * 5
    seen = np.asarray(seen)
    assert seen.min() >= low - 1e-9 and seen.max() <= high + 1e-9
    assert abs(float(np.median(seen)) - mid) < 0.06
    assert np.quantile(seen, 0.1) < 0.8 and np.quantile(seen, 0.9) > 1.0  # no two alike ...
    assert np.quantile(seen, 0.25) > 0.7 and np.quantile(seen, 0.75) < 1.15  # ... and most of them near the middle
    assert np.std(by_line) > 0.05  # one line is written closer, the next wider


def test_the_writers_own_word_spaces_are_taken_exactly_as_before():
    """A library with measured word spaces: ``space`` is ``gap`` - number for number, the
    generator where it stood - also for a pair it holds no gap of (what was guessed is guessed)."""
    for a, b in ((WORD, WORD), (WORD, ("x", "let")), (("rparen", "close"), WORD), (WORD, ("lparen", "open"))):
        h1, h2 = with_own_spaces(3), with_own_spaces(3)
        assert [h1.gap(a, b, 0) for _ in range(200)] == [h2.wide(h2.space(a, b)) for _ in range(200)]
        assert h1.rng.bit_generator.state == h2.rng.bit_generator.state and h2.usual_spaces == 0
    h = with_own_spaces(1)
    gaps = [at.gap / C for at in atoms_of(h, "тоді тоді тоді тоді тоді тоді")[1:]]
    assert min(gaps) >= min(OWN) - 1e-9 and max(gaps) <= max(OWN) + 1e-9 and h.usual_spaces == 0


def test_word_spacing_widens_every_typed_space_and_nothing_else():
    """"Word spacing" at 150 %: every space that was typed is half as wide again - between words,
    after a comma, before and after a formula - with its limits; what is written, the room inside
    a formula and in front of a comma, and every random number are those of the line as it is."""
    text = "тоді, тоді тоді $x = 2$ тоді"
    for make in (hand, with_own_spaces):
        plain, wide = make(4), make(4)
        wide.word_space = 1.5
        a, b = atoms_of(plain, text), atoms_of(wide, text)
        assert len(a) == len(b) == 8 and [at.w for at in a] == [at.w for at in b]
        ratio = [round(y.gap / x.gap, 9) if x.gap else 1.0 for x, y in zip(a[1:], b[1:])]
        assert set(ratio) == {1.0, 1.5} and ratio.count(1.5) == 4, ratio
        assert plain.rng.bit_generator.state == wide.rng.bit_generator.state
    h = hand()
    g = 0.7 * C
    assert h.word_space == 1.0 and h.wide(g) is g  # as it is: nothing is multiplied
    h.word_space = 2.0
    assert h.wide(g) == 2 * g
    assert h.wide(-0.2 * C) == -0.2 * C  # ink that stands closer than touching is not pulled in further


def placed(res) -> list:
    return [(i, round(ln.v, 3), [round(k.x, 3) for k in ln.box.inks]) for i, p in enumerate(res.pages) for ln in p.lines]


def test_a_render_is_as_it_was_unless_asked_and_says_what_it_did(monkeypatch, tmp_path):
    from handwriter import gui
    assert inspect.signature(pipeline.render).parameters["word_space"].default == 1.0
    assert inspect.signature(gui.Session.render).parameters["word_space"].default == 1.0
    text = " ".join(["тоді"] * 40) + chr(10)
    usual = Rendering(monkeypatch, [L, R] * 6).run(text, tmp_path)
    again = Rendering(monkeypatch, [L, R] * 6).run(text, tmp_path, word_space=1.0)
    wide = Rendering(monkeypatch, [L, R] * 6).run(text, tmp_path, word_space=1.5)
    narrow = Rendering(monkeypatch, [L, R] * 6).run(text, tmp_path, word_space=0.8)
    rows = lambda res: sum(len(p.lines) for p in res.pages)
    assert placed(usual) == placed(again) and rows(narrow) <= rows(usual) < rows(wide)  # fewer words fit a line
    # the library of the test holds no measured word space: the report says where the room came from
    assert len(usual.spacing) == 1 and "no measured" in usual.spacing[0] and usual.spacing[0] in usual.summary()
    assert len(wide.spacing) == 2 and "150 %" in wide.spacing[1] and "wider" in wide.spacing[1]
    assert "80 %" in narrow.spacing[1] and "narrower" in narrow.spacing[1] and narrow.spacing[1] in narrow.summary()

    class Own(Rendering):  # a library with the writer's own word spaces: nothing to say
        @staticmethod
        def _hand(rng):
            h = Rendering._hand(rng)
            h.st = {"gaps": {"m:=word>word": list(OWN), "m:word>word": list(OWN)}}
            return h
    own = Own(monkeypatch, [L, R] * 6).run(text, tmp_path)
    assert own.spacing == [] and "spac" not in own.summary()
    assert len(Own(monkeypatch, [L, R] * 6).run(text, tmp_path, word_space=1.25).spacing) == 1
    for bad in (0.3, 2.5, float("nan")):
        with pytest.raises(ValueError, match="word spacing"):
            pipeline.render(parse_document(text), [], None, tmp_path, word_space=bad)


def test_the_command_line_and_the_window_ask_for_it(monkeypatch, tmp_path):
    from handwriter import cli, gui
    asked = {}

    def fake(args):
        asked["word_space"] = args.word_space
        return 0
    monkeypatch.setattr(cli, "cmd_render", fake)
    base = ["render", "x.txt", "--page", "p.jpg"]
    for more, want in (([], 100.0), (["--word-space", "130"], 130.0), (["--word-space", "80%"], 80.0)):
        asked.clear()
        assert cli.main(base + more) == 0 and asked["word_space"] == want
    for bad in ("much", "20", "300"):
        with pytest.raises(SystemExit):
            cli.main(base + ["--word-space", bad])
    # the window: the slider keeps to the range of the renderer, in steps of 5 per cent
    assert gui.SPACE_RANGE == tuple(round(v * 100) for v in WORD_SPACE_RANGE) and gui.SPACE_USUAL == 100
    assert gui.space_percent(137) == 135 and gui.space_percent(9) == 50 and gui.space_percent(999) == 200
    assert gui.space_percent("?") == gui.space_percent(None) == gui.space_percent(float("nan")) == 100
    assert gui.space_text(100) == "100 % - as usual" and "closer" in gui.space_text(80) and "apart" in gui.space_text(130)
    assert max(len(gui.space_text(v)) for v in range(50, 201, 5)) < gui.SPACE_LABEL
    # ... and a render is asked for exactly as before while the slider stands at 100 %
    calls = []
    monkeypatch.setattr(pipeline, "render", lambda *a, **kw: calls.append(kw))
    session = gui.Session()
    monkeypatch.setattr(session, "lib", lambda: None)
    page = tmp_path / "p.jpg"
    page.write_bytes(b"")
    session.render("тоді" + chr(10), [page], tmp_path, 1, "t")
    session.render("тоді" + chr(10), [page], tmp_path, 1, "t", word_space=1.0)
    session.render("тоді" + chr(10), [page], tmp_path, 1, "t", word_space=1.3)
    assert "word_space" not in calls[0] and "word_space" not in calls[1] and calls[2]["word_space"] == 1.3


def test_the_slider_is_at_100_in_a_new_window_and_is_kept(tmp_path, monkeypatch):
    from handwriter import gui
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    try:
        root.withdraw()
        assert gui.space_percent(app.word_space.get()) == 100 and app.space_label.cget("text") == "100 % - as usual"
        app.word_space.set(131.7)
        app._space_shown()
        assert app.space_label.cget("text") == "130 % - further apart"
        app.close()
    except Exception:
        root.destroy()
        raise
    assert gui.load_settings()["word_space"] == 130
    root, app = gui.create()
    try:
        root.withdraw()
        assert gui.space_percent(app.word_space.get()) == 130 and "130 %" in app.space_label.cget("text")
    finally:
        root.destroy()
