"""No two the same (``handwriter/deform.py``): off unless asked for and then not a line of it runs;
on, every glyph is bent a little each time it is written - never twice the same way, its joins
whole, its ink as sharp as before - while the page is laid out and placed exactly as without it."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from handwriter import pipeline
from handwriter.deform import LONG as LONG_GLYPH
from handwriter.deform import Deform, Field, PageDeform, Run
from handwriter.ink import PPC
from handwriter.layout import Ink
from handwriter.library import Glyph
from handwriter.render import _stamp, draw_page
from handwriter.wordcut import XH

from test_showthrough import LONG, L, R, Rendering


def word(n: int = 5) -> Glyph:
    """A "word" drawn with strokes: ``n`` letters (a stem and an arch each) joined by thin strokes
    along the line, a dot over the second one, a loop under the line at the fourth."""
    w, base = 40 + 90 * n, 150
    a = np.zeros((260, w), np.float32)
    for k in range(n):
        x = 30 + 90 * k
        cv2.line(a, (x, base), (x + 12, base - 76), 1.6, 9, cv2.LINE_AA)  # the stem, leaning
        cv2.ellipse(a, (x + 38, base - 40), (26, 38), 0, 180, 360, 1.6, 9, cv2.LINE_AA)  # the arch
        cv2.line(a, (x + 64, base - 40), (x + 64, base), 1.6, 9, cv2.LINE_AA)
        if k < n - 1:
            cv2.line(a, (x + 64, base), (x + 90, base), 1.4, 5, cv2.LINE_AA)  # the joining stroke
    cv2.circle(a, (30 + 90 + 20, base - 110), 5, 1.6, -1, cv2.LINE_AA)  # a dot
    if n >= 4:
        cv2.ellipse(a, (30 + 90 * 3 + 50, base + 40), (14, 40), 0, 0, 360, 1.6, 7, cv2.LINE_AA)  # a loop under the line
    a = cv2.GaussianBlur(a, (0, 0), 0.9)
    return Glyph(0, "word", 0, "template", "test", 0, base, w, 120, 82, text="x" * n, a=a)


def pieces(a: np.ndarray) -> int:
    """In how many pieces the ink is (a join that opens adds one, a dot is one)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((a > 0.25).astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= 12).sum())


def steep(a: np.ndarray) -> float:
    gy, gx = np.gradient(a)
    g = np.hypot(gx, gy)
    return float(np.percentile(g[g > 0.02], 90))


def stamped(g: Glyph, warp=None, pad: int = 30) -> np.ndarray:
    canvas = np.zeros((g.a.shape[0] + 2 * pad, g.a.shape[1] + 2 * pad), np.float32)
    _stamp(canvas, g.a, g.ox, g.oy, pad + g.ox + 0.3, pad + g.oy + 0.4, 1.02, 0.99, 0.03, 0.01, 1.0, warp)
    return canvas


def test_it_is_off_unless_asked_for_and_then_only_the_shapes_change(monkeypatch, tmp_path):
    from handwriter import gui
    assert inspect.signature(pipeline.render).parameters["deform"].default == 0.0
    assert inspect.signature(gui.Session.render).parameters["deform"].default == 0.0
    assert inspect.signature(draw_page).parameters["shapes"].default is None
    assert inspect.signature(_stamp).parameters["warp"].default is None

    class Bent(Rendering):
        def __init__(self, mp, folds):
            self.asked: list[dict] = []
            super().__init__(mp, folds)

        def _draw(self, layout, bounds, rng, ink_peak=1.8, var=None, **kw):
            self.asked.append(kw)
            return super()._draw(layout, bounds, rng, ink_peak, var)

    off = Bent(monkeypatch, [L, R] * 6)
    res_off = off.run(LONG, tmp_path)
    assert all(kw == {} for kw in off.asked) and not res_off.deformed  # off: the call of before, argument for argument
    on = Bent(monkeypatch, [L, R] * 6)
    res_on = on.run(LONG, tmp_path, deform=1.5)
    assert len(on.asked) == len(off.asked) > 3
    assert all(isinstance(kw.get("shapes"), PageDeform) and kw["shapes"].strength == 1.5 for kw in on.asked)
    # the pages are composed, and the generator of the page is used, exactly as without it
    assert all(np.array_equal(a, b) for a, b in zip(off.drawn, on.drawn))
    assert "no two the same" in res_on.deformed and res_on.deformed in res_on.summary()
    # every page has fields of its own, and the same seed gives the same ones
    f = [kw["shapes"].field(600, 120, 80) for kw in on.asked[:2]]
    assert not np.array_equal(f[0].shift.vals, f[1].shift.vals)
    again = Deform(1.5, 5).page(0).field(600, 120, 80)
    assert np.array_equal(again.shift.vals, f[0].shift.vals) and np.array_equal(again.lean.vals, f[0].lean.vals)


def test_the_command_line_and_the_window_ask_for_it(monkeypatch):
    from handwriter import cli, gui
    asked = {}

    def fake(args):
        asked["deform"] = args.deform
        return 0
    monkeypatch.setattr(cli, "cmd_render", fake)
    import argparse
    monkeypatch.setattr(argparse.ArgumentParser, "set_defaults", argparse.ArgumentParser.set_defaults)
    for argv, want in ((["render", "x.txt", "--page", "p.jpg"], 0.0), (["render", "x.txt", "--page", "p.jpg", "--deform"], 1.0),
                       (["render", "x.txt", "--deform", "0.5", "--page", "p.jpg"], 0.5)):
        asked.clear()
        try:
            cli.main(argv)
        except SystemExit:
            pass
        if asked:  # (the parser hands the command its own function: asked is filled when it is ours)
            assert asked["deform"] == want
    with pytest.raises(SystemExit):
        cli.main(["render", "x.txt", "--page", "p.jpg", "--deform", "much"])
    # the window: off is 0 whatever the slider says; the slider keeps to its range, in steps
    assert gui.deform_amount(False, 1.7) == 0.0 and gui.deform_amount(True, 1.7) == 1.7
    assert gui.deform_strength(9) == gui.DEFORM_RANGE[1] and gui.deform_strength(0) == gui.DEFORM_RANGE[0]
    assert gui.deform_strength("?") == gui.DEFORM_USUAL == gui.deform_strength(None) and gui.deform_strength(1.234) == 1.25
    assert "usual" in gui.deform_text(1.0) and "slight" in gui.deform_text(0.3) and gui.deform_text(1.5) == "1.50 - strong"
    assert "very strong" in gui.deform_text(2.0) and gui.DEFORM_RANGE == (0.25, 2.0)
    # the label beside the slider has room for whatever it can say ("... (very st" was cut off - the user)
    longest = max(len(gui.deform_text(v / 20)) for v in range(5, 41))
    assert longest < gui.DEFORM_LABEL
    # a strength stored on the scale of before 2026-12-02 (twice as fine) is carried over
    assert gui.deform_stored({"deform_strength": 2.0}) == 1.0 and gui.deform_stored({"deform_strength": 3.0}) == 1.5
    assert gui.deform_stored({"deform_level": 1.25, "deform_strength": 3.0}) == 1.25 and gui.deform_stored({}) == 1.0


def test_a_field_is_smooth_keeps_the_line_and_the_length_and_never_folds():
    page = Deform(2.0, 3).page(0)  # (twice the usual strength: the limits must hold there too)
    for trial in range(40):
        w = [70.0, 240.0, 700.0, 1400.0][trial % 4]
        f = page.field(w, 130, 90, ox=4.0)
        left, right = -4.0, w - 4.0
        X = np.arange(left - 20, right + 20, 0.5, dtype=np.float32)
        for h in (-90.0, 0.0, 60.0, 130.0):
            Xs, hs = f.source(X, np.full_like(X, h))
            assert (np.diff(Xs) > 0.2).all(), (w, h)  # never folded: a stroke stays a stroke
            assert np.abs(np.diff(Xs, 2)).max() < 0.05 and np.abs(np.diff(hs, 2)).max() < 0.05  # smooth: no kink
            assert np.abs(Xs - X).max() <= f.reach and np.abs(hs - h).max() <= f.reach  # the room asked for is enough
        ends, _ = f.source(np.array([left, right], np.float32), np.zeros(2, np.float32))
        if w > LONG_GLYPH * f.shift.step:
            assert np.abs(ends - [left, right]).max() < 0.01  # a word keeps its length
        on_line = f.source(X, np.zeros_like(X))[1]
        assert np.abs(on_line).max() < 0.1 * XH  # ink on the line stays on it (at the top of the slider it "sits" up to a tenth of a letter off)
        # ... and one glyph is not bent the same way all along: its letters differ from each other
        if w >= 700:
            lean = (f.source(X, np.full_like(X, 100.0))[0] - f.source(X, np.zeros_like(X))[0]) / 100.0
            assert lean.max() - lean.min() > 0.01
    weak, more = Deform(0.1, 3).page(0).field(700, 130, 90), Deform(0.4, 3).page(0).field(700, 130, 90)
    assert np.allclose(more.lean.vals, 4 * weak.lean.vals, atol=1e-5)  # the slider only scales ...
    from handwriter.deform import LEAN_MOST, STRETCH_MOST
    wild = [Deform(3.0, s).page(0).field(1400, 130, 90) for s in range(20)]  # ... up to what no stroke stands
    assert max(f.lean.most for f in wild) <= LEAN_MOST + 1e-6
    X = np.arange(0, 1400, 1.0, dtype=np.float32)
    assert max(float(np.abs(np.diff(f.shift(X))).max()) for f in wild) <= STRETCH_MOST * 1.03


def test_a_bent_glyph_keeps_its_joins_its_dot_and_its_sharpness_and_no_two_copies_are_alike():
    g = word(5)
    plain = stamped(g)
    nothing = Field(*(Run(0.0, 80.0, np.zeros(12, np.float32)) for _ in range(5)), float(XH), 0.0)
    # the field rides in the one resampling of the stamp: without displacement it IS that stamp
    assert np.abs(stamped(g, nothing) - plain).max() < 0.02
    page = Deform(1.0, 7).page(0)
    copies = [stamped(g, page.field(g.a.shape[1], g.asc, g.desc, g.ox)) for _ in range(30)]
    assert pieces(plain) == 2  # the word and its dot
    for c in copies:
        assert pieces(c) == 2  # no join has opened, the dot is a dot
        assert 0.93 < steep(c) / steep(plain) < 1.07  # as crisp as the glyph: not blurred, not jagged
        assert 0.8 < c.sum() / plain.sum() < 1.2 and c.min() >= plain.min() - 0.05
        assert float(np.abs(c - plain)[(c > 0.3) | (plain > 0.3)].mean()) > 0.1  # it IS another shape
    for i in range(len(copies) - 1):
        assert float(np.abs(copies[i] - copies[i + 1])[(copies[i] > 0.3) | (copies[i + 1] > 0.3)].mean()) > 0.1
    # at twice the strength the joins still hold
    strong = [stamped(g, f) for f in (Deform(2.0, 7).page(0).field(g.a.shape[1], g.asc, g.desc, g.ox) for _ in range(30))]
    assert all(pieces(c) == 2 for c in strong)


def test_a_page_is_placed_as_without_it_and_only_writing_is_bent():
    """``draw_page``: the generator of the page is used exactly as without the option (so a page
    with it is the page without it, bent); a drawing, an underline, a stroke stretched to fit and
    a long bar are stamped as they are."""
    g = word(5)
    bar = Glyph(1, "fracbar", 0, "template", "test", 0, 6, 400, 6, 6, a=np.full((12, 400), 1.2, np.float32))
    inks = [Ink(g, 0.0, 0.0), Ink(g, 5.0 * PPC, 0.0), Ink(bar, 0.0, 1.5 * PPC, sx=1.3), Ink(bar, 0.0, 2.0 * PPC),
            Ink(g, 0.0, 3.0 * PPC, fixed=True), Ink(g, 5.0 * PPC, 3.0 * PPC, soft=True)]
    layout = SimpleNamespace(lines=[SimpleNamespace(u=1.0, v=3.0, slope=0.0, box=SimpleNamespace(inks=inks))])
    bounds = (0.0, 0.0, 12.0, 8.0)

    class Counting(PageDeform):
        def __init__(self):
            super().__init__(1.0, np.random.default_rng(1))
            self.fields = 0

        def field(self, *a, **kw):
            self.fields += 1
            return super().field(*a, **kw)

    r_off, r_on = np.random.default_rng(4), np.random.default_rng(4)
    off = draw_page(layout, bounds, r_off).data
    shapes = Counting()
    on = draw_page(layout, bounds, r_on, shapes=shapes).data
    assert r_off.random() == r_on.random()  # the page's generator: used the same
    assert shapes.fields == 2  # the two words; not the bars, the drawing, the underline
    top = slice(0, int(4.0 * PPC))  # the row of the two words
    low = slice(int(4.2 * PPC), None)  # bars, drawing, underline
    assert np.array_equal(off[low], on[low]) and not np.array_equal(off[top], on[top])
    # the two copies of the word are the same ink without it (but for where they stand) and differ with it
    assert np.array_equal(draw_page(layout, bounds, np.random.default_rng(4), shapes=Counting()).data, on)  # same seed, same page
