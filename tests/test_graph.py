"""The [graph] block: its notation, its geometry, and that the ink lies where the mathematics is."""
from __future__ import annotations

import numpy as np
import pytest

from handwriter import graphspec as gs
from handwriter.check import check_document
from handwriter.compose import Area, Composer
from handwriter.document import Graph, parse_document
from handwriter.graph import Drawer, Pen, graph_box
from handwriter.ink import PPC

from test_layout import hand, make_lib

C = float(PPC)


def spec(text: str) -> gs.GraphSpec:
    errors: list = []
    g = gs.parse_graph(list(enumerate(text.strip().splitlines(), 2)), 1, lambda l, c, m: errors.append((l, m)))
    assert not errors, errors
    return g


def errors_of(text: str) -> list[tuple[int, str]]:
    doc = parse_document(text)
    return [(p.line, p.message) for p in doc.problems if p.severity == "error"]


@pytest.mark.parametrize("src, x, want", [
    ("2/(9x)", 2.0, 1 / 9), ("x^2 - 2x + 1", 3.0, 4.0), ("-x^2", 2.0, -4.0), ("2sin(pi/2)x", 3.0, 6.0),
    ("|x - 5|", 2.0, 3.0), ("0,5x", 4.0, 2.0), ("0.5x", 4.0, 2.0), ("sqrt(x)(1 - x)", 4.0, -6.0), ("e^(-x)", 0.0, 1.0),
    ("2^-x", 1.0, 0.5), ("xy", 3.0, 21.0), ("ln(e^x)", 2.0, 2.0), ("x²", 3.0, 9.0), ("2·x − 1", 3.0, 5.0),
])
def test_expressions(src, x, want):
    assert float(gs.evaluate(gs.parse_expr(src), x, 7.0)) == pytest.approx(want)


def test_nothing_is_evaluated_by_python():
    for bad in ("__import__('os')", "x.real", "exec(x)", "lambda: 1", "x if x else y", "foo(x)", "x;y", "2 ** x"):
        with pytest.raises(gs.GraphError):
            gs.parse_expr(bad)


def test_labels_of_marks_are_written_as_by_hand():
    tex = lambda s: gs.to_tex(gs.parse_expr(s))
    assert tex("1/3") == r"\frac{1}{3}"
    assert tex("0.5") == "0{,}5" and tex("0,5") == "0{,}5"
    assert tex("pi/2") == r"\frac{\pi}{2}"
    assert tex("-2") == "-2"


def test_errors_carry_their_line():
    text = "Текст\n\n[graph]\nx: -1 .. 3\ny: -1 .. 3\ncurve: y = foo(x)\nbogus: 1\ncurve: y = x + 100\n[end]\n"
    found = errors_of(text)
    assert [l for l, _ in found] == [6, 7]
    assert "unknown name" in found[0][1] and "unknown line" in found[1][1]
    # a curve of which nothing is in the picture is not left out silently
    text = "[graph]\nx: -1 .. 3\ny: -1 .. 3\ncurve: y = x + 100\nhatch: x > 5\n[end]\n"
    assert [l for l, _ in errors_of(text)] == [4, 5]
    assert errors_of("[graph]\nx: 0 .. 1\ny: 0 .. 1\ncurve: y = x\n") == [(1, "[graph] is not closed with [end]")]
    assert errors_of("[graph]\ncurve: y = x\n[end]\n")[0][0] == 1  # no axes given
    assert errors_of("[end]\n")[0][0] == 1


def test_a_graph_is_a_block_and_its_labels_are_checked():
    doc = parse_document("Так:\n\n[graph]\nx: -1 .. 2\ny: -1 .. 2\ncurve: y = x^2 $y = x^2$\nmark x: 1\n[end]\n\nтоді\n")
    assert doc.ok and [type(b).__name__ for b in doc.blocks] == ["Paragraph", "Graph", "Paragraph"]
    g = doc.blocks[1].spec
    assert (g.ux, g.uy) == (4.0, 4.0)  # the largest of the usual units that fits
    assert [m.label.src for m in g.marks] == ["1"]
    # a label with a symbol that cannot be written is found by the checker, with its line
    doc = parse_document("[graph]\nx: -1 .. 2\ny: -1 .. 2\ncurve: y = x $y = \\omega$\n[end]\n")
    h = hand()
    h.words = None
    res = check_document(doc, make_lib(), h)
    assert any(p.line == 4 and "omega" in p.message for p in res.problems)


def test_curves_as_geometry():
    g = spec("x: -2 .. 2\ny: -2 .. 2\ncurve: x^2 + y^2 = 0.25 if x >= 0, y >= 0\ncurve: y = 1/x\ncurve: x = 0,5 dashed")
    (arc,) = gs.curve_runs(g, g.curves[0])
    r = np.hypot(arc[:, 0], arc[:, 1])
    assert np.abs(r - 0.5).max() < 2e-3 and arc[:, 0].min() >= 0 and arc[:, 1].min() >= 0
    # the two branches of 1/x are two strokes, nothing joins them through the pole
    runs = gs.curve_runs(g, g.curves[1])
    assert len(runs) == 2 and all((np.sign(a[:, 0]) == np.sign(a[0, 0])).all() for a in runs)
    (line,) = gs.curve_runs(g, g.curves[2])
    assert np.allclose(line[:, 0], 0.5) and g.curves[2].dashed
    # an implicit curve with a pole draws no line along the pole
    g = spec("x: -2 .. 2\ny: -2 .. 2\ncurve: x*y = 1")
    for a in gs.curve_runs(g, g.curves[0]):
        assert np.abs(a[:, 0] * a[:, 1] - 1).max() < 0.02
    xs, ys, mask = gs.region(spec("x: 0 .. 1\ny: 0 .. 1\nhatch: x^2 + y^2 <= 0,25, x >= 0"), [])
    assert mask.all()
    g = spec("x: 0 .. 1\ny: 0 .. 1\nhatch: x^2 + y^2 <= 0,25, x >= 0")
    assert gs.region(g, g.hatches[0].conds)[2].mean() == pytest.approx(np.pi / 16, abs=0.01)


def drawn(text: str, seed: int = 3):
    h = hand(seed)
    d = Drawer(h, spec(text), np.random.default_rng(seed), Pen(h.lib, np.random.default_rng(seed)))
    return d


def test_the_ink_of_a_curve_lies_on_the_curve():
    d = drawn("x: -1 .. 2\ny: -1 .. 3\nunit: 3\ncurve: y = x^2 if x >= 0.3, x <= 1.6")
    d.curves()
    ys, xs = np.where(d.canvas > 0.5)
    x = d.g.x0 + (xs - d.left) / d.ux
    y = d.g.y0 - (ys - d.top) / d.uy
    t = np.linspace(0.3, 1.6, 4000)
    dist = np.hypot((x[:, None] - t[None, ::8]) * d.g.ux, (y[:, None] - t[None, ::8] ** 2) * d.g.uy).min(1)
    assert dist.max() < 0.19  # cells: the stroke (half of it: 0.08) and the unrest of the hand (raised twice), nothing else
    covered = np.hypot((t[None, ::40] - x[:, None]) * d.g.ux, (t[None, ::40] ** 2 - y[:, None]) * d.g.uy).min(0)
    assert covered.max() < 0.1  # ... and no part of the curve is missing


def test_hatching_stays_inside_its_region():
    d = drawn("x: -0.5 .. 2\ny: -0.5 .. 2\nunit: 4\nhatch: x >= 0.25, x <= 1.5, y >= 0.25, y <= 1.25")
    d.hatching()
    ys, xs = np.where(d.canvas > 0.5)
    x = d.g.x0 + (xs - d.left) / d.ux
    y = d.g.y0 - (ys - d.top) / d.uy
    tol = 0.12 / 4
    assert len(xs) > 2000
    assert x.min() > 0.25 - tol and x.max() < 1.5 + tol and y.min() > 0.25 - tol and y.max() < 1.25 + tol
    # the strokes reach all parts of the region
    hist, _, _ = np.histogram2d(x, y, bins=(5, 4), range=((0.25, 1.5), (0.25, 1.25)))
    assert (hist > 0).all()


def test_hatching_is_made_by_a_hand():
    """Strokes of a hatching are not a ruled pattern: their direction and their distance differ a
    little from stroke to stroke - and still no two of them cross."""
    d = drawn("x: -0.5 .. 3\ny: -0.5 .. 3\nunit: 4\nhatch: x >= 0.25, x <= 2.75, y >= 0.25, y <= 2.75", seed=5)
    strokes = []
    plain = d.straight
    d.straight = lambda a, b, **kw: (strokes.append((np.asarray(a, float), np.asarray(b, float))), plain(a, b, **kw))[1]
    d.hatching()
    assert len(strokes) >= 12
    ang = np.array([np.degrees(np.arctan2(*(b - a)[::-1])) % 180.0 for a, b in strokes])
    assert 0.4 < ang.std() < 4.0, ang.std()
    assert np.abs(ang - np.median(ang)).max() < 9.0
    mids = np.array([0.5 * (a + b) for a, b in strokes])
    across = np.sort((mids[:, 1] - np.tan(np.radians(np.median(ang))) * mids[:, 0]) * np.cos(np.radians(np.median(ang))))
    gaps = np.diff(across) / PPC
    assert gaps.std() > 0.02 and gaps.min() > 0.12, (gaps.std(), gaps.min())

    def cross(p, q, r, t) -> bool:
        o = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        return o(p, q, r) != o(p, q, t) and o(r, t, p) != o(r, t, q)

    for i in range(len(strokes)):
        for j in range(i + 1, len(strokes)):
            assert not cross(*strokes[i], *strokes[j]), (i, j)


def test_a_drawing_is_reproduced_by_its_seed_and_reported():
    g = spec("x: -1 .. 2\ny: -1 .. 2\ncurve: y = 1 - x $y = 1 - x$\nmark x: 1\nmark y: 1\npoint: (1; 0) $a$")
    boxes = []
    for seed in (4, 4, 5):
        h = hand(seed)
        from handwriter import graph as gr
        gr._PENS.clear()
        box, cross = graph_box(h, g, np.random.default_rng(seed))
        boxes.append(box)
        assert any("drawing" in k for k in h.report["synthesized"])
    a, b, c = (bx.inks[0].g.a for bx in boxes)
    assert a.shape == b.shape and np.array_equal(a, b)
    assert a.shape != c.shape or not np.array_equal(a, c)
    labels = sorted(k.g.label for k in boxes[0].inks[1:])
    assert labels == sorted(["x", "y", "0", "1", "1", "a", "y", "eq", "1", "minus", "x"])
    assert boxes[0].inks[0].fixed and not boxes[0].inks[1].fixed


def test_axes_stand_on_printed_lines():
    h = hand(1)
    comp = Composer(h, np.random.default_rng(1))
    doc = parse_document("тоді\n\n[graph]\nx: -1 .. 2\ny: -1 .. 2\nunit: 2\ncurve: y = x\n[end]\n\nтоді\n")
    pages, overflow = comp.compose(doc, [Area(2.0, 30.0, 3.0, 40.0, 3.0)])
    assert not overflow and not comp.problems
    lines = pages[0].lines
    assert [ln.kind for ln in lines] == ["text", "graph", "text"]
    gline = lines[1]
    box, cross = gline.box, None
    glyph = box.inks[0]
    # where the axes cross: the reference row of the glyph, and `left` px right of its first column
    assert gline.v == pytest.approx(round(gline.v))
    # the text above ends over the drawing and the text below starts under it
    top, bottom = gline.v - box.asc / C, gline.v + box.desc / C
    assert lines[0].v < top and lines[2].v - 1.0 > bottom - 0.6
    assert isinstance(doc.blocks[1], Graph)


def test_a_line_drawn_by_hand_has_no_ripple_that_repeats():
    """The unrest of the hand is noise, not a wave: the short humps of a line are small against
    its bow and no two are alike.  (As single sine waves with random sizes they were, on one
    line in twenty, a ripple of half a cell as strong as the bow - "made on purpose", the user.)"""
    from handwriter.graph import AMP_AXIS, hand_unrest

    def parts(w: np.ndarray, step: float = 2.0) -> tuple[float, float, float]:
        n = len(w)
        x = np.arange(n)
        w = w - np.polyval(np.polyfit(x, w, 1), x)
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(w * win)) ** 2
        f = np.fft.rfftfreq(n, d=step) * PPC  # waves per cell
        norm = (win ** 2).sum() * n / 2.0
        short = f > 1 / 0.85
        k = int(np.argmax(spec[short]))
        one = float(spec[short][max(0, k - 1):k + 2].sum() / spec[short].sum())  # how much of the short part is ONE wave
        return float(np.sqrt(spec[short].sum() / norm)), float(np.sqrt(spec[~short][1:].sum() / norm)), one

    s = np.arange(0.0, 12.0 * PPC, 2.0)
    rows = np.array([parts(hand_unrest(np.random.default_rng(seed), s, AMP_AXIS)) for seed in range(300)])
    assert rows[:, 0].max() < 1.2, rows[:, 0].max()  # px: the short humps stay small on every line
    assert 0.3 < np.median(rows[:, 0]) < 0.7  # ... and are there on every line (a line is not a smooth bow)
    assert np.median(rows[:, 2]) < 0.5 and not ((rows[:, 0] > 0.8) & (rows[:, 2] > 0.6)).any()  # never one wave, repeated
    assert np.median(rows[:, 1]) > 2.5 * np.median(rows[:, 0])  # the bow of the line is what one sees
    assert (rows[:, 1] > 6.0).any() and (rows[:, 1] < 2.0).any()  # lines differ: well bowed, nearly straight
    a, b = (hand_unrest(np.random.default_rng(seed), s, AMP_AXIS) for seed in (3, 3))
    assert np.array_equal(a, b)
    assert len(hand_unrest(np.random.default_rng(1), np.array([0.0, 2.0, 4.0]), AMP_AXIS)) == 3  # a very short stroke
