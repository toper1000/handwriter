"""Writing that shows through the paper (``handwriter/showthrough.py``) and photos used again when
the text takes more pages than photos were given: which pages belong to one leaf, where the other
side appears, that the page's own writing is untouched, and that nothing changes when it is off."""
from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from handwriter import pipeline, showthrough
from handwriter.document import parse_document
from handwriter.grid import _STEP, Grid, Surface
from handwriter.ink import PPC, InkColour, PageRaster
from handwriter.render import composite

from test_layout import hand

L, R = "right", "left"  # PageGeom.fold of a left-hand page (fold on its right) and of a right-hand page


def geom(fold: str, left: float = 1.0, right: float = 21.0, top: float = 1.0, bottom: float = 31.0, **kw):
    g = dict(grid=None, left=left, right=right, top=top, bottom=bottom, fold=fold, margin_u=None,
             text_left=left + 1.0, text_right=right - 1.5, first_base=int(top) + 2, last_base=int(bottom) - 2,
             start_base=int(top) + 2, ink_colour=None, ink_level=None)
    g.update(kw)
    return SimpleNamespace(**g)


def raster(g, fill: float = 0.0) -> PageRaster:
    u0, v0 = np.floor(g.left) - 1, np.floor(g.top) - 1
    w, h = int((np.ceil(g.right) + 1 - u0) * PPC), int((np.ceil(g.bottom) + 1 - v0) * PPC)
    return PageRaster(np.full((h, w), fill, np.float32), float(u0), float(v0), PPC)


def blob(r: PageRaster, u: float, v: float, amount: float = 1.6, half: float = 0.25) -> None:
    x, y, k = int((u - r.u0) * PPC), int((v - r.v0) * PPC), int(half * PPC)
    r.data[y - k:y + k, x - k:x + k] = amount


def centre(r: PageRaster) -> tuple[float, float]:
    ys, xs = np.nonzero(r.data > 0.035)
    return r.u0 + (xs.mean() + 0.5) / PPC, r.v0 + (ys.mean() + 0.5) / PPC


def at(r: PageRaster, u: float, v: float, half: float = 0.15) -> np.ndarray:
    x, y, k = int((u - r.u0) * PPC), int((v - r.v0) * PPC), int(half * PPC)
    return r.data[y - k:y + k, x - k:x + k]


def test_a_right_hand_page_and_the_left_hand_page_after_it_are_one_leaf():
    assert showthrough.leaves([L, R, L, R, L]) == {1: 2, 2: 1, 3: 4, 4: 3}  # the first page: nothing behind it
    assert showthrough.leaves([R, L, R, L]) == {0: 1, 1: 0, 2: 3, 3: 2}  # ... unless it is a right-hand page
    assert showthrough.leaves([L, R]) == {} and showthrough.leaves([R]) == {} and showthrough.leaves([]) == {}
    # photos out of order: only what can be the two sides of a leaf
    assert showthrough.leaves([R, R, R]) == {} and showthrough.leaves([L, L, L]) == {}
    assert showthrough.leaves([L, L, R, L, R, R, L]) == {2: 3, 3: 2, 5: 6, 6: 5}
    assert showthrough.leaves(["unknown", L]) == {0: 1, 1: 0}  # (a page whose fold was not found is laid out as a right-hand page)
    said = " ".join(showthrough.describe([L, R, L, R, R]))
    assert "pages 2 and 3" in said and "pages 4 and 5 are both right-hand" in said
    assert "nothing was added" in " ".join(showthrough.describe([L, L]))


def test_the_other_side_appears_mirrored_about_the_fold_and_only_on_the_paper():
    front, back = geom(R, left=2.0, right=22.0), geom(L, left=1.0, right=21.0)  # folds at u = 2 and at u = 21
    ink_f, ink_b = raster(front), raster(back)
    blob(ink_b, 16.0, 9.0)  # 5 cells from the fold of the back page, 8 below its top edge
    leaf = showthrough.Leaf(0.0, 0.0, showthrough.STRENGTH)
    seen = showthrough.through(ink_f, front, ink_b, back, leaf, np.random.default_rng(1))
    assert seen.data.shape == ink_f.data.shape and (seen.u0, seen.v0) == (ink_f.u0, ink_f.v0)
    u, v = centre(seen)
    assert abs(u - 7.0) < 0.12 and abs(v - 9.0) < 0.12  # 5 cells from the fold of this page, the same height
    # a firm stroke: a few hundredths of density - what was measured on his pages
    assert 0.05 < float(np.median(at(seen, 7.0, 9.0))) < 0.2  # behind a broad patch of firm ink: about STRENGTH, more or less with the paper
    # ... and seen from the other side, the first page is where it is
    blob(ink_f, 20.0, 25.0)
    u, v = centre(showthrough.through(ink_b, back, ink_f, front, leaf, np.random.default_rng(2), first=False))
    assert abs(u - 3.0) < 0.12 and abs(v - 25.0) < 0.12
    # nothing beyond the paper of this page, whatever the other page holds
    full = raster(back, 1.6)
    seen = showthrough.through(ink_f, front, full, back, leaf, np.random.default_rng(3))
    us = seen.u0 + (np.arange(seen.data.shape[1]) + 0.5) / PPC
    vs = seen.v0 + (np.arange(seen.data.shape[0]) + 0.5) / PPC
    assert not seen.data[:, (us < front.left) | (us > front.right)].any()
    assert not seen.data[(vs < front.top) | (vs > front.bottom)].any()
    inside = seen.data[np.ix_((vs > 5) & (vs < 25), (us > 5) & (us < 19))]
    assert inside.min() > 0.01 and np.percentile(inside, 1) > 0.03  # all over the page, unevenly (the paper)


def test_the_margin_lines_of_the_two_sides_lie_on_each_other():
    """Where a page turns into the gutter is known to a cell or two; where its red margin line is,
    to a tenth.  The mirror is set by the margin lines: text that begins a cell after the line of
    its page begins a cell before the line of the other side, seen through - not ON it (user)."""
    # the leaf of the user's example (blank-6 / blank-7) and the worst one (blank-20 / blank-21)
    for fl, fm, ft, fb, bl, br, bm, bt, bb, want in ((0.42, 28.90, 2.92, 43.58, 1.25, 35.19, 6.06, 3.58, 44.58, (35, 1)),
                                                     (2.96, 29.94, 2.29, 42.67, 0.38, 34.12, 5.02, 3.83, 44.62, (35, 2))):
        front = geom(R, left=fl, right=fm + 3.7, top=ft, bottom=fb, margin_u=fm)
        back = geom(L, left=bl, right=br, top=bt, bottom=bb, margin_u=bm)
        s, dv = showthrough.register(front, back)
        assert (s, dv) == want
        assert abs((s - bm) - fm) < 0.25 and abs((s - fm) - bm) < 0.25  # line on line, from both sides
        assert showthrough.register(back, front) == (s, -dv)
        # ... and the ink: something written one cell after the margin line of the back page
        ink_b = raster(back)
        blob(ink_b, bm + 1.0, 10.0)
        seen = showthrough.through(raster(front), front, ink_b, back, showthrough.Leaf(0.0, 0.0, showthrough.STRENGTH),
                                   np.random.default_rng(4))
        u, v = centre(seen)
        assert abs(u - (fm - 1.0)) < 0.25 and abs(v - (10.0 - dv)) < 0.15, (u, v)
    # a page without a margin line: by the folds, as before
    assert showthrough.register(geom(R, left=2.0, right=22.0), geom(L, left=1.0, right=21.0)) == (23, 0)


def test_a_light_stroke_shows_less_than_a_firm_one_and_an_empty_page_not_at_all():
    front, back = geom(R), geom(L)
    leaf = showthrough.Leaf(0.0, 0.0, showthrough.STRENGTH)
    peak = []
    for amount in (0.4, 1.0, 1.8):
        ink_b = raster(back)
        blob(ink_b, 10.0, 10.0, amount)
        peak.append(float(np.median(at(showthrough.through(raster(front), front, ink_b, back, leaf, np.random.default_rng(5)),
                                       12.0, 10.0))))
    assert peak[0] < 0.45 * peak[2] and peak[1] < 0.9 * peak[2] and peak[0] > 0.0
    assert not showthrough.through(raster(front), front, raster(back), back, leaf, np.random.default_rng(5)).data.any()
    a, b, c = showthrough.Leaf.of(7, 3), showthrough.Leaf.of(7, 3), showthrough.Leaf.of(7, 5)
    assert a == b and a != c and abs(a.miss_u) <= 0.15 and 0.08 < a.strength < 0.17


def flat_grid(w: int, h: int, pitch: float) -> Grid:
    """A page photographed square on: u = x / pitch, v = y / pitch."""
    lat = (h // _STEP + 1, w // _STEP + 1)
    cu = np.zeros((2, 2))
    cu[0, 0] = cu[1, 0] = (w - 1) / (2 * pitch)
    cv = np.zeros((2, 2))
    cv[0, 0] = cv[0, 1] = (h - 1) / (2 * pitch)
    return Grid(Surface(cu, (h, w), lat), Surface(cv, (h, w), lat), (h, w), (pitch, pitch), np.ones(lat, bool),
                np.ones(lat, np.float32))


def test_what_lies_under_the_ink_leaves_the_ink_as_it_is():
    h, w, pitch = 240, 320, 20.0
    rng = np.random.default_rng(0)
    photo = np.clip(rng.normal(200, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    grid = flat_grid(w, h, pitch)
    canvas = PageRaster(np.zeros((int(12 * PPC), int(16 * PPC)), np.float32), 0.0, 0.0, PPC)
    canvas.data[int(3 * PPC):int(3.2 * PPC), int(2 * PPC):int(8 * PPC)] = 1.5  # a stroke of the page itself
    under = PageRaster(np.zeros_like(canvas.data), 0.0, 0.0, PPC)
    under.data[int(7 * PPC):int(9 * PPC), int(4 * PPC):int(12 * PPC)] = 0.07  # the other side, elsewhere on the page
    colour = InkColour(np.array([0.0, 1.0, 2.0], np.float32), np.array([[0, 0, 0], [1.0, 0.9, 0.5], [2.0, 1.8, 1.0]], np.float32))
    plain = composite(photo, grid, canvas, colour)
    assert np.array_equal(plain, composite(photo, grid, canvas, colour, under=None))
    both = composite(photo, grid, canvas, colour, under=under, tint=showthrough.TINT)
    stroke = np.zeros((h, w), bool)
    stroke[int(2.8 * pitch):int(3.4 * pitch), int(1.8 * pitch):int(8.2 * pitch)] = True
    assert (plain[stroke] != photo[stroke]).any()
    assert np.array_equal(both[stroke], plain[stroke])  # the writing of the page: the same pixels
    shade = np.zeros((h, w), bool)
    shade[int(7.3 * pitch):int(8.7 * pitch), int(4.3 * pitch):int(11.7 * pitch)] = True
    drop = photo[shade].astype(float) - both[shade].astype(float)
    assert 8 < drop.mean() < 22  # a few per cent darker ...
    assert abs(drop[:, 0].mean() - drop[:, 1].mean()) < 1.0 and drop[:, 2].mean() < drop[:, 0].mean()  # ... and grey
    rest = ~(stroke | shade)
    rest[int(6.5 * pitch):int(9.5 * pitch), int(3.5 * pitch):int(12.5 * pitch)] = False
    assert np.array_equal(both[rest], photo[rest])  # everything else: the photo, bit for bit
    with pytest.raises(ValueError):
        composite(photo, grid, canvas, colour, under=PageRaster(np.zeros((10, 10), np.float32), 0.0, 0.0, PPC))


class Rendering:
    """``pipeline.render`` with everything that touches a photo replaced: what is drawn for which
    page, in which order, and what is laid onto which photo."""

    def __init__(self, monkeypatch, folds: list[str]):
        self.geoms = {f"p{i}.jpg": geom(f, bottom=13.0) for i, f in enumerate(folds)}  # short pages: a few lines each
        self.photos = [Path(n) for n in self.geoms]
        self.drawn: list[np.ndarray] = []
        self.laid: list[dict] = []
        monkeypatch.setattr(pipeline, "load_photo", lambda p: SimpleNamespace(rgb=np.zeros((4, 4, 3), np.uint8), path=Path(p)))
        monkeypatch.setattr(pipeline, "page_geometry", lambda p, ph=None: self.geoms[Path(p).name])
        monkeypatch.setattr(pipeline, "make_hand", lambda lib, rng: self._hand(rng))
        monkeypatch.setattr(pipeline, "draw_page", self._draw)
        monkeypatch.setattr(pipeline, "composite", self._composite)
        monkeypatch.setattr(pipeline, "save_like", lambda photo, rgb, target: Path(target))

    @staticmethod
    def _hand(rng):
        h = hand(0)
        h.rng = rng
        if h.prose is not None:
            h.prose.rng = rng
        return h

    def _draw(self, layout, bounds, rng, ink_peak=1.8, var=None):
        u0, v0, u1, v1 = bounds
        data = np.zeros((int((v1 - v0) * 8), int((u1 - u0) * 8)), np.float32)
        for k, line in enumerate(layout.lines):
            data[min(int((line.v - v0) * 8), data.shape[0] - 1), :] = 1.0 + float(rng.random())  # (the generator is used, as by the real one)
        self.drawn.append(data.copy())
        return PageRaster(data, float(u0), float(v0), 8)

    def _composite(self, rgb, grid, canvas, colour, soften=0.0, debug=None, **kw):
        self.laid.append({"photo": rgb, "ink": canvas.data.copy(), **kw})
        return np.zeros((4, 4, 3), np.uint8)

    def run(self, text: str, tmp_path, **kw):
        lib = hand(0).lib
        colour = InkColour(np.array([0.0, 2.0], np.float32), np.array([[0, 0, 0], [2, 2, 1]], np.float32))
        return pipeline.render(parse_document(text), self.photos, lib, tmp_path, seed=5, name="t", colour=colour, **kw)


LONG = "\n\n".join(["$$ x = 2 + y $$"] * 26) + "\n"


def test_show_through_is_off_unless_asked_for_and_then_only_adds_what_is_behind(monkeypatch, tmp_path):
    from handwriter import cli, gui
    assert inspect.signature(pipeline.render).parameters["show_through"].default is False
    assert inspect.signature(gui.Session.render).parameters["show_through"].default is False
    monkeypatch.setattr(showthrough, "through", lambda front, fg, back, bg, leaf, rng, first=True: PageRaster(
        np.full_like(front.data, 0.01), front.u0, front.v0, front.ppc))
    off = Rendering(monkeypatch, [L, R] * 6)
    res_off = off.run(LONG, tmp_path)
    pages = len(res_off.outputs)
    assert 5 <= pages <= 12 and not res_off.through and not res_off.looped
    assert all("under" not in call for call in off.laid)  # off: the call is the call of before
    on = Rendering(monkeypatch, [L, R] * 6)
    res_on = on.run(LONG, tmp_path, show_through=True)
    assert len(on.drawn) == len(off.drawn) == pages
    assert all(np.array_equal(a, b) for a, b in zip(off.drawn, on.drawn))  # every page is drawn once, in order, the same
    assert all(np.array_equal(a["ink"], b["ink"]) for a, b in zip(off.laid, on.laid))  # ... and laid on its photo the same
    # pages 2 and 3 are one leaf, 4 and 5 ...; the first page and a last right-hand page have nothing behind them
    assert ["under" in call for call in on.laid] == [i in showthrough.leaves(([L, R] * 6)[:pages]) for i in range(pages)]
    assert ["under" in call for call in on.laid][:4] == [False, True, True, True]
    assert any("pages 2 and 3" in t for t in res_on.through) and "pages 2 and 3" in res_on.summary()
    assert res_on.report.keys() == res_off.report.keys()
    with pytest.raises(SystemExit):
        cli.main(["render", "x.txt", "--page", "p.jpg", "--show-through", "yes"])


def test_photos_are_used_again_when_the_text_takes_more_pages_than_were_given(monkeypatch, tmp_path):
    two = Rendering(monkeypatch, [L, R])
    res = two.run(LONG, tmp_path, show_through=True)
    pages = len(res.outputs)
    assert pages > 2 and not res.overflow
    assert "not enough page photos" in res.looped and f"took {pages} pages" in res.looped and res.looped in res.summary()
    assert [p.name for p in res.outputs] == [f"t_p{i + 1}.jpg" for i in range(pages)]
    # the same sides again and again: every right-hand page with the left-hand page after it
    assert ["under" in call for call in two.laid] == [i in showthrough.leaves(([L, R] * 6)[:pages]) for i in range(pages)]
    # enough photos: nothing is said, and the pages are the pages of the first photos
    many = Rendering(monkeypatch, [L, R] * 6)
    res2 = many.run(LONG, tmp_path)
    assert not res2.looped and len(res2.outputs) == pages
    assert all(np.array_equal(a, b) for a, b in zip(two.drawn, many.drawn))
    from handwriter import gui
    said = gui.looped_message(5, 2)
    assert "5 pages" in said and "2 photos" in said and "page 3 is written on the photo of page 1" in said
    assert "1 photo," in gui.looped_message(3, 1)
    assert "not enough page photos" in gui.after_render_notes(res, pages, 2).replace("There were not enough", "not enough")
    assert gui.after_render_notes(res2, pages, 12) == ""
    alone = Rendering(monkeypatch, [R, R, R, R, R, R, R, R, R, R, R, R]).run(LONG, tmp_path, show_through=True)
    assert "Nothing shows through" in gui.after_render_notes(alone, pages, 12)
