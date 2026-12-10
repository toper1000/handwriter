"""The analysis of a photo of an empty page (``handwriter.page``), on pages drawn here."""
from __future__ import annotations

import functools

import cv2
import numpy as np

from handwriter.page import analyze_page

CELL = 48  # pixels of a square in the drawn photo


def drawn_page(faded: float = 0.0, seed: int = 1) -> tuple[np.ndarray, float]:
    """A photo of a right-hand notebook page on a desk - the fold on its left with the edges of
    the other pages beside it, the red margin line on its right - and how many cells lie between
    the fold and the margin line.  ``faded``: so many cells beside the fold are bare, brighter
    paper: the page rises into the fold there and its squares cannot be seen."""
    rng = np.random.default_rng(seed)
    h, w = 2100, 1700
    img = np.full((h, w, 3), 95.0, np.float32)  # the desk
    x_fold, x_edge = 90, 90 + 31 * CELL + 20
    y_top, y_bot = 110, 110 + 39 * CELL + 30
    img[y_top - 12:y_bot + 14, 20:x_fold - 10] = 150.0  # the pages of the other side, seen at an angle
    img[y_top:y_bot, x_fold:x_edge] = 232.0  # the paper
    bare = x_fold + int(faded * CELL)
    if faded:
        img[y_top:y_bot, x_fold:bare] = 240.0
    line = np.array([196.0, 204.0, 222.0], np.float32)
    first = x_fold + int(0.6 * CELL)
    for x in range(first, x_edge - 4, CELL):
        if x >= bare:
            img[y_top:y_bot, x:x + 2] = line
    for y in range(y_top + int(0.5 * CELL), y_bot - 4, CELL):
        img[y:y + 2, bare:x_edge] = line
    margin = first + 27 * CELL
    img[y_top:y_bot, margin:margin + 2] = np.array([228.0, 150.0, 150.0], np.float32)
    img[y_top - 6:y_bot + 8, x_fold - 10:x_fold] = 55.0  # the crease of the fold
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return np.clip(img, 0, 255).astype(np.float32) / 255.0, (margin + 1 - x_fold) / CELL


@functools.lru_cache(maxsize=None)
def analysed(faded: float):
    """A drawn page analysed, and the cells drawn between its fold and its margin line - once for
    all tests that look at that page (the analysis of a photo takes twenty seconds)."""
    photo, cells = drawn_page(faded)
    return analyze_page(photo, with_ink=False), cells


def test_a_page_begins_at_its_fold_also_where_the_squares_fade_before_it():
    """Towards the back of a notebook the squares of a right-hand page fade a cell and a half
    before the fold.  The end of the squares was taken for the edge of the page, and writing began
    three cells from the fold instead of one."""
    for faded in (0.0, 1.6):
        g, cells = analysed(faded)
        assert g.fold == "left" and g.margin_u is not None
        found = g.margin_u - g.left
        assert abs(found - cells) < 0.15, f"squares faded {faded} cells before the fold: {found:.2f} cells from the fold to the margin line, drawn {cells:.2f}"
        assert abs(g.text_left - (g.left + 1.3)) < 1e-6  # (writing starts beside the fold)


def test_where_the_squares_fade_before_the_fold_the_cells_are_as_wide_as_the_others():
    """Where the squares of a page cannot be seen beside its fold, the grid rests on nothing: the
    fit made the cells there a fifth too wide on this drawn page, a third on the author's, and
    on one of his it slipped by a printed line.  Writing begins there - a bar of a formula came
    out as a wide S (the user: "the «/» looks a bit strange").  The grid is continued straight
    from where the squares end."""
    for faded in (1.6, 2.5):
        g, _ = analysed(faded)
        widest, narrowest = 0.0, 9.0
        for v in np.arange(g.top + 2.0, g.bottom - 2.0, 3.0):
            u = np.arange(g.left, g.left + 6.01, 0.5)
            x, _y = g.grid.to_px(u, np.full_like(u, v))
            wide = np.diff(x) / (0.5 * CELL)  # half cells, in drawn half cells
            widest, narrowest = max(widest, float(wide.max())), min(narrowest, float(wide.min()))
        assert 0.92 < narrowest and widest < 1.08, f"squares faded {faded} cells before the fold: cells beside it {narrowest:.2f} .. {widest:.2f} times as wide as drawn"
