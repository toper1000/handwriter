"""Rows of writing and the seams between them, on an artificial page."""
import numpy as np

from handwriter.rows import clear_fold, find_rows, seam_between, split_rows

PPC = 128


def page(touch: bool):
    """Two rows of 'letters' two cells apart; in the upper row one letter has a descender that
    (optionally) reaches a tall letter of the lower row."""
    h, w = 6 * PPC, 12 * PPC
    body = np.zeros((h, w), bool)
    base1, base2 = 2 * PPC, 4 * PPC
    xh = int(0.6 * PPC)
    for k in range(10):
        x = PPC + k * PPC
        body[base1 - xh:base1, x:x + 60] = True
        body[base2 - xh:base2, x:x + 60] = True
    x = PPC + 3 * PPC
    body[base1:base1 + int(0.8 * PPC), x + 20:x + 30] = True  # descender of the upper row
    if touch:
        body[base1 + int(0.8 * PPC) - 2:base2 - xh, x + 23:x + 26] = True  # ... its tip touches the letter below
    # a comma under the upper row and a dot over the lower one
    body[base1 + 5:base1 + 35, 9 * PPC:9 * PPC + 12] = True
    body[base2 - int(1.1 * PPC):base2 - int(1.1 * PPC) + 14, 7 * PPC:7 * PPC + 14] = True
    return body, base1, base2


def test_rows_are_found_and_separated():
    body, base1, base2 = page(touch=True)
    amount = body.astype(np.float32) * 1.5
    rows = find_rows(body, PPC)
    assert len(rows) == 2
    assert abs(rows[0].y(0) - (base1 - 0.3 * PPC)) < 0.15 * PPC
    cut, rows, seams, band, crossed = split_rows(body, amount, PPC)
    # the descender stays with the upper row, the comma too; the dot belongs to the lower row
    x = PPC + 3 * PPC + 25
    assert band[base1 + int(0.5 * PPC), x] == 0
    assert band[base1 + 20, 9 * PPC + 5] == 0
    assert band[base2 - int(1.1 * PPC) + 5, 7 * PPC + 5] == 1
    # the two rows are no longer connected
    import cv2
    n, lab = cv2.connectedComponents(cut.astype(np.uint8), connectivity=8)
    upper = set(np.unique(lab[base1 - 10, :])) - {0}
    lower = set(np.unique(lab[base2 - 10, :])) - {0}
    assert upper and lower and not (upper & lower)


def test_tall_letter_keeps_its_tip():
    """A letter of the lower row that reaches up to the feet of the upper row is not cut."""
    body, base1, base2 = page(touch=False)
    x = 5 * PPC + 80  # between two letters of the upper row
    body[base1 + 6:base2 - int(0.6 * PPC), x + 4:x + 12] = True
    _, _, _, band, _ = split_rows(body, body.astype(np.float32) * 1.5, PPC)
    assert band[base1 + 12, x + 6] == 1
    assert band[base2 - int(0.9 * PPC), x + 6] == 1


def test_hand_cut():
    from handwriter.rows import apply_cuts
    body = np.ones((100, 100), bool)
    out = apply_cuts(body, [(1.0, 1.0, 1.5, 1.0)], u0=0.5, v0=0.5, ppc=100)
    assert not out[50, 50:100].any() and out[20].all() and out[80].all()


def test_seam_crosses_no_ink_when_rows_do_not_touch():
    body, _, _ = page(touch=False)
    amount = body.astype(np.float32) * 1.5
    rows = find_rows(body, PPC)
    _, _, crossed = seam_between(amount, rows[0], rows[1], PPC)
    assert crossed == 0.0


def test_fold_is_cleared():
    body, _, _ = page(touch=False)
    body[:, 40:44] = True  # the fold: a line down the whole page
    body[100:160, 10:30] = True  # something on the facing page
    out = clear_fold(body, PPC)
    assert not out[:, :44].any()
    assert out[:, PPC:].sum() == body[:, PPC:].sum()
    # a fold that leans: no single column holds much of it
    body, _, _ = page(touch=False)
    for y in range(body.shape[0]):
        x = 20 + int(0.07 * y)
        body[y, x:x + 4] = True
    out = clear_fold(body, PPC)
    assert not out[:, :PPC - 10].any()
    assert out[:, PPC:].sum() == body[:, PPC:].sum()


def test_ink_where_two_blobs_were_separated_belongs_to_both():
    """A tail of the upper row ends on a stroke of the lower one: the ink of the meeting place is in
    both blobs (given to one only, the other has a gap or lacks its tip)."""
    from handwriter.harvest import _share
    labels = np.zeros((60, 60), np.int32)
    labels[5:30, 28:32] = 1       # the tail, coming down
    labels[31:36, 10:50] = 2      # the stroke it ends on
    body = labels.copy()
    support = labels > 0
    support[30, 28:32] = True     # the row the seam took out
    reach = np.zeros(labels.shape, np.float32)
    reach[30, 28:32] = 5.0
    out, also, _ = _share(labels, body, support, reach)
    assert also is not None
    assert (out[30, 28:32] > 0).all()                      # the cut itself is nobody's loss
    assert (also[26:30, 28:32] == 2).all()                 # the tip of the tail is also the lower blob's
    assert (also[31:35, 28:32] == 1).all()                 # ... and the ink under it also the tail's
    assert also[10, 30] == 0 and also[33, 12] == 0         # away from the place nothing is shared


def test_a_seam_does_not_cut_a_descender_under_its_letter():
    """Where a descender touches the row below, the seam passes at the point of contact, not through
    the descender where it happens to be thin (the whole tail of a letter went to the word below)."""
    body, base1, base2 = page(touch=True)
    x = PPC + 3 * PPC
    # make the descender thin right under its letter and thick lower down
    body[base1:base1 + int(0.8 * PPC), x + 16:x + 34] = True
    body[base1 + 6:base1 + 16, x + 16:x + 23] = False
    body[base1 + 6:base1 + 16, x + 26:x + 34] = False
    amount = body.astype(np.float32) * 1.5
    _, _, _, band, crossed = split_rows(body, amount, PPC)
    ys = np.nonzero(crossed)[0]
    assert len(ys) and ys.min() > base1 + int(0.5 * PPC)
    assert band[base1 + 11, x + 24] == 0



def _loop_on_a_stroke():
    """The loop of a descender that closes ON a stroke of the row below: (ink, loop, stroke, centre
    lines).  The loop comes down from the upper row, its bottom lies on the rising stroke for a
    stretch, and the stroke runs on beyond it on both sides."""
    import cv2
    h, w = 260, 320
    loop_c = np.array([(110, 20), (100, 120), (120, 160), (180, 130), (205, 100), (230, 20)], np.float64)
    stroke_c = np.array([(30, 215), (120, 162), (180, 130), (290, 70)], np.float64)
    loop, stroke = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.polylines(loop, [loop_c.astype(np.int32).reshape(-1, 1, 2)], False, 1, 9, cv2.LINE_8)
    cv2.polylines(stroke, [stroke_c.astype(np.int32).reshape(-1, 1, 2)], False, 1, 9, cv2.LINE_8)
    return (loop | stroke) > 0, loop > 0, stroke > 0, loop_c, stroke_c


def test_a_stroke_drawn_by_hand_is_moved_onto_the_ink():
    """Nobody reads a centre line off a picture to the pixel: where the stroke runs alone the
    line is moved onto its middle and its width is measured."""
    from handwriter.harvest import _trace
    ink, loop, stroke, loop_c, stroke_c = _loop_on_a_stroke()
    rough = stroke_c + (3.0, 3.0)  # read off four pixels beside the stroke's middle
    x, y, half = _trace(rough, ink, None, PPC)
    alone = (x < 100) | (x > 215)  # away from the loop
    import cv2
    centre = np.ones(ink.shape, np.uint8)
    cv2.polylines(centre, [stroke_c.astype(np.int32).reshape(-1, 1, 2)], False, 0, 1)
    dist = cv2.distanceTransform(centre, cv2.DIST_L2, 5)
    off = dist[np.clip(np.round(y).astype(int), 0, ink.shape[0] - 1), np.clip(np.round(x).astype(int), 0, ink.shape[1] - 1)]
    assert float(np.median(off[alone])) <= 1.5 and float(off[alone].max()) <= 3.0, off[alone].max()
    assert 4.0 <= float(np.median(half[alone])) <= 7.5  # half of nine pixels, and one for the rim


def test_strokes_that_lie_on_each_other_are_followed_not_cut():
    """A seam is one line across the page: it cannot divide a loop from the stroke it closes on.
    With a line drawn along each of the two strokes every blob gets its own stroke whole - and
    nothing of the other one beyond the stretch they share (a stub: the arrowhead under a «д»,
    the knob on a «в»)."""
    import cv2

    from handwriter.harvest import _own_strokes, _trace
    ink, loop, stroke, loop_c, stroke_c = _loop_on_a_stroke()
    # the seam passed across the two sides of the loop: everything under it went to the lower blob
    labels = np.where(ink, np.where(np.arange(ink.shape[0])[:, None] < 90, 1, 2), 0).astype(np.int32)
    labels[stroke & ~loop] = 2
    traced = [(*_trace(loop_c + (2.0, -1.0), ink, None, PPC), 1), (*_trace(stroke_c + (-2.0, 2.0), ink, None, PPC), 2)]
    new, also, strokes = _own_strokes(labels, None, labels, cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0,
                                      traced, PPC)
    upper = (new == 1) | (also == 1)
    lower = (new == 2) | (also == 2)
    assert (upper & loop).sum() >= 0.97 * loop.sum()  # the loop is whole (it was open at the bottom)
    assert (lower & stroke).sum() >= 0.97 * stroke.sum()  # ... and so is the stroke under it
    # no stubs: ink of the one, more than a stroke's width away from the other, is not the other's
    far_from_loop = cv2.distanceTransform((~loop).astype(np.uint8), cv2.DIST_L2, 5) > 4
    far_from_stroke = cv2.distanceTransform((~stroke).astype(np.uint8), cv2.DIST_L2, 5) > 4
    assert int((upper & stroke & far_from_loop).sum()) == 0
    assert int((lower & loop & far_from_stroke).sum()) == 0
    assert int((upper & lower & ink).sum()) > 50  # the stretch they share belongs to both


def test_a_stroke_line_says_whose_it_is_by_its_first_point():
    import pytest

    from handwriter.harvest import _own_strokes, _trace
    ink, loop, stroke, loop_c, stroke_c = _loop_on_a_stroke()
    labels = np.where(ink, 1, 0).astype(np.int32)
    off_the_ink = np.array([(5.0, 5.0), (40.0, 40.0)])
    with pytest.raises(ValueError, match="line 7"):
        _own_strokes(labels, None, labels, ink, [(*_trace(off_the_ink, ink, None, PPC), 7)], PPC)


def test_a_tall_brace_at_the_start_of_a_row_is_not_the_fold():
    """The fold is a straight upright line (or lies at the edge of the raster); the brace of a system,
    three cells tall at the left of the page, is writing - and so is what stands left of it."""
    import cv2
    body, base1, base2 = page(False)
    h, w = body.shape
    brace = np.zeros((h, w), np.uint8)
    pts = np.array([(150, 200), (128, 250), (150, 330), (110, 392), (150, 450), (128, 540), (150, 590)], np.int32)
    cv2.polylines(brace, [pts.reshape(-1, 1, 2)], False, 1, 9, cv2.LINE_AA)
    with_brace = body | (brace > 0)
    with_brace[300:340, 60:100] = True  # a letter left of the brace
    out = clear_fold(with_brace, PPC)
    assert out[brace > 0].mean() > 0.99 and out[300:340, 60:100].all()
    fold = body.copy()
    fold[40:h - 40, 180:186] = True  # a straight upright line, away from the edge
    fold[300:340, 60:100] = True
    out = clear_fold(fold, PPC)
    assert not out[40:h - 40, 180:186].any() and not out[300:340, 60:100].any()
