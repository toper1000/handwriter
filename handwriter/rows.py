"""Rows of writing on a page and the seams between them.

On a page written on every second printed line, descenders of one row touch the letters of the
next one, and the ink of two rows becomes one blob.  Before blobs are numbered the page is
therefore divided into rows: the rows are found from the ink itself (the band of small letters is
by far the densest), and between two neighbouring rows a *seam* is drawn from the left edge of the
page to the right one that passes below the descenders of the upper row and above the tall
letters of the lower one, and crosses ink only where the two rows really touch — at the thinnest
place.  Cutting the ink along the seams separates the rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


@dataclass
class Row:
    """One row of writing: the centre line of its band of small letters, y = a + b * x (raster pixels)."""

    a: float
    b: float
    weight: float  # amount of ink in the band (short rows weigh little)

    def y(self, x):
        return self.a + self.b * np.asarray(x, float)


def find_rows(body: np.ndarray, ppc: int, min_pitch: float = 1.4) -> list[Row]:
    """Rows of writing, top to bottom.  ``body``: boolean ink mask of the page."""
    h, w = body.shape
    prof = body.sum(1).astype(np.float32)
    sm = cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 0.16 * ppc).ravel()
    if sm.max() <= 0:
        return []
    # a row of two or three symbols (a page code, the last word of a paragraph) is a row too
    pk, props = find_peaks(sm, distance=int(min_pitch * ppc), prominence=0.012 * float(sm.max()))
    rows: list[Row] = []
    strip = int(4 * ppc)
    step = strip // 2
    half = int(0.55 * ppc)
    for p in pk:
        y0, y1 = max(0, int(p) - half), min(h, int(p) + half + 1)
        pts = []
        for x0 in range(0, max(1, w - strip // 2), step):
            band = body[y0:y1, x0:x0 + strip]
            mass = band.sum(1).astype(np.float32)
            if mass.sum() < 0.25 * ppc * ppc * 0.1:
                continue
            g = cv2.GaussianBlur(mass.reshape(-1, 1), (0, 0), 0.12 * ppc).ravel()
            pts.append((x0 + strip / 2.0, y0 + float(np.argmax(g)), float(mass.sum())))
        a, b = float(p), 0.0
        if len(pts) >= 3:
            xs = np.array([q[0] for q in pts])
            ys = np.array([q[1] for q in pts])
            sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))
                  if xs[j] - xs[i] >= 2 * strip]
            if sl:
                b = float(np.clip(np.median(sl), -0.04, 0.04))
            a = float(np.median(ys - b * xs))
        rows.append(Row(a, b, float(sm[p])))
    above = _line_above(body, rows, ppc)
    return ([above] if above is not None else []) + rows


def _line_above(body: np.ndarray, rows: list[Row], ppc: int) -> Row | None:
    """A short line that stands directly on the first row and has no peak of its own in the ink
    profile: the page code over a first row of tall letters.

    The code is written two printed lines above the first row.  In a hand whose capitals are
    nearly two cells tall nothing is left between the two - a tenth of a cell of paper between
    the feet of «W2» and the heads of «А Б В» - and two symbols weigh nothing against a row:
    code and row were ONE row, every row of the page had the number of the row above it, and
    the last row of the template was looked for in vain.  The profile cannot see that band of
    paper; the pieces of ink can.

    Among the large pieces at the height of the first row, a few may END a cell and more above
    where all the others end: they stand on a line of their own, one printed line or two higher.
    They are a row if they are a short group (a code, not the upper limits of a row of sums),
    the rest is a row of writing (wide), and each of them ends above where the pieces under it
    begin.  (The pieces are compared with each other, not with the line of the first row: in a
    row of capitals that line lies on their top bars and leans with them.)"""
    if not rows:
        return None
    first = rows[0]
    h, w = body.shape
    y_end = int(min(h, max(first.y(0), first.y(w - 1)) + 2.0 * ppc))
    if y_end < int(0.6 * ppc):
        return None
    n, _, stats, _ = cv2.connectedComponentsWithStats(body[:y_end].astype(np.uint8), connectivity=8)
    pieces = []  # (x0, x1, head, foot) of the large pieces that begin in or above the first row
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bh < 0.6 * ppc or area < 0.03 * ppc * ppc:
            continue  # (dots, accents, commas, specks)
        if bw < 0.2 * ppc and (x <= 2 or x + bw >= w - 2):
            continue  # (what is left of the fold, the edge of the sheet)
        if y < float(first.y(x + bw / 2.0)) + 0.2 * ppc:  # (else it belongs to the row below)
            pieces.append((x, x + bw, y, y + bh))
    if len(pieces) < 4:
        return None
    pieces.sort(key=lambda p: p[3])
    gaps = [pieces[i + 1][3] - pieces[i][3] for i in range(len(pieces) - 1)]
    k = int(np.argmax(gaps))
    if gaps[k] < 1.0 * ppc:
        return None  # (all of them stand on one line)
    over, under = pieces[:k + 1], pieces[k + 1:]
    if len(over) > 6 or max(p[1] for p in over) - min(p[0] for p in over) > 6.0 * ppc:
        return None
    if max(p[1] for p in under) - min(p[0] for p in under) < 8.0 * ppc:
        return None  # (what is under them is no row of writing)
    reach = 0.3 * ppc
    for x0, x1, _, foot in over:
        if any(u0 < x1 + reach and u1 > x0 - reach and head <= foot for u0, u1, head, _ in under):
            return None  # (it reaches down between the letters of the row: it is part of the row)
    # how the page leans: from the feet of the row under them (the middle one of the slopes
    # between pieces well apart; tails and tall letters do not move it)
    xs = np.array([0.5 * (p[0] + p[1]) for p in under])
    fs = np.array([float(p[3]) for p in under])
    sl = [(fs[j] - fs[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(len(xs)) if xs[j] - xs[i] >= 4.0 * ppc]
    lean = float(np.clip(np.median(sl), -0.04, 0.04)) if sl else 0.0
    # the line of the new row: its feet are where the seam under it begins (``seam_between``:
    # 0.42 cell under the line of the upper row)
    low = max(over, key=lambda p: p[3] - lean * 0.5 * (p[0] + p[1]))
    return Row(low[3] - 0.42 * ppc - lean * 0.5 * (low[0] + low[1]), lean, float(sum(p[1] - p[0] for p in over)))


def seam_between(amount: np.ndarray, upper: Row, lower: Row, ppc: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The seam between two neighbouring rows: for every column the rows ``ya..yb`` (inclusive) it
    occupies, and the amount of ink it had to cross.

    The seam runs from left to right, may move up and down inside a column, and is kept inside
    the zone between the two rows' bands of small letters.  Where it is free it stays at the level
    that separates the commas of the upper row from the dots and accents of the lower one."""
    h, w = amount.shape
    xs = np.arange(w)
    top = upper.y(xs) + 0.42 * ppc  # just below the feet of the upper row
    bot = lower.y(xs) - 0.47 * ppc  # just above the heads of the small letters of the lower row
    bot = np.maximum(bot, top + 0.25 * ppc)
    # (commas of the upper row have their middle about 0.45 cells below its centre line, the dots
    # of a capital Ї of the lower row about 0.65)
    neutral = np.clip(upper.y(xs) + 0.58 * ppc, top + 2, bot - 2)
    y_lo = int(max(0, np.floor(top.min())))
    y_hi = int(min(h, np.ceil(bot.max()) + 1))
    n = y_hi - y_lo
    if n < 3:
        mid = np.clip(np.round(0.5 * (top + bot)).astype(int), 0, h - 1)
        return mid, mid, 0.0
    # the zone has soft edges: to get around an unusually tall letter or a long descender the seam
    # may enter the band of the neighbouring row a little (never as far as its middle)
    soft = 0.40 * ppc
    y_lo = int(max(0, y_lo - soft))
    y_hi = int(min(h, y_hi + soft))
    n = y_hi - y_lo
    ys = np.arange(y_lo, y_hi, dtype=np.float32)
    INK, VSTEP, PULL, WALL = 40.0, 0.03, 0.0015, 1e6
    sub = np.clip(amount[y_lo:y_hi], 0.0, 2.5).astype(np.float32)
    # Ink just under the upper row is that row's own - a descender on its way down, nothing of the
    # lower row reaches that high - and ink inside the band of the lower row is the lower row's.
    # Crossing ink there cuts a letter in two (the whole tail of a «р» once went to the word
    # below it, the loop of a «д» lost its lower half), so it costs up to four times the plain
    # price; around the tips of the descenders and the tops of the tall letters, where two rows
    # really meet, ink is crossed at the plain price.
    depth = (ys[:, None] - (upper.y(xs) + 0.31 * ppc)[None, :]) / ppc  # cells below the upper baseline
    height = ((lower.y(xs) + 0.31 * ppc)[None, :] - ys[:, None]) / ppc  # cells above the lower baseline
    sure = 1.0 + 3.0 * np.maximum(np.clip((1.0 - depth) / 0.85, 0.0, 1.0), np.clip((0.55 - height) / 0.25, 0.0, 1.0))
    ink = np.where(sub > 0.10, (INK * sub + 2.0) * sure, 0.0).astype(np.float32)  # (n, w)
    idx = np.arange(n)
    cost = np.zeros(n, np.float32)
    src = np.zeros((w, n), np.int16)
    # (A comma of the upper row that a tall letter of the lower row happens to touch cannot be told
    # from the tip of that letter here: the seam passes above both.  Such a place is separated by
    # hand, see ``harvest/cuts.txt``.)
    for x in range(w):
        col = ink[:, x] + PULL * np.abs(ys - neutral[x])
        out = np.maximum(top[x] - ys, ys - bot[x])  # how far outside the zone (pixels)
        col = np.where(out > 0, col + 0.05 + 1.0 * out / soft, col)
        col = np.where(out > soft, WALL, col)
        d = cost + col
        P = np.cumsum(col + VSTEP)
        q = d - P
        run = np.minimum.accumulate(q)
        s_down = np.maximum.accumulate(np.where(q <= run, idx, 0))
        down = run + P
        Pr = np.cumsum((col + VSTEP)[::-1])
        qr = d[::-1] - Pr
        runr = np.minimum.accumulate(qr)
        s_up = (n - 1) - np.maximum.accumulate(np.where(qr <= runr, idx, 0))[::-1]
        up = (runr + Pr)[::-1]
        take_up = up < down
        cost = np.where(take_up, up, down)
        src[x] = np.where(take_up, s_up, s_down)
    ya = np.zeros(w, np.int32)
    yb = np.zeros(w, np.int32)
    y = int(np.argmin(cost))
    crossed = 0.0
    for x in range(w - 1, -1, -1):
        s = int(src[x, y])
        a, b = (s, y) if s <= y else (y, s)
        ya[x], yb[x] = a + y_lo, b + y_lo
        crossed += float(sub[a:b + 1, x][sub[a:b + 1, x] > 0.10].sum())
        y = s
    return ya, yb, crossed


def apply_cuts(body: np.ndarray, cuts: list[tuple], u0: float, v0: float, ppc: int) -> np.ndarray:
    """Separate ink by hand: every cut is a straight line (u0, v0, u1, v1 in page cells; a fifth
    number, if there is one, is not used here) along which the ink mask is opened, three pixels wide."""
    if not cuts:
        return body
    m = body.astype(np.uint8)
    for (ua, va, ub, vb, *_) in cuts:
        pa = (int(round((ua - u0) * ppc)), int(round((va - v0) * ppc)))
        pb = (int(round((ub - u0) * ppc)), int(round((vb - v0) * ppc)))
        cv2.line(m, pa, pb, 0, 3)
    return m.astype(bool)


def clear_fold(body: np.ndarray, ppc: int) -> np.ndarray:
    """Remove the fold of the notebook (a dark line running down the whole page near one side)
    and everything beyond it: the facing page is not part of this one."""
    h, w = body.shape
    # in how many rows is there ink within a narrow window around each column: the fold wobbles a
    # little but runs down (nearly) the whole page, which no column of writing does
    k = max(3, int(0.15 * ppc)) | 1
    near = cv2.dilate(body.astype(np.uint8), np.ones((1, k), np.uint8))
    sm = near.mean(0).astype(np.float32)
    out = body
    side = int(0.22 * w)
    left = np.where(sm[:side] > 0.6)[0]
    right = np.where(sm[w - side:] > 0.6)[0]
    if len(left):
        out = out.copy()
        out[:, : min(w, int(left.max()) + int(0.3 * ppc))] = False
    if len(right):
        out = out.copy() if out is body else out
        out[:, max(0, w - side + int(right.min()) - int(0.3 * ppc)):] = False
    # a fold that leans or bends does not stay in one column, but it is still far taller than
    # anything written and narrow: such a blob near a side is removed with what lies beyond it
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bh < 2.5 * ppc or bw > max(1.0 * ppc, bh / 5.0):
            continue
        # ... and it is a fold only if it lies AT the edge of the raster, or is a straight upright
        # line.  Tall narrow things are also written: the brace of a system at the start of a
        # row is three cells tall (taken for the fold, it went - with everything left of it: the
        # first symbol of every row of page A8 was cut through).  Writing leans and bends.
        if x > 2 and x + bw < w - 2 and bh < min(7.0 * ppc, 0.6 * h):  # (nothing written is seven cells tall)
            ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
            lean, at = np.polyfit(ys, xs, 1)
            resid = float(np.sqrt(np.mean((xs - (lean * ys + at)) ** 2)))
            if abs(lean) > 0.05 or resid > 0.07 * ppc:
                continue
        if x + bw <= side:
            out = out.copy() if out is body else out
            out[lab == i] = False
            out[:, :x] = False
        elif x >= w - side:
            out = out.copy() if out is body else out
            out[lab == i] = False
            out[:, x + bw:] = False
    return out


def split_rows(body: np.ndarray, amount: np.ndarray, ppc: int):
    """Cut the ink mask along the seams between rows.

    Returns (cut mask, rows, seams, band, crossed): ``band[y, x]`` is the index of the row whose
    band the pixel lies in (0 above the first seam); ``crossed`` marks the ink the seams had to
    pass through - the places where two rows touch."""
    rows = find_rows(body, ppc)
    h, w = body.shape
    out = body.copy()
    seams = []
    band = np.zeros((h, w), np.int16)
    crossed = np.zeros((h, w), bool)
    yy = np.arange(h)[:, None]
    for i in range(len(rows) - 1):
        ya, yb, _ = seam_between(amount, rows[i], rows[i + 1], ppc)
        seams.append((ya, yb))
        for x in range(w):
            crossed[ya[x]:yb[x] + 1, x] = out[ya[x]:yb[x] + 1, x]
            out[ya[x]:yb[x] + 1, x] = False
        band += (yy > yb[None, :]).astype(np.int16)
    return out, rows, seams, band, crossed
