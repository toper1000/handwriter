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
    rows = [Row(*_line(body, int(p), ppc), float(sm[p])) for p in pk]
    above = _line_above(body, rows, ppc)
    return ([above] if above is not None else []) + rows


def _line(body: np.ndarray, p: int, ppc: int) -> tuple[float, float]:
    """The line (a, b: y = a + b * x) of the row whose ink is densest at raster row ``p``: where the
    ink is densest in every strip of four cells, and how that leans across the page."""
    h, w = body.shape
    strip = int(4 * ppc)
    step = strip // 2
    half = int(0.55 * ppc)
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
    return a, b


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


# ---- pages of symbols: the rows of a form ----------------------------------------------------------
#
# A row of words is one dense band of small letters, and ``find_rows`` finds it as a bump of the
# ink profile.  A row of symbols is no such thing.  A row of integrals is three bumps (upper
# limits, signs, lower limits), a row of roots two (the bars, what is under them), a system two
# lines; and rows that stand three lines apart leave room for a bump of nothing but tails (the
# «g» of «tg ctg lg log») or of the dashes that are left of the facing page beside the fold.
# Every such bump was a row: on one stranger's seven pages of symbols five were divided wrongly,
# and one row too many moves every row after it to the wrong row of the template.  (The author's
# own pages had the same cuts: they were mended by hand, by lines ``L8: +`` in harvest/hints.)
#
# But a page of symbols is a FORM: the template says how many rows it has and how many printed
# lines below the row before it every row begins (3, a tall one 4 to 6), and the raster is laid on
# the printed lines.  So: the page may be cut wherever a band of clear paper or a deep valley of
# the ink profile crosses it, and of all ways to choose among those cuts the one is taken whose
# rows stand as far apart as the template says - a row the template does not have (crossed out,
# written again), a row of the template that is not there, a cut through ink and clear paper
# inside a row all have their price.  What a row is called is not decided here (the rows are
# dealt out to the template afterwards, in order): only where the rows are.

FORM_SPECK = 40  # raster pixels: smaller pieces of ink are dust (``harvest.MIN_AREA``)
FORM_AIR = 0.03  # of the ink of a usual row: a band with less is no row (specks, a stray stroke)
FORM_TOL = 0.7  # cells: so far from where the template puts it a row may stand for nothing ...
FORM_OFF = 1.0  # ... and the price of standing further off: this, times the square of the cells beyond
# (not more: a writer who begins a row a line or two lower than the template says is no reason
# to take the last line of the system above it for a row of its own - that happened at 3.0)
FORM_NEAR = 6.0  # the price of two rows nearer than ``FORM_PITCH``, for every cell: no row begins less than three lines under another
FORM_PITCH = 2.4  # cells (the middle of the ink of one row to that of the next; the least on 31 pages of two hands: 2.7)
FORM_SKIP = 2.5  # the price of a row of the template that is not on the page ...
FORM_EDGE = 1.0  # ... if it is the first or the last (the top of the page not in the photo, the last rows not written yet) ...
FORM_EXTRA = 2.0  # ... of a row on the page that the template does not have ...
FORM_AGAIN = 0.5  # ... if it, or the row before it, is struck out with one long stroke (written again: what the instructions ask for) ...
FORM_CUT = 4.0  # ... of a cut through ink, for as much ink as a usual row has where it is densest ...
FORM_ROOM = 6.0  # ... of clear paper inside one row, for every cell of it beyond ``FORM_SLIT`` ...
FORM_SLIT = 0.4  # (cells of clear paper that a row may hold: between a sum and the limits under it)
FORM_HIGH = 4.0  # ... of a row taller than a row of its kind can be, for every cell (two rows taken for one) ...
FORM_LOW = 4.0  # ... and of a row not half as tall as a row of its kind, for every cell (a line of a system taken for a row)
FORM_TALL = 10.0  # cells: no row is taller
FORM_SEEN: list | None = None  # (to look into it: a list here is given what was found - the size of the hand, the cuts, the rows)


def find_form_rows(body: np.ndarray, ppc: int, form: list[tuple[int, float]]) -> tuple[list[Row], list[tuple[int, int, int]]]:
    """The rows of a page of symbols, top to bottom, and for every two neighbours the band of
    raster rows in which the seam between them is to run: (first, last, the row it keeps to
    where nothing is in its way).  ``form``: for every row of the template, the page code
    first, (how many printed lines below the row before it it begins, how tall it is in the
    template's own hand - cells).

    The line of a row is level (the raster lies on the printed lines) and runs through the
    middle of its ink - of all of it, limits and tails too: what stands above it is high in the
    row, what stands below it low (``tools.template_math`` tells exponents from indices by it)."""
    h, w = body.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    if n <= 1:
        return [], []
    x0, y0, bw, bh, area = (stats[:, i].astype(np.int64) for i in range(5))
    keep = area >= FORM_SPECK
    keep[0] = False
    # what touches the edge of the raster is no writing (the desk in a corner, the shadow of the fold)
    keep &= ~((x0 <= 1) | (y0 <= 1) | (x0 + bw >= w - 1) | (y0 + bh >= h - 1))
    found = _form_cuts(keep, lab, stats, ppc, form)
    if found is None:
        return [], []
    # What lies clearly left of where the rows begin is no writing either: beside the fold the
    # photo shows a strip of the facing page, and what is left of its printed lines are short
    # dashes all the way down - bands of ink between the rows, and rows of their own under the
    # last one.  (The same rule leaves them out when a row is dealt out: tools.template_math.)
    tall = keep & (bh >= 0.5 * ppc)
    cy = y0 + bh / 2.0
    starts = [int(x0[at].min()) for ya, yb in found[0][1:] if (at := tall & (cy >= ya) & (cy < yb)).any()]
    if len(starts) >= 3:
        gutter = keep & (x0 + bw < float(np.median(starts)) - 1.2 * ppc)
        if gutter.any():
            keep &= ~gutter
            found = _form_cuts(keep, lab, stats, ppc, form) or found
    bounds, zones = found
    m = keep[lab].sum(1).astype(np.float64)
    wide = cv2.GaussianBlur(m.astype(np.float32).reshape(-1, 1), (0, 0), 0.16 * ppc).ravel()
    ys = np.arange(h, dtype=np.float64)
    rows = []
    for ya, yb in bounds:
        total = float(m[ya:yb].sum())
        middle = float((m[ya:yb] * ys[ya:yb]).sum()) / total if total > 0 else 0.5 * (ya + yb)
        rows.append(Row(middle, 0.0, float(wide[ya:yb].max()) if yb > ya else 0.0))
    return rows, zones


def _form_cuts(keep: np.ndarray, lab: np.ndarray, stats: np.ndarray, ppc: int, form: list[tuple[int, float]]):
    """(the raster rows [ya, yb) of every row, the bands for the seams between them) - or None
    where there is no ink.  ``keep``: which pieces of ``lab`` are writing.  See the head of this part."""
    blur = lambda v, s: cv2.GaussianBlur(v.reshape(-1, 1), (0, 0), s * ppc).ravel()
    steps = [float(step) for step, _ in form[1:]]  # (steps[k - 1]: from row k - 1 of the template to row k)
    m = keep[lab].sum(1).astype(np.float32)
    if float(m.sum()) <= 0:
        return None
    wide = blur(m, 0.16)
    pk, _ = find_peaks(wide, distance=int(1.4 * ppc))
    tops = sorted((float(wide[p]) for p in pk), reverse=True) or [float(wide.max())]
    usual = float(np.median(tops[:(len(tops) + 1) // 2]))  # the ink of a usual row where it is densest

    def runs(mask: np.ndarray, a: int, b: int) -> list[tuple[int, int]]:
        """The stretches [y, y1) of ``mask`` between the raster rows a and b (inclusive)."""
        out, y = [], a
        while y <= b:
            if mask[y]:
                y1 = y
                while y1 <= b and mask[y1]:
                    y1 += 1
                out.append((y, y1))
                y = y1
            else:
                y += 1
        return out

    # A band with next to no ink and clear paper on both sides is nothing at all - a stain at the
    # foot of the page, a stray stroke: it is no row and no part of one (as a part of the row
    # beside it it made that row cells taller than it is).
    while True:
        inked = runs(blur(m, 0.05) > 0.01 * usual, 0, len(m) - 1)
        gone = False
        for k, (ya, yb) in enumerate(inked):
            apart = min(ya - inked[k - 1][1] if k else len(m), inked[k + 1][0] - yb if k + 1 < len(inked) else len(m))
            if float(m[ya:yb].sum()) < FORM_AIR * usual * ppc and apart >= 0.5 * ppc and len(inked) > 1:
                m[max(0, ya - 3):yb + 3] = 0.0
                gone = True
        if not gone:
            break
    filled = np.flatnonzero(m > 0)
    if not len(filled):
        return None
    first, last = int(filled[0]), int(filled[-1])
    fine, valley = blur(m, 0.05), blur(m, 0.10)
    # where the page may be cut: (raster row, price, the band of clear paper it lies in - or itself)
    clear = fine <= 0.01 * usual
    cands: list[tuple[int, float, int, int]] = [((y + y1) // 2, 0.0, y, y1) for y, y1 in runs(clear, first, last)]
    low, _ = find_peaks(-valley, prominence=0.10 * usual)
    for y in low:
        if first < y < last and not clear[y] and valley[y] <= 0.45 * usual:
            cands.append((int(y), float(valley[y]) / usual, int(y), int(y)))
    cands.sort()
    i = 1
    while i < len(cands):  # two cuts a quarter of a cell apart are one: the cheaper
        if cands[i][0] - cands[i - 1][0] < int(0.25 * ppc):
            del cands[i if cands[i][1] >= cands[i - 1][1] else i - 1]
        else:
            i += 1

    def pieces():
        edges = [first] + [c[0] for c in cands] + [last + 1]
        ys = np.arange(len(m), dtype=np.float64)
        spans = list(zip(edges, edges[1:]))
        s0 = np.array([float(m[a:b].sum()) for a, b in spans])
        s1 = np.array([float((m[a:b] * ys[a:b]).sum()) for a, b in spans])
        top = np.array([a + int(np.argmax(m[a:b] > 0)) if s0[k] > 0 else a for k, (a, b) in enumerate(spans)])
        bot = np.array([b - 1 - int(np.argmax(m[a:b][::-1] > 0)) if s0[k] > 0 else b - 1 for k, (a, b) in enumerate(spans)])
        return edges, s0, s1, top, bot

    # a band with next to no ink beside another is a part of it (the dots over a row of letters)
    while cands:
        edges, s0, s1, top, bot = pieces()
        air = [k for k in range(len(s0)) if s0[k] < FORM_AIR * usual * ppc]
        if not air:
            break
        k = min(air, key=lambda k: s0[k])
        up = top[k] - bot[k - 1] if k > 0 else None
        down = top[k + 1] - bot[k] if k + 1 < len(s0) else None
        del cands[k - 1 if down is None or (up is not None and up <= down) else k]
    edges, s0, s1, top, bot = pieces()
    ns, nt = len(s0), len(form)
    c0 = np.concatenate([[0.0], np.cumsum(s0)])
    c1 = np.concatenate([[0.0], np.cumsum(s1)])
    centre = lambda i, j: (c1[j + 1] - c1[i]) / max(c0[j + 1] - c0[i], 1e-9) / ppc  # cells
    off = lambda d, want: FORM_OFF * max(0.0, abs(d - want) - FORM_TOL) ** 2
    px0, pw = stats[keep, 0].astype(np.float64), stats[keep, 2].astype(np.float64)
    pcy = stats[keep, 1] + stats[keep, 3] / 2.0
    struck: dict[tuple[int, int], bool] = {}

    def struck_out(i: int, j: int) -> bool:
        """Do the bands i..j look like a row struck out with one long stroke?  The stroke joins
        its items: one piece of ink spans most of the row, which no item of a row of items does
        (``tools.template_math.crossed_out``)."""
        if (i, j) not in struck:
            at = (pcy >= edges[i]) & (pcy < edges[j + 1])
            wide_ = float((px0[at] + pw[at]).max() - px0[at].min()) if at.any() else 0.0
            struck[i, j] = wide_ > 6.0 * ppc and float(pw[at].max()) > 0.6 * wide_
        return struck[i, j]

    def search(most: list[float], least: list[float]):
        """The cheapest way to make rows of the bands: [(first band, last band, row of the
        template)].  ``most``, ``least``: how tall and how low row k of the template may be
        (cells) for nothing."""
        # best[i, j, k]: the bands 0..j made into rows, the last of them the bands i..j and row k of the template
        best = np.full((ns, ns, nt), np.inf)
        back = np.zeros((ns, ns, nt, 2), np.int32)
        for j in range(ns):
            room = 0.0
            for i in range(j, -1, -1):
                if (bot[j] - top[i]) > FORM_TALL * ppc:
                    break
                if i < j:  # (clear paper between the bands i and i + 1, now inside the row)
                    room += FORM_ROOM * max(0.0, (cands[i][3] - cands[i][2]) / ppc - FORM_SLIT)
                p = centre(i, j)
                high = (bot[j] - top[i]) / ppc
                own = [room + FORM_HIGH * max(0.0, high - most[k]) + FORM_LOW * max(0.0, least[k] - high)
                       for k in range(nt)]  # what the row costs by itself, as row k
                if i == 0:
                    for k in range(nt):
                        best[i, j, k] = FORM_EDGE * k + own[k]
                    continue
                cut = FORM_CUT * cands[i - 1][1]
                for g in range(i - 1, -1, -1):
                    if (bot[i - 1] - top[g]) > FORM_TALL * ppc:
                        break
                    before = best[g, i - 1]
                    if not np.isfinite(before).any():
                        continue
                    d = p - centre(g, i - 1)
                    apart = cut + FORM_NEAR * max(0.0, FORM_PITCH - d)
                    for k in range(nt):
                        for kk in range(max(0, k - 3), k + 1):
                            if not np.isfinite(before[kk]):
                                continue
                            if kk == k:  # a row the template does not have: the row before it, written again
                                again = FORM_AGAIN if struck_out(g, i - 1) or struck_out(i, j) else FORM_EXTRA
                                add = again + min(off(d, 3.0), off(d, steps[k - 1]) if k else off(d, 3.0))
                            elif kk == k - 1:
                                add = off(d, steps[k - 1])
                            else:  # rows of the template that are not there: their room left free, or not
                                add = FORM_SKIP * (k - 1 - kk) + min(off(d, steps[k - 1]), off(d, sum(steps[kk:k])))
                            total = before[kk] + add + apart + own[k]
                            if total < best[i, j, k]:
                                best[i, j, k] = total
                                back[i, j, k] = (g, kk)
        ends = [(best[i, ns - 1, k] + FORM_EDGE * (nt - 1 - k), i, k) for i in range(ns) for k in range(nt)]
        total, i, k = min(ends)
        if not np.isfinite(total):
            return None
        out, j = [], ns - 1
        while True:
            out.append((i, j, k))
            if i == 0:
                break
            g, kk = (int(v) for v in back[i, j, k])
            i, j, k = g, i - 1, kk
        return out[::-1]

    # How tall may a row be?  Two rows taken for one are a row far too tall for its kind, a line
    # of a system taken for a row is one far too low - and what is too tall depends on the hand:
    # one writes capitals of a cell, another of two.  So the search runs twice: first with room
    # for any hand (twice the template's height and a cell; nothing too low), which shows how
    # large THIS hand writes (its rows against the template's: the one two fifths up the list -
    # a row with tails, and two rows still taken for one, measure too much); then with what a
    # row of its kind may measure in that hand (a third more and 0.8 cell for a tail; half).
    # (Without it the number of rows was put right at any price: a row that was crossed out and
    # written again was paid for by taking two other rows for one, a row that is not on the
    # page by cutting a system in two.)
    found = search([2.0 * high + 1.0 for _, high in form], [0.0] * nt)
    if found is None:
        return None
    size = float(np.clip(np.quantile([(bot[j] - top[i]) / ppc / max(form[k][1], 0.5) for i, j, k in found], 0.4), 0.6, 2.5))
    found = search([1.3 * size * high + 0.8 for _, high in form], [0.5 * size * high for _, high in form]) or found
    if FORM_SEEN is not None:
        FORM_SEEN.append({"size": size, "usual": usual, "cuts": [(c[0], c[1], (c[3] - c[2]) / ppc) for c in cands],
                          "rows": [(k, top[i] / ppc, bot[j] / ppc, centre(i, j), j - i + 1, struck_out(i, j)) for i, j, k in found]})
    spans = [(i, j) for i, j, _ in found]
    bounds = [(edges[i], edges[j + 1]) for i, j in spans]
    zones = []
    reach = int(0.9 * ppc)
    for (i, j), (i2, j2) in zip(spans, spans[1:]):
        pos, price, lo, hi = cands[j]  # the cut between the bands j and j + 1
        if price == 0.0:
            zones.append((lo, max(lo + 1, hi - 1), pos))  # a band of clear paper: the seam stays in it
        else:
            # A valley - the tails of the one row and the tall letters of the other stand in
            # it: the seam looks for its way around them (they end beside each other, not at
            # one height), up to a cell up and down.  But never into the middle of a row, and
            # not past the next place where one of the two rows could have been cut: clear
            # paper between a sum and its limits is no way between rows.
            up = cands[j - 1][0] + 1 if j > i else int(centre(i, j) * ppc + 0.3 * ppc)
            down = cands[j + 1][0] - 1 if j2 > i2 else int(centre(i2, j2) * ppc - 0.3 * ppc)
            za, zb = min(max(pos - reach, up), pos - 2), max(min(pos + reach, down), pos + 2)
            zones.append((za, zb, pos))
    return bounds, zones


def seam_between(amount: np.ndarray, upper: Row, lower: Row, ppc: int,
                 zone: tuple[int, int, int] | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """The seam between two neighbouring rows: for every column the rows ``ya..yb`` (inclusive) it
    occupies, and the amount of ink it had to cross.

    The seam runs from left to right, may move up and down inside a column, and is kept inside
    the zone between the two rows' bands of small letters.  Where it is free it stays at the level
    that separates the commas of the upper row from the dots and accents of the lower one.

    ``zone`` (rows of a form, ``find_form_rows``): the band of raster rows the seam is kept in
    and the level it keeps to where it is free, instead of the zone between the two bands of
    small letters; ink costs the same all over it."""
    h, w = amount.shape
    xs = np.arange(w)
    if zone is None:
        top = upper.y(xs) + 0.42 * ppc  # just below the feet of the upper row
        bot = lower.y(xs) - 0.47 * ppc  # just above the heads of the small letters of the lower row
        bot = np.maximum(bot, top + 0.25 * ppc)
        # (commas of the upper row have their middle about 0.45 cells below its centre line, the dots
        # of a capital Ї of the lower row about 0.65)
        neutral = np.clip(upper.y(xs) + 0.58 * ppc, top + 2, bot - 2)
    else:
        top = np.full(w, float(zone[0]))
        bot = np.full(w, float(zone[1]))
        neutral = np.clip(np.full(w, float(zone[2])), top, bot)
    y_lo = int(max(0, np.floor(top.min())))
    y_hi = int(min(h, np.ceil(bot.max()) + 1))
    n = y_hi - y_lo
    if n < 3:
        mid = np.clip(np.round(0.5 * (top + bot)).astype(int), 0, h - 1)
        return mid, mid, 0.0
    # the zone has soft edges: to get around an unusually tall letter or a long descender the seam
    # may enter the band of the neighbouring row a little (never as far as its middle)
    soft = 0.40 * ppc if zone is None else 0.06 * ppc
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
    if zone is not None:
        sure = 1.0  # (the band was chosen where the two rows meet: nothing in it is surely the one's or the other's)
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


def split_rows(body: np.ndarray, amount: np.ndarray, ppc: int, form: list[tuple[int, float]] | None = None):
    """Cut the ink mask along the seams between rows.

    Returns (cut mask, rows, seams, band, crossed): ``band[y, x]`` is the index of the row whose
    band the pixel lies in (0 above the first seam); ``crossed`` marks the ink the seams had to
    pass through - the places where two rows touch.

    ``form``: the page is a page of symbols, and this is what the template says about its rows
    (``find_form_rows``); None: its rows are rows of words (``find_rows``)."""
    if form is None:
        rows = find_rows(body, ppc)
        zones: list = [None] * max(0, len(rows) - 1)
    else:
        rows, zones = find_form_rows(body, ppc, form)
    h, w = body.shape
    out = body.copy()
    seams = []
    band = np.zeros((h, w), np.int16)
    crossed = np.zeros((h, w), bool)
    yy = np.arange(h)[:, None]
    for i in range(len(rows) - 1):
        ya, yb, _ = seam_between(amount, rows[i], rows[i + 1], ppc, zones[i])
        seams.append((ya, yb))
        for x in range(w):
            crossed[ya[x]:yb[x] + 1, x] = out[ya[x]:yb[x] + 1, x]
            out[ya[x]:yb[x] + 1, x] = False
        band += (yy > yb[None, :]).astype(np.int16)
    return out, rows, seams, band, crossed
