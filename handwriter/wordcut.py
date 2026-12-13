"""Where one letter ends and the next begins inside a joined handwritten word.

The text of every harvested word is known, so this is forced alignment, not recognition.  The
word is looked at in an upright frame (its slant removed, dots and accents set aside).  Every
letter of the alphabet has a *template*: what its ink looks like on average, learned from the
words themselves.  The cuts of a word are the ones for which every piece looks most like its
letter, has a plausible width, and whose boundaries pass through as little ink as possible (a
gap, or the single thin stroke that joins two letters).  Templates and cuts are refined in turns
(the first cuts come from letter widths alone); a word is always measured against templates
built without it.

Cuts can be corrected by hand in ``harvest/wordcuts.txt``; corrected words anchor the templates.
The cuts are found when the library is built and stored with the words.

``harvest/wordcuts.txt``, one word a line:
    <word name>: c1 c2 ...          cuts in pixels from the left end of the ink of the upright word;
                                    each is moved to the cheapest column within a few pixels (``snap``)
    <word name>: -1                 the word is not taken apart
    <word name>: exact c1 c2 ...    set in the window: the cuts stand exactly there (a line the user
    <word name>: exact -1           dragged stays where he put it), and they count for this word
                                    ALONE - the templates are learned as if the line were not there,
                                    so no other word is cut differently because of it
    #was# <the line it replaced>    kept above such a line (``fixing.set_cuts``): how the word is cut
                                    while the templates are learned, and what comes back when the
                                    user takes his cuts back
    #seen# <word name>: c1 c2 ...   kept above such a line too: the cuts the word had in the built
    #seen# <word name>: exact ...   library when the window first moved one (``exact``: those had
                                    been set in the window themselves).  By THESE the word goes on
                                    being chosen for other words - a cut moved in the window changes
                                    the ink that is taken, never the choice (``wordsynth.as_seen``)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .glyphops import X_HEIGHT
from .ink import PPC
from . import places
from .library import Glyph, Library

ROOT = Path(__file__).resolve().parents[1]

# typical width of a letter in this hand, in units of the letter "и" (used before anything is learned)
WIDTH = {
    "а": 1.0, "б": 0.95, "в": 0.9, "г": 0.7, "ґ": 0.7, "д": 1.0, "е": 0.75, "є": 0.8, "ж": 1.55, "з": 0.8,
    "и": 1.0, "і": 0.55, "ї": 0.6, "й": 1.0, "к": 0.95, "л": 0.95, "м": 1.3, "н": 1.0, "о": 0.85, "п": 1.0,
    "р": 0.9, "с": 0.7, "т": 1.35, "у": 0.95, "ф": 1.3, "х": 0.95, "ц": 1.1, "ч": 0.9, "ш": 1.45, "щ": 1.55,
    "ь": 0.75, "ю": 1.35, "я": 0.95, "-": 0.6,
}
APOSTROPHES = "'ʼ’"

SLANT = 0.50  # tan of the lean of this hand's cursive: words are cut in an upright (de-slanted) frame
XH = X_HEIGHT * PPC  # height of a small letter
LEARNED: dict[str, float] = {}  # letter -> width in raster pixels, learned from the cuts themselves

STEP = 4  # raster pixels per column of the description of a word
BAND = 16  # ... and per row
UP, DOWN = 14 * BAND, 10 * BAND  # how far above / below the baseline the description reaches
NB = (UP + DOWN) // BAND
LB = 10  # a letter is described by this many columns, whatever its width
VAR = 0.035  # squared difference of ink cover (0..1) that counts as "one unit" of mismatch
W_SHAPE, W_WIDTH, W_CUT = 7.0, 1.0, 1.0
FIT_FLAG = 1.2  # a letter that matches its template worse than this is worth looking at (about 1 in 40)


def footprint(text: str) -> list[int]:
    """Indices of the characters of a word that take room on the line (everything but apostrophes)."""
    return [i for i, ch in enumerate(text) if ch not in APOSTROPHES]


def prior_width(ch: str) -> float:
    return WIDTH.get(ch.lower(), 1.0) * (1.3 if ch.isupper() else 1.0)


def letter_width(ch: str) -> float:
    if ch in LEARNED:
        return LEARNED[ch]
    if ch.lower() in LEARNED and ch.isupper():
        return LEARNED[ch.lower()] * 1.3
    return prior_width(ch) * LEARNED.get("", 0.85 * PPC)


def upright(g: Glyph, slant: float = SLANT) -> tuple[np.ndarray, float]:
    """The word raster sheared so that its strokes stand upright. Returns (raster, x shift):
    a point (x, y) of the glyph raster lies at (x - slant * (g.oy - y) + shift, y) in the result."""
    a = g.a
    h, w = a.shape
    up, down = g.oy, h - g.oy
    shift = slant * up  # ink above the baseline moves left
    M = np.float32([[1, slant, -slant * g.oy + shift], [0, 1, 0]])
    out = cv2.warpAffine(a, M, (int(np.ceil(w + slant * (up + down))) + 2, h), flags=cv2.INTER_CUBIC, borderValue=0)
    return out, float(shift)


def ink_span(a: np.ndarray) -> tuple[int, int]:
    cols = np.where((a > 0.3).any(0))[0]
    return (int(cols.min()), int(cols.max()) + 1) if len(cols) else (0, a.shape[1])


def cuts_from(g: Glyph, up: np.ndarray) -> int:
    """The column of the upright raster ``up`` of the written word ``g`` from which its cuts are
    counted: the left end of its ink - of its ink AS IT WAS WRITTEN.  Ink that the user erased
    or drew at the left end of a word in the window moves that end (and a picture that grew
    moves everything in it): ``meta["cut_from"]`` says by how much (``fixing.put_ink``), so that
    every cut stays at the place of the word it was put at."""
    return ink_span(up)[0] + int((g.meta or {}).get("cut_from", 0))


def solid(img: np.ndarray) -> np.ndarray:
    """Ink mask on which pale stretches of a stroke and its ragged ends hold together: faint ink is ink."""
    m = (img > 0.15).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


def find_marks(up: np.ndarray, base: int, ticks: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Dots, accents and apostrophes: blobs that hang above the small letters without touching them.

    "Without touching" means: not joined to other ink even by a pale stretch (``solid``).  A part
    of a letter that only looks detached where the ink is at full strength - the bar of an «н»
    written as a stroke of its own, the head of a loop that pales, the curl inside an «о» - is no
    mark.  (Taken for one, it was given to the nearest dotted letter as its "dot", or to no
    letter at all, and the letter was written without it: an «н» without its bar, a «в» with a
    hole in its head.)

    ``ticks``: also accept apostrophes - short narrow ticks that hang lower, down into the band of
    the small letters.  Only a word that has an apostrophe can have one.

    Returns a label image (0 = none; every mark with a rim so that the soft edge of its ink goes
    with it) and the list of marks: ``{"id", "cx", "x0", "x1", "y0", "y1", "area", "high"}``
    (``area``: pixels of full ink; ``high``: wholly above the small letters)."""
    firm = solid(up).astype(np.uint8)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(firm, connectivity=8)
    out = np.zeros(lab.shape, np.int32)
    marks: list[dict] = []
    if n <= 2:
        return out, marks
    main = float(stats[1:, cv2.CC_STAT_AREA].max())
    inked = np.bincount(lab.ravel(), weights=(up > 0.3).ravel().astype(np.float64), minlength=n)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        high = y + h <= base - 0.72 * XH  # a dot, an accent: wholly above the small letters
        # an apostrophe hangs lower in this hand: a short narrow tick that ends well above the line
        tick = ticks and y + h <= base - 0.30 * XH and h <= 1.1 * XH and w <= 0.5 * XH and area < 0.12 * main
        if (high or tick) and inked[i] >= 20 and area < 0.3 * main and h < 0.95 * PPC:  # (smaller specks are not marks)
            out[lab == i] = len(marks) + 1
            marks.append(dict(id=len(marks) + 1, cx=float(cen[i][0]), x0=x, x1=x + w, y0=y, y1=y + h,
                              area=int(inked[i]), high=bool(high)))
    if marks:
        grown = cv2.dilate((out > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        _, idx = cv2.distanceTransformWithLabels((out == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(int(idx.max()) + 1, np.int32)
        on = out > 0
        lut[idx[on]] = out[on]
        out = np.where(grown, lut[idx], 0).astype(np.int32)
    return out, marks


def column_profile(a: np.ndarray, thr: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """(ink mass per column in units of one stroke thickness, number of separate strokes per column)."""
    ink = a > thr
    mass = ink.sum(0).astype(np.float32)
    d = np.diff(np.vstack([np.zeros((1, ink.shape[1]), bool), ink]).astype(np.int8), axis=0)
    runs = (d == 1).sum(0).astype(np.float32)
    stroke = float(np.median(mass[mass > 0] / np.maximum(runs[mass > 0], 1))) if (mass > 0).any() else 8.0
    return mass / max(stroke, 1.0), runs


def cut_cost(body: np.ndarray) -> np.ndarray:
    """Cost of cutting at each column: gaps are free, a single thin stroke is cheap."""
    mass, runs = column_profile(body)
    cost = mass.copy()
    cost[runs >= 2] += 1.5 * (runs[runs >= 2] - 1)
    return np.convolve(cost, np.ones(3) / 3, mode="same")


# --------------------------------------------------------------------------------------
# a word prepared for cutting
# --------------------------------------------------------------------------------------

@dataclass
class Prepared:
    g: Glyph
    up: np.ndarray  # upright raster
    body: np.ndarray  # the same without dots and accents
    x0: int  # ink span of the whole word in ``up`` (cuts are measured from x0)
    x1: int
    b0: int  # ink span of the body
    b1: int
    chars: list[str]  # the characters that take room on the line
    cost: np.ndarray  # cost of cutting at each column
    F: np.ndarray = field(default=None, repr=False)  # (columns / STEP, NB) ink cover
    C: np.ndarray = field(default=None, repr=False)  # cumulative sums of F along the word
    edges: list[int] = field(default_factory=list)  # len(chars) + 1 columns of ``up``
    fixed: bool = False

    @property
    def n(self) -> int:
        return len(self.chars)


def prepare_word(g: Glyph) -> Prepared:
    up, _ = upright(g)
    marks, _ = find_marks(up, g.oy, ticks=any(ch in APOSTROPHES for ch in g.text))
    body = np.where(marks > 0, 0, up).astype(np.float32)
    x0, x1 = cuts_from(g, up), ink_span(up)[1]
    b0, b1 = ink_span(body)
    chars = [g.text[i] for i in footprint(g.text)]
    p = Prepared(g, up, body, x0, x1, b0, b1, chars, cut_cost(body))
    h, w = body.shape
    top, bottom = g.oy - UP, g.oy + DOWN
    cover = np.clip(body, 0.0, 1.0)
    pad_t, pad_b = max(0, -top), max(0, bottom - h)
    crop = np.pad(cover[max(0, top): min(h, bottom)], ((pad_t, pad_b), (0, (-w) % STEP)))
    p.F = crop.reshape(NB, BAND, crop.shape[1] // STEP, STEP).mean(axis=(1, 3)).T.astype(np.float32)
    p.C = np.vstack([np.zeros((1, NB), np.float32), np.cumsum(p.F, axis=0)])
    return p


def pooled(p: Prepared, q: np.ndarray, wd: int) -> np.ndarray:
    """Descriptions (len(q), LB, NB) of the pieces that start at columns ``q`` and are ``wd`` columns wide
    (both in units of STEP)."""
    e = q[:, None] + wd * np.arange(LB + 1)[None, :] / LB
    fl = np.minimum(np.floor(e).astype(int), p.F.shape[0] - 1)
    fr = (e - fl)[..., None]
    ci = p.C[fl] + fr * p.F[fl]
    return np.diff(ci, axis=1) / (wd / LB)


def describe(p: Prepared, a: int, b: int) -> np.ndarray:
    """Description (LB, NB) of the piece between raster columns a and b."""
    wd = max((b - a) / STEP, 1e-3)
    e = a / STEP + wd * np.arange(LB + 1) / LB
    fl = np.clip(np.floor(e).astype(int), 0, p.F.shape[0] - 1)
    fr = (e - fl)[:, None]
    ci = p.C[fl] + fr * p.F[fl]
    return np.diff(ci, axis=0) / (wd / LB)


# --------------------------------------------------------------------------------------
# cuts from letter widths alone (the starting point)
# --------------------------------------------------------------------------------------

def width_cuts(p: Prepared) -> list[int]:
    """Cut columns between consecutive letters, from expected widths and cheap places to cut."""
    n = p.n
    if n <= 1:
        return []
    x0, x1 = p.b0, p.b1
    W = x1 - x0
    e = np.array([letter_width(c) for c in p.chars], float)
    bounds = x0 + np.cumsum(e)[:-1] / e.sum() * W  # expected cut positions
    sm = p.cost
    unit = W / e.sum()
    lo = 0.45
    xs = np.arange(x0, x1)
    INF = 1e9
    prev = np.full(len(xs), INF)
    back = []
    for k in range(n - 1):
        cur = np.full(len(xs), INF)
        arg = np.zeros(len(xs), int)
        want = e[k] * unit
        for i, x in enumerate(xs):
            pos_pen = ((x - bounds[k]) / unit) ** 2 * 1.2
            if k == 0:
                width = x - x0
                if width < lo * want:
                    continue
                cur[i] = sm[x] * 1.6 + pos_pen + ((width - want) / unit) ** 2 * 1.5
                continue
            j0 = max(0, i - int(2.2 * want))
            j1 = i - int(lo * want)
            if j1 <= j0:
                continue
            widths = x - xs[j0:j1]
            c = prev[j0:j1] + ((widths - want) / unit) ** 2 * 1.5
            j = int(np.argmin(c))
            if c[j] >= INF:
                continue
            cur[i] = c[j] + sm[x] * 1.6 + pos_pen
            arg[i] = j0 + j
        back.append(arg)
        prev = cur
    want = e[-1] * unit
    final = prev + ((x1 - xs - want) / unit) ** 2 * 1.5
    final[(x1 - xs) < lo * want] = INF
    i = int(np.argmin(final))
    if final[i] >= INF:
        return [int(round(b)) for b in bounds]
    cuts = [0] * (n - 1)
    for k in range(n - 2, -1, -1):
        cuts[k] = int(xs[i])
        i = int(back[k][i]) if k > 0 else i
    return cuts


# --------------------------------------------------------------------------------------
# letter templates
# --------------------------------------------------------------------------------------

class Templates:
    """Sum of the descriptions of every letter's instances, and of their widths."""

    def __init__(self) -> None:
        self.sum: dict[str, np.ndarray] = {}
        self.n: dict[str, int] = {}
        self.widths: dict[str, list[float]] = {}

    def add(self, ch: str, d: np.ndarray, width: float) -> None:
        if ch not in self.sum:
            self.sum[ch] = np.zeros((LB, NB), np.float64)
            self.n[ch] = 0
            self.widths[ch] = []
        self.sum[ch] += d
        self.n[ch] += 1
        self.widths[ch].append(width)

    def without(self, ch: str, own: list[np.ndarray]) -> np.ndarray | None:
        """Mean description of a letter, leaving out the given instances; None if too few are left."""
        n = self.n.get(ch, 0) - len(own)
        if n < 2:
            return None
        s = self.sum[ch] - (np.sum(own, axis=0) if own else 0.0)
        return (s / n).astype(np.float32)

    def width(self, ch: str, unit: float) -> tuple[float, float]:
        """(typical width, tolerance) of a letter in raster pixels."""
        prior = prior_width(ch) * unit
        ws = self.widths.get(ch, [])
        if not ws and ch.isupper() and self.widths.get(ch.lower()):
            prior = 1.3 * float(np.median(self.widths[ch.lower()]))
        k = len(ws)
        mean = (float(np.median(ws)) * k + prior * 2) / (k + 2) if k else prior
        return mean, max(0.2 * mean, 10.0)


def learn(words: list[Prepared]) -> tuple[Templates, float]:
    t = Templates()
    scale = []
    for p in words:
        if len(p.edges) != p.n + 1:
            continue
        for k, ch in enumerate(p.chars):
            t.add(ch, describe(p, p.edges[k], p.edges[k + 1]), float(p.edges[k + 1] - p.edges[k]))
        if p.n >= 3:
            scale.append((p.b1 - p.b0) / max(sum(prior_width(c) for c in p.chars), 1e-6))
    return t, (float(np.median(scale)) if scale else 0.85 * PPC)


def align(p: Prepared, t: Templates, unit: float) -> tuple[list[int], list[float]]:
    """Best cuts of one word under the templates (built without this word): (edges, cost per letter)."""
    n = p.n
    if n == 1:
        return [p.b0, p.b1], [0.0]
    s0, s1 = p.b0 // STEP, -(-p.b1 // STEP)  # first and one-past-last description column
    L = s1 - s0
    own: dict[str, list[np.ndarray]] = {}
    if len(p.edges) == n + 1:
        for k, ch in enumerate(p.chars):
            own.setdefault(ch, []).append(describe(p, p.edges[k], p.edges[k + 1]))
    tmpl = {ch: t.without(ch, own.get(ch, [])) for ch in set(p.chars)}
    wstat = {ch: t.width(ch, unit) for ch in set(p.chars)}
    # cost of cutting at every description column: the cheapest raster column near it
    cc = np.full(L + 1, 0.0, np.float32)
    where = np.zeros(L + 1, int)
    for i in range(L + 1):
        x = (s0 + i) * STEP
        a, b = max(p.b0, x - 3), min(p.b1, x + 4)
        if b > a:
            j = int(np.argmin(p.cost[a:b]))
            cc[i], where[i] = p.cost[a + j], a + j
        else:
            where[i] = int(np.clip(x, p.b0, p.b1))
    INF = 1e9
    # shape cost of every piece: shape[ch][start, width]
    max_w = min(L, int(max(2.4 * wstat[ch][0] for ch in wstat) / STEP) + 1)
    shape: dict[str, np.ndarray] = {}
    pieces: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # width -> (descriptions of all pieces, their mean squares)

    def described(wd: int) -> tuple[np.ndarray, np.ndarray]:
        if wd not in pieces:
            nq = L - wd + 1
            P = pooled(p, s0 + np.arange(nq, dtype=float), wd).reshape(nq, -1).astype(np.float32)
            pieces[wd] = (P, np.einsum("ij,ij->i", P, P) / P.shape[1])
        return pieces[wd]

    for ch, mu in tmpl.items():
        tab = np.full((L + 1, max_w + 1), INF, np.float32)
        mean, tol = wstat[ch]
        lo, hi = max(2, int(0.45 * mean / STEP)), min(max_w, int(2.3 * mean / STEP) + 1)
        flat = None if mu is None else mu.ravel().astype(np.float32)
        mu2 = 0.0 if flat is None else float(flat @ flat) / flat.size
        for wd in range(lo, hi + 1):
            nq = L - wd + 1
            if nq <= 0:
                break
            wcost = W_WIDTH * ((wd * STEP - mean) / tol) ** 2
            if flat is None:
                tab[:nq, wd] = wcost + W_SHAPE * 1.0  # nothing to compare with: an average fit is assumed
            else:
                P, P2 = described(wd)  # mean((P - mu)^2) = mean(P^2) - 2 mean(P mu) + mean(mu^2)
                tab[:nq, wd] = wcost + W_SHAPE * np.maximum(P2 - 2.0 * (P @ flat) / flat.size + mu2, 0.0) / VAR
        shape[ch] = tab
    best = np.full((n + 1, L + 1), INF, np.float64)
    back = np.zeros((n + 1, L + 1), int)
    best[0, 0] = 0.0
    ends = np.arange(L + 1)[:, None]
    wds = np.arange(1, max_w + 1)[None, :]
    starts = ends - wds  # start column of a piece that ends at column e and is w columns wide
    ok = starts >= 0
    st = np.where(ok, starts, 0)
    for k in range(1, n + 1):
        tab = shape[p.chars[k - 1]]
        c = np.where(ok, best[k - 1][st] + tab[st, wds], INF)
        j = np.argmin(c, axis=1)
        val = c[np.arange(L + 1), j]
        if k < n:
            val = val + W_CUT * cc
        else:
            val[:L] = INF  # the last letter ends where the word ends
        best[k] = np.minimum(val, INF)
        back[k] = st[np.arange(L + 1), j]
    if best[n, L] >= INF:
        return [], []
    cols = [L]
    for k in range(n, 0, -1):
        cols.append(int(back[k, cols[-1]]))
    cols = cols[::-1]
    edges = [p.b0] + [int(where[c]) for c in cols[1:-1]] + [p.b1]
    costs = []
    for k in range(n):
        ch = p.chars[k]
        mu = tmpl[ch]
        mean, tol = wstat[ch]
        d = describe(p, edges[k], edges[k + 1])
        sh = float(((d - mu) ** 2).mean() / VAR) if mu is not None else 1.0
        costs.append(round(sh + 0.15 * ((edges[k + 1] - edges[k] - mean) / tol) ** 2, 2))
    return edges, costs


# --------------------------------------------------------------------------------------
# all words
# --------------------------------------------------------------------------------------

EXACT = "exact"  # first word of a line of wordcuts.txt that was set in the window
WAS = "#was# "  # in front of the line such a line replaced
SEEN = "#seen# "  # in front of the cuts the word had in the library when the window first moved one


def _read_overrides() -> tuple[dict[str, list[int]], set[str], dict[str, list[int]]]:
    """(word name -> cuts given by hand; the names of the words whose cuts were set in the window;
    word name -> the cuts of the line that the window's line replaced)."""
    f = places.current().harvest / "wordcuts.txt"
    out: dict[str, list[int]] = {}
    exact: set[str] = set()
    was: dict[str, list[int]] = {}
    if not f.exists():
        return out, exact, was
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        kept = line.startswith(WAS)
        line = (line[len(WAS):] if kept else line).split("#")[0].strip()
        if not line or ":" not in line:
            continue
        key, vals = line.rsplit(":", 1)
        toks = vals.split()
        window = bool(toks) and toks[0] == EXACT
        nums = [int(v) for v in toks[1 if window else 0:]]
        if kept:
            if not window:
                was[key.strip()] = nums
            continue
        out[key.strip()] = nums
        if window:
            exact.add(key.strip())
    return out, exact, was


def load_overrides() -> dict[str, list[int]]:
    return _read_overrides()[0]


def seen_overrides() -> dict[str, tuple[list[int], bool]]:
    """Word name -> (the cuts it had in the built library when a cut of it was first moved in the
    window, whether those had been set in the window themselves): the ``#seen#`` lines."""
    f = places.current().harvest / "wordcuts.txt"
    out: dict[str, tuple[list[int], bool]] = {}
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith(SEEN):
            continue
        body = line[len(SEEN):].split("#")[0].strip()
        if ":" not in body:
            continue
        key, vals = body.rsplit(":", 1)
        toks = vals.split()
        window = bool(toks) and toks[0] == EXACT
        try:
            out[key.strip()] = ([int(v) for v in toks[1 if window else 0:]], window)
        except ValueError:
            continue
    return out


def exact_overrides() -> set[str]:
    """The words whose cuts were set in the window: exactly there, and for that word alone."""
    return _read_overrides()[1]


def _letter_notes() -> dict[str, list[str]]:
    f = places.current().harvest / "badletters.txt"
    out: dict[str, list[str]] = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                key, vals = line.rsplit(":", 1)
                out.setdefault(key.strip(), []).extend(vals.split())
    return out


def load_bad_letters() -> dict[str, set[int]]:
    """Letters of written words that must not be reused in other words (``harvest/badletters.txt``):
    ``<word name>: 2 3   # why`` — positions in the word, counted from 0, apostrophes not counted.
    The word itself is still used as a whole."""
    return {k: {int(v) for v in vals if v.isdigit()} for k, vals in _letter_notes().items()
            if any(v.isdigit() for v in vals)}


def load_tied_letters() -> dict[str, set[int]]:
    """Places at which a written word must not be taken apart (``harvest/badletters.txt``):
    ``<word name>: 0-1   # why`` — between letters 0 and 1 (two letters that share a stroke or lie
    over each other: nobody can say whose the ink is; together they are fine).  Returned as the
    index of the letter AFTER the place."""
    out: dict[str, set[int]] = {}
    for k, vals in _letter_notes().items():
        for v in vals:
            a, _, b = v.partition("-")
            if a.isdigit() and b.isdigit() and int(b) == int(a) + 1:
                out.setdefault(k, set()).add(int(b))
    return out


def snap(p: Prepared, x: int, reach: int = 9) -> int:
    """The cheapest column to cut at within ``reach`` pixels of x."""
    a, b = max(p.b0 + 1, x - reach), min(p.b1 - 1, x + reach + 1)
    if b <= a:
        return x
    return a + int(np.argmin(p.cost[a:b] + 0.02 * np.abs(np.arange(a, b) - x)))


def cut_words(lib: Library, rounds: int = 7, log: list[str] | None = None) -> int:
    """Set ``g.cuts`` for every harvested word: cut columns in the *upright* raster of the word,
    measured from the left end of its ink there, one fewer than the word has characters that take
    room on the line (apostrophes do not).  ``g.meta["cuts"]`` says where they come from
    (auto | hand | bad) and ``g.meta["fit"]`` how well every letter matches its template
    (about 1 = typical; 3 and more = look at it)."""
    over, exact, was = _read_overrides()
    glyphs = [g for gs in lib.words.values() for g in gs if not g.meta.get("assembled")]
    words = [prepare_word(g) for g in glyphs]
    LEARNED.clear()
    for p in words:
        p.g.meta.pop("seen", None)  # (said anew at the end, for the words the file says it of)
        # (a word whose cuts were set in the window is cut here as it was before that: see the end)
        fixed = was.get(p.g.origin) if p.g.origin in exact else over.get(p.g.origin)
        if fixed is not None and fixed == [-1]:
            p.g.cuts, p.g.meta["cuts"] = [], "bad"
            p.fixed, p.edges = True, []
        elif fixed is not None and len(fixed) == p.n - 1:
            p.edges = [p.b0] + [snap(p, p.x0 + c) for c in fixed] + [p.b1]
            p.fixed = True
            p.g.meta["cuts"] = "hand"
        else:
            if fixed is not None and log is not None:
                log.append(f"wordcuts.txt: {p.g.origin} ({p.g.text}) needs {p.n - 1} cuts, {len(fixed)} given: ignored")
            p.edges = [p.b0] + width_cuts(p) + [p.b1] if p.n > 1 else [p.b0, p.b1]
            p.g.meta["cuts"] = "auto"
        if len(p.edges) == p.n + 1 and any(b <= a for a, b in zip(p.edges, p.edges[1:])):
            p.edges = list(np.linspace(p.b0, p.b1, p.n + 1).astype(int))
    for r in range(rounds):
        t, unit = learn(words)
        moved = 0
        for p in words:
            if p.fixed or p.n < 1:
                continue
            edges, costs = align(p, t, unit)
            if not edges:
                continue
            moved += sum(abs(a - b) > 6 for a, b in zip(edges, p.edges))
            p.edges = edges
        if log is not None:
            log.append(f"letter cuts, round {r + 1}: {moved} cuts moved")
        if moved <= 0.012 * sum(max(p.n - 1, 0) for p in words):  # settled
            break
    t, unit = learn(words)
    LEARNED[""] = unit
    for ch, ws in t.widths.items():
        LEARNED[ch] = t.width(ch, unit)[0]
    for p in words:
        g = p.g
        if g.meta.get("cuts") == "bad" or len(p.edges) != p.n + 1:
            continue
        g.cuts = [int(e - p.x0) for e in p.edges[1:-1]]
        own: dict[str, list[np.ndarray]] = {}
        for k, ch in enumerate(p.chars):
            own.setdefault(ch, []).append(describe(p, p.edges[k], p.edges[k + 1]))
        fit = []
        for k, ch in enumerate(p.chars):
            mu = t.without(ch, own[ch])
            mean, tol = t.width(ch, unit)
            d = describe(p, p.edges[k], p.edges[k + 1])
            sh = float(((d - mu) ** 2).mean() / VAR) if mu is not None else -1.0
            fit.append(round(sh, 2))
        g.meta["fit"] = fit
        g.meta["body"] = [int(p.b0 - p.x0), int(p.b1 - p.x0)]
    # Cuts set in the window.  They stand exactly where the user put them, and they change this
    # word only: up to here it was cut as before (by the line his replaced, or by the program),
    # and that is what the templates hold of it.
    seen_of = seen_overrides()
    for p in words:
        g = p.g
        want = over.get(g.origin) if g.origin in exact else None
        if want is None:
            continue
        how = g.meta.get("cuts")  # how the word is cut up to here: "auto" | "hand" | "bad"
        own: dict[str, list[np.ndarray]] = {}
        if len(p.edges) == p.n + 1:
            for k, ch in enumerate(p.chars):
                own.setdefault(ch, []).append(describe(p, p.edges[k], p.edges[k + 1]))

        def fit_at(edges: list[int]) -> list[float]:
            out = []
            for k, ch in enumerate(p.chars):
                mu = t.without(ch, own.get(ch, []))
                d = describe(p, edges[k], edges[k + 1])
                out.append(round(float(((d - mu) ** 2).mean() / VAR) if mu is not None else -1.0, 2))
            return out

        # ... and the word as it was cut when the window first moved a cut of it (``#seen#``): by
        # that it goes on being chosen for other words.  (Its letters without ink: ``build``.)
        seen = None
        if g.origin in seen_of:
            cuts0, window = seen_of[g.origin]
            edges0 = [p.b0] + [p.x0 + c for c in cuts0] + [p.b1]
            if len(cuts0) == p.n - 1 and all(b > a for a, b in zip(edges0, edges0[1:])):
                seen = {"cuts": [int(c) for c in cuts0], "fit": fit_at(edges0), "how": "user" if window else how,
                        "body": [int(p.b0 - p.x0), int(p.b1 - p.x0)]}
            elif log is not None:
                log.append(f"wordcuts.txt: {g.origin} ({g.text}): the cuts it had before ({SEEN.strip()}) are no cuts of this word: ignored")
        if want == [-1]:
            g.cuts = []
            g.meta["cuts"] = "bad"
            g.meta.pop("fit", None)
            g.meta.pop("body", None)
            if seen is not None:
                g.meta["seen"] = seen
            continue
        edges = [p.b0] + [p.x0 + c for c in want] + [p.b1]
        if len(want) != p.n - 1 or any(b <= a for a, b in zip(edges, edges[1:])):
            if log is not None:
                log.append(f"wordcuts.txt: {g.origin} ({g.text}): {len(want)} cuts given, {p.n - 1} needed, inside the word "
                           f"and ascending: ignored")
            continue
        g.cuts = [int(c) for c in want]
        g.meta["cuts"] = "hand"
        g.meta["fit"] = fit_at(edges)
        g.meta["body"] = [int(p.b0 - p.x0), int(p.b1 - p.x0)]
        if seen is not None:
            g.meta["seen"] = seen
    return len(words)
