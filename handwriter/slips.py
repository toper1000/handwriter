"""Slips of the pen: what a written page has and a rendered page had not.

A page he writes is not spotless.  On his own pages (the blobs set aside as junk in
``harvest/*.txt``; sheets by scratch ``q_crossed.py``) there are

* words begun and struck out - two to five letters, sometimes the whole word, under ONE firm
  stroke through the middle of the small letters that is a little longer than the word and
  falls or rises slightly (W2 «дано», «звід»; W3; W4 «под», «віп»; W5), now and then under two
  strokes (W4 «тако», «спри»);
* a single letter under a cross of two strokes (W2 «Ж», W3 «х», W4 «з») - NOT imitated: under
  the cross nothing of a small letter is left to see, and the cross reads as a letter or a sign;
* a digit under one steep stroke that reaches above and below it (sample-3 «2[3]25»,
  sample-7 «2x[2]»);
* writing he went over a second time, which comes out broader and darker («куль» and «Навмання»
  on W1, the «а» of the alphabet row on W2).

About three crossings on a template page of words, fewer than one on a page of his homework.

This module adds such things to a document while it is laid out.  It is OFF unless asked for
(``pipeline.render(..., slips="few" | "more")``); switched off, no line of it runs and a page
comes out exactly as before.

Content.  Nothing of the text is changed, left out or replaced: what is struck out is extra ink
in front of the word or number it belongs to, and that word or number follows whole.  A stroke
through a sign makes another sign of it (a minus under a steep stroke is a plus, «=» is «≠»),
so only letters and digits are ever struck.  Every slip is listed in the report.

The decisions (where, what) are drawn from a generator of their own, seeded from the seed of the
render.  The strokes are ribbons of his ink (``graph.Pen``: cut from his fraction bars).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .graph import Pen
from .ink import PPC
from .layout import Atom, Box, Hand, Ink, assemble, glyph_box
from .library import Glyph
from .wordcut import SLANT, XH

C = float(PPC)
LEVELS = ("off", "few", "more")


@dataclass(frozen=True)
class Rates:
    """How often: one in so many, on average.  Counted on the 26 pages of packs 1 and 2 of
    Variant 4 (scratch ``q_count.py``): a page of solutions holds about 37 words (27 of them of
    three letters or more), 15 numbers and 58 letters and digits of formulas; a page of running
    text 65 words and more."""

    false_start: float  # words of three letters or more
    struck_number: float  # numbers
    retraced_word: float  # words
    retraced_symbol: float  # letters and digits of formulas and numbers


# Per page of solutions, on average:
#   "few":  0.5 words begun and struck + 0.3 numbers struck = under one crossing, and under two
#           places gone over twice (1.0 words + 0.7 symbols) - near his homework pages;
#   "more": 1.5 + 0.9 = between two and three crossings, and between four and five places gone
#           over twice (2.6 + 1.9) - near his template pages of words (three crossings a page).
RATES = {"few": Rates(55.0, 50.0, 38.0, 85.0), "more": Rates(18.0, 16.0, 14.0, 30.0)}


class _Every:
    """Something that happens once in ``mean`` items, spaced as chance spaces things - but not
    twice in a row and not after an endless wait (waiting times of a gamma distribution)."""

    def __init__(self, rng: np.random.Generator, mean: float):
        self.rng, self.mean = rng, mean
        self.left = float(rng.uniform(0.15, 1.0)) * mean  # (the first one comes somewhere on the first stretch)

    def __call__(self) -> bool:
        self.left -= 1.0
        if self.left > 0.0:
            return False
        self.left = float(self.rng.gamma(3.0, self.mean / 3.0))
        return True

    def again(self) -> None:
        """It could not be done here: at the next opportunity, then."""
        self.left = 0.0


def _wander(rng: np.random.Generator, s: np.ndarray, amp: float) -> np.ndarray:
    """Sideways unrest of a quick stroke along its length ``s`` (px), in px."""
    out = np.zeros_like(s)
    for lam, a in ((3.0, 1.0), (1.2, 0.45), (0.5, 0.16)):
        out += a * rng.normal() * np.sin(2 * np.pi * s / (lam * C * rng.uniform(0.7, 1.4)) + rng.uniform(0, 6.3))
    return out * amp * C


def stroke_path(rng: np.random.Generator, a, b, amp: float = 0.012, bow: float = 0.02) -> np.ndarray:
    """A quick straight stroke from ``a`` to ``b`` (px) as a hand makes it: slightly bowed, not quite steady."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    n = max(3, int(length / 3))
    t = np.linspace(0.0, 1.0, n)
    d = (b - a) / max(length, 1e-6)
    nrm = np.array([-d[1], d[0]])
    w = _wander(rng, t * length, amp)
    w -= w[0]
    w += bow * C * rng.normal() * 4 * t * (1 - t) * min(1.0, length / (2.0 * C))
    return a[None, :] + (b - a)[None, :] * t[:, None] + nrm[None, :] * w[:, None]


def retraced(a: np.ndarray, rng: np.random.Generator, mask: np.ndarray | None = None) -> np.ndarray:
    """Ink gone over a second time: the second pass does not lie exactly on the first, so the
    strokes come out broader and darker.  ``mask`` (0..1): where the pen went again."""
    h, w = a.shape
    ang = rng.uniform(0, 2 * np.pi)
    r = rng.uniform(0.8, 2.0)
    # The second pass follows the first closely - beside it by a tenth to a fifth of the pen's
    # width, a little differently everywhere - and is made with more pressure, so it is broader.
    # (Further apart the two passes showed as two lines side by side on his thin upstrokes; his
    # retraced «куль» has fat strokes, not double ones.)
    fx = gaussian_filter(rng.normal(0, 1.0, (h, w)), 14.0)
    fy = gaussian_filter(rng.normal(0, 1.0, (h, w)), 14.0)
    fx *= 1.0 / max(float(np.abs(fx).max()), 1e-6)
    fy *= 1.0 / max(float(np.abs(fy).max()), 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    broad = cv2.dilate(np.maximum(a, 0.0), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    second = cv2.remap(broad, (xx - r * np.cos(ang) - fx).astype(np.float32),
                       (yy - r * np.sin(ang) - fy).astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    if mask is not None:
        second = second * mask
    firm = a[a > 0.3]
    top = 1.18 * float(np.percentile(firm, 97)) if firm.size else 2.0
    out = a + float(rng.uniform(0.6, 0.85)) * second
    return np.where(out > a, np.minimum(out, np.maximum(a, top)), a).astype(np.float32)


class Slips:
    def __init__(self, level: str, seed: int, hand: Hand, rates: Rates | None = None):
        if rates is None and level not in RATES:
            raise ValueError(f"slips: {level!r} is not one of {', '.join(LEVELS)}")
        self.level = level
        self.hand = hand
        self.rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x511B5])
        self.pen = Pen(hand.lib, self.rng)
        r = rates or RATES[level]
        self.start = _Every(self.rng, r.false_start)
        self.number = _Every(self.rng, r.struck_number)
        self.word = _Every(self.rng, r.retraced_word)
        self.symbol = _Every(self.rng, r.retraced_symbol)
        self.done: list[str] = []  # every slip, for the report
        self.struck = 0
        self.gone_over = 0

    # ---- strokes ---------------------------------------------------------------------------
    def _stroke_ink(self, paths: list[np.ndarray], gain: float, thin: float) -> Ink:
        """Strokes along the given paths (box coordinates: x right, y down from the baseline) as one piece of ink."""
        pts = np.concatenate(paths)
        pad = 16
        x0, y0 = int(np.floor(pts[:, 0].min())) - pad, int(np.floor(pts[:, 1].min())) - pad
        x1, y1 = int(np.ceil(pts[:, 0].max())) + pad, int(np.ceil(pts[:, 1].max())) + pad
        canvas = np.zeros((y1 - y0, x1 - x0), np.float32)
        for p in paths:
            self.pen.draw(canvas, p - [x0, y0], gain * float(self.rng.uniform(0.94, 1.06)), thin)
        ys, xs = np.where(canvas > 0.3)
        if not len(xs):
            ys, xs = np.where(canvas > 0.0)
        ix0, ix1, iy0, iy1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        g = Glyph(0, "strike", 0, "template", "slip", ix0, -y0, ix1 - ix0, -y0 - iy0, iy1 + y0, 1.0,
                  a=canvas, meta={"peak": self.pen.peak, "slip": "strike"})
        return Ink(g, float(x0 + ix0), 0.0, soft=True)

    @staticmethod
    def _extent(box: Box) -> tuple[float, float, float, float]:
        """Ink of a box: left, right, top, bottom (px; y down from the baseline)."""
        x0 = min(k.x for k in box.inks)
        x1 = max(k.x + k.g.w * k.sx for k in box.inks)
        top = min(k.y - k.g.asc * k.sy for k in box.inks)
        bot = max(k.y + k.g.desc * k.sy for k in box.inks)
        return float(x0), float(x1), float(top), float(bot)

    @staticmethod
    def _body(box: Box, top: float) -> float:
        """How high the bodies of what stands in the box reach above the baseline (px).  For a
        word: the tops of its small letters as they ARE in this word (the median, over its
        columns, of the highest ink within a small letter's reach) - he writes some words with
        letters half as high as others, and a stroke at the middle of a standard letter lay
        along the TOPS of those: an overline («ра» read «та» with its bar, the proofreader)."""
        if box.first[1] != "word":
            return -top
        k = box.inks[0]
        g = k.g
        r0 = max(0, int(g.oy - 1.1 * XH))
        zone = g.a[r0:int(g.oy)] > 0.3
        cols = zone.any(0)
        if not cols.any():
            return float(np.clip(-top, 0.3 * XH, XH))
        tops = (zone.shape[0] - zone[:, cols].argmax(0)) * k.sy
        return float(np.clip(np.median(tops), 0.3 * XH, XH))

    def strike(self, box: Box, how: str) -> Box:
        """The box with a crossing drawn over it.  ``how``: "line" (one stroke through the middle,
        now and then two), "slash" (one long stroke across a single digit, at about 45 degrees)."""
        rng = self.rng
        x0, x1, top, bot = self._extent(box)
        out = Box(first=box.first, last=box.last)
        out.add(box, 0.0)
        paths: list[np.ndarray] = []
        if how == "line":
            # through the middle of the small letters / of the digits, from a little before the
            # first letter to a little past the last one
            # ... and THROUGH them from end to end: neither end higher than three quarters of
            # the bodies nor lower than a quarter (above, the stroke is the bar of a «т» or an
            # overline; below, an underline)
            body = self._body(box, top)
            y = -body * float(rng.uniform(0.42, 0.58))
            a = np.array([x0 - rng.uniform(0.06, 0.3) * C, y])
            b = np.array([x1 + rng.uniform(0.04, 0.34) * C, y])
            tilt = float(np.clip(rng.normal(0.035, 0.05) * (b[0] - a[0]), -0.2 * body, 0.3 * body))  # mostly falling a little
            a[1] -= tilt / 2
            b[1] += tilt / 2
            paths.append(stroke_path(rng, a, b))
            if rng.random() < 0.28:
                # a second stroke, begun and ended elsewhere and at an angle of its own: the two
                # run apart or cross (W4 «тако», «спри»), they are not a pair of ruled lines
                d1 = float(rng.uniform(0.16, 0.3)) * body * (1 if rng.random() < 0.6 else -1)
                d2 = d1 + float(rng.uniform(0.1, 0.25)) * body * (1 if rng.random() < 0.5 else -1)
                if rng.random() < 0.5:
                    d1, d2 = d2, d1
                a2 = a + [rng.uniform(-0.1, 0.25) * C, d1]
                b2 = b + [rng.uniform(-0.3, 0.1) * C, d2]
                # (the second one, too, stays inside the letters)
                a2[1] = float(np.clip(a2[1], -0.82 * body, -0.16 * body))
                b2[1] = float(np.clip(b2[1], -0.82 * body, -0.16 * body))
                paths.append(stroke_path(rng, a2, b2))
        else:
            h = max(bot - top, 0.5 * C)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (top + bot)
            # One long stroke, reaching well past the digit at both ends and ACROSS its strokes, as
            # on sample-7 («2x[2]»): at about 45 degrees.  Steeper (7 to 29 degrees from upright, as
            # on sample-3) it lay along the stem of a «7» or a «6» and the struck digit read as a
            # digit: «171·15» for «171 · 5», «m = 68» for «m = 8» (the proofreader, and my own eyes).
            lean = float(rng.uniform(0.75, 1.15))
            half = 0.5 * h + float(rng.uniform(0.2, 0.34)) * C
            a = np.array([cx - lean * half + rng.normal(0, 0.03) * C, cy + half])
            b = np.array([cx + lean * half + rng.normal(0, 0.03) * C, cy - half])
            paths.append(stroke_path(rng, a, b, bow=0.03))
        # a crossing is made with a firm hand: darker and a little broader than the writing
        ink = self._stroke_ink(paths, gain=float(rng.uniform(1.04, 1.18)), thin=float(rng.uniform(0.96, 1.08)))
        out.inks.append(ink)
        g = ink.g
        # The box begins where the stroke begins, and ends where it ends: the room in front of the
        # struck piece and behind it is room up to the STROKE.  (Measured from the digit, a stroke
        # across an «8» began on the «≈» in front of it - a stroke on a sign is another sign.)
        left = min(k.x for k in out.inks)
        if left < 0.0:
            for k in out.inks:
                k.x -= left
            out.w -= left
        out.w = max(out.w, ink.x + g.w)
        out.asc, out.desc = max(out.asc, float(g.asc)), max(out.desc, float(g.desc))
        return out

    # ---- words -----------------------------------------------------------------------------
    def _false_text(self, word: str) -> str | None:
        """What he began to write before he struck it out and wrote ``word``."""
        rng = self.rng
        n = len(word)
        if n < 3 or not word.isalpha():
            return None
        # (Never a single letter: under a cross of two strokes - his way, W2 «Ж», W4 «з» - nothing
        # of a small letter can be seen, and what stands on the page is a «х» or a «×» between two
        # words: «лише × один», «Усього х наслідків» - the proofreader.  Two letters and more are
        # struck through the middle and stay letters under a stroke.)
        kind = rng.choice(["start", "skip", "whole"], p=[0.58, 0.25, 0.17])
        if kind == "whole" and n <= 6:
            return word
        if kind == "skip" and n >= 4:
            # a letter left out: noticed one letter later
            k = int(rng.integers(1, min(n - 2, 4) + 1))
            if word[k + 1] != word[k]:
                return word[:k] + word[k + 1]
        return word[: int(rng.integers(2, min(n - 1, 5) + 1))]

    def _false_start(self, at: Atom, line: int) -> Atom | None:
        g = at.box.inks[0].g
        word = g.text
        text = self._false_text(word)
        words = getattr(self.hand, "words", None)
        if text is None or words is None:
            return None
        made, _ = words.make(text)
        if made is None:
            return None
        made.meta["slip"] = "false start"
        box = self.strike(glyph_box(made, "word", "word"), "line")
        self.struck += 1
        self.done.append(f"line {line}: «{text}» {'written' if text == word else 'begun'} and struck out in front of «{word}»")
        return Atom(box, gap=at.gap, brk="space", first=("word", "word"), last=("word", "word"), under=at.under)

    def _mask(self, g: Glyph) -> tuple[np.ndarray | None, str]:
        """Which letters of a word he goes over again: (where, what for the report)."""
        rng = self.rng
        a = g.a
        cols = np.where((a > 0.3).any(0))[0]
        if not len(cols):
            return None, ""
        x0, x1 = int(cols.min()), int(cols.max()) + 1
        n = max(len(g.text), 1)
        # A short word may be gone over as a whole; of a long one only a few letters are.  (A whole
        # «ймовірність» gone over stood out on the page like a heading - as his heavy «Навмання»
        # of page W1 did when it was reused.)
        if n <= 3 or (n == 4 and rng.random() < 0.5):
            return None, "the whole word"
        k = int(rng.integers(1, 4))  # one to three letters
        i = int(rng.integers(0, n - k + 1))
        # (where a letter begins is known well enough from its share of the word's width: the
        # edges of what is gone over are soft, and a pen that goes over a letter does not stop
        # at its boundary)
        xa, xb = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + k) / n
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
        up = xx + SLANT * (yy - g.oy)  # the writing leans: a letter is a leaning band
        soft = 7.0
        m = np.clip((up - xa) / soft + 0.5, 0, 1) * np.clip((xb - up) / soft + 0.5, 0, 1)
        return m.astype(np.float32), f"letters {i + 1}-{i + k}" if k > 1 else f"letter {i + 1}"

    def _retrace_word(self, ink: Ink, line: int) -> None:
        g = ink.g
        mask, what = self._mask(g)
        if not what:
            return
        ink.g = replace(g, a=retraced(g.a, self.rng, mask), meta={**g.meta, "slip": "retraced"})
        self.gone_over += 1
        self.done.append(f"line {line}: «{g.text}» gone over a second time ({what})")

    # ---- numbers and symbols ---------------------------------------------------------------
    @staticmethod
    def _digit(at: Atom) -> bool:
        return (at.box is not None and len(at.box.inks) == 1 and at.first == at.last and at.first[0].isdigit()
                and len(at.first[0]) == 1 and at.level == 0 and not at.rep and at.under is None)

    def _wrong_number(self, atoms: list[Atom], i: int, line: int) -> Atom | None:
        """A number that begins at atom ``i``, written wrongly: to be struck out in front of it."""
        rng, hand = self.rng, self.hand
        j = i
        while j < len(atoms) and self._digit(atoms[j]) and (j == i or atoms[j].gap < 0.3 * C):
            j += 1
        digits = [atoms[k].first[0] for k in range(i, j)]
        text_digit = atoms[i].box.inks[0].g.meta.get("text")
        wrong = list(digits[:3])
        k = int(rng.integers(len(wrong)))
        # A digit alone under one stroke must stay a digit under a stroke.  The stroke rises to
        # the right at about 45 degrees, as his does - and so do the stem of his 1, 4 and 7, the
        # tail of his 9, the neck of his 6 and the diagonal of his 2: on them the stroke lies
        # ALONG the digit and disappears in it (a struck 9 read «ø» and «6», a struck 7 a fat «1»;
        # two proofreaders, and the zoom), and the other way across a stem it makes a «×».  A 0
        # under a stroke is an empty set.  That leaves 3, 5 and 8, whose strokes it crosses.
        # Two digits and more are struck through the middle like a word, whatever they are.
        pool = "358" if len(wrong) == 1 else "123456789"
        wrong[k] = str(rng.choice([d for d in pool if d != wrong[k]]))
        parts = []
        for n, d in enumerate(wrong):
            g = hand.text_digit(d) if text_digit else hand.pick(d, 0)
            b = glyph_box(g, d)
            parts.append(Atom(b, gap=hand.gap(parts[-1].last, b.first, 0) if parts else 0.0, first=b.first, last=b.last))
        box = assemble(hand, parts)
        # one digit: one long stroke across it (never a cross: a cross hides the digit, and what is
        # left in the formula is a «×» or an «x» - «1, 2, X 3, ..., 20» read the proofreader)
        box = self.strike(box, "line" if len(wrong) > 1 else "slash")
        # The room between the struck number and what stands beside it belongs to the struck
        # piece itself: a third to half a cell behind the end of the stroke, a little in front.
        # (As a gap in front of the right number it was tightened with the other gaps of a line
        # that had to be squeezed: «12, [25]15, 18», «m = [9]5».)
        box = box.shifted(0.06 * C)
        box.w += float(rng.uniform(0.3, 0.5)) * C
        self.struck += 1
        self.done.append(f"line {line}: «{''.join(wrong)}» written and struck out in front of «{''.join(digits)}»")
        return Atom(box, gap=atoms[i].gap, first=atoms[i].first, last=atoms[i].last, level=0)

    # ---- the whole -------------------------------------------------------------------------
    def apply(self, atoms: list[Atom], line: int) -> list[Atom]:
        """The atoms of a line of the document with the slips of the pen that fall into it."""
        rng, hand = self.rng, self.hand
        out: list[Atom] = []
        for i, at in enumerate(atoms):
            box = at.box
            if box is None:
                out.append(at)
                continue
            is_word = (at.first == ("word", "word") and len(box.inks) == 1 and box.inks[0].g.label == "word"
                       and bool(box.inks[0].g.text))
            if is_word and at.under is None and len(box.inks[0].g.text) >= 3 and self.start():
                extra = self._false_start(at, line)
                if extra is None:
                    self.start.again()
                else:
                    out.append(extra)
                    at.gap = hand.wide(float(np.clip(hand.space(("word", "word"), ("word", "word")), 0.5 * C, 1.2 * C)))
            elif i > 0 and self._digit(at) and (not self._digit(atoms[i - 1]) or at.gap >= 0.3 * C) \
                    and (atoms[i - 1].last[1] not in ("dec", "punct", "pin") or at.gap >= 0.3 * C) \
                    and self.number():
                # (not the number a line begins with: that is the number of a list item or of a step)
                extra = self._wrong_number(atoms, i, line)
                out.append(extra)
                at.gap = float(rng.uniform(0.0, 0.06)) * C  # (the room is part of the struck piece)
            for ink in box.inks:
                g = ink.g
                if g.a is None or ink.fixed or g.meta.get("slip"):
                    continue
                if g.label == "word" and g.text:
                    if len(g.text) >= 2 and self.word():
                        self._retrace_word(ink, line)
                elif (g.label.isdigit() or (len(g.label) == 1 and g.label.isalpha())) and self.symbol():
                    ink.g = replace(g, a=retraced(g.a, rng), meta={**g.meta, "slip": "retraced"})
                    self.gone_over += 1
                    self.done.append(f"line {line}: «{g.label}» gone over a second time")
            out.append(at)
        return out

    def summary(self) -> str:
        return f"{self.struck} struck out, {self.gone_over} gone over a second time"
