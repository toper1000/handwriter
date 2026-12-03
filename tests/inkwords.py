"""Written words without a photo, for tests of what is done with the words of a library: a few
"words" of three letter shapes are drawn here as joined, leaning strokes - an «о» (a ring), an
«л» (a hook and a stem), a «ш» (three stems on a foot) - the way a glyph of the library holds
a written word (ink amount, the line it stands on).  The real code cuts them into letters
(``wordcut.cut_words``) and takes them apart (``wordsynth.Source``)."""
from __future__ import annotations

import cv2
import numpy as np

from handwriter.glyphops import X_HEIGHT
from handwriter.ink import PPC
from handwriter.library import Glyph, Library

XH = int(X_HEIGHT * PPC)  # height of a small letter
PEN = 9
WIDTH = {"о": 62, "л": 70, "ш": 104}
WORDS = ["оло", "шло", "лош", "ошл", "олош", "шошо", "лолош", "ошош", "лошо", "шолол"]


def _letter(img: np.ndarray, ch: str, x: int, base: int) -> None:
    """Draw one letter with its left edge at column ``x``, standing on row ``base`` (upright)."""
    w = WIDTH[ch]
    top = base - XH
    if ch == "о":
        cv2.ellipse(img, (x + w // 2, base - XH // 2), (w // 2 - PEN // 2, XH // 2 - PEN // 2), 0, 0, 360, 1.0, PEN, cv2.LINE_AA)
    elif ch == "л":
        cv2.line(img, (x + 6, base - 6), (x + w // 2, top + 6), 1.0, PEN, cv2.LINE_AA)
        cv2.line(img, (x + w // 2, top + 6), (x + w - 10, top + 6), 1.0, PEN, cv2.LINE_AA)
        cv2.line(img, (x + w - 10, top + 6), (x + w - 10, base - 4), 1.0, PEN, cv2.LINE_AA)
    elif ch == "ш":
        for k in range(3):
            cx = x + 8 + k * (w - 16) // 2
            cv2.line(img, (cx, top + 6), (cx, base - 4), 1.0, PEN, cv2.LINE_AA)
        cv2.line(img, (x + 8, base - 4), (x + w - 8, base - 4), 1.0, PEN, cv2.LINE_AA)


def word(text: str, origin: str, lean: float = 0.5, wobble: int = 0) -> Glyph:
    """The glyph of a written word: drawn upright, joined along the line, then leant like handwriting."""
    gap = 16
    total = sum(WIDTH[c] for c in text) + gap * (len(text) - 1)
    pad = 24
    h, base = XH + 2 * pad + 30, pad + XH + 10
    up = np.zeros((h, total + 2 * pad), np.float32)
    x = pad
    edges = []
    for i, ch in enumerate(text):
        _letter(up, ch, x + (wobble if i % 2 else 0), base)
        x += WIDTH[ch]
        if i + 1 < len(text):
            cv2.line(up, (x - 9, base - 4), (x + gap + 9, base - 4), 1.0, 5, cv2.LINE_AA)  # the joining stroke
            edges.append(x + gap // 2 - pad)
            x += gap
    # lean it: the glyph at (x, y) is the upright picture at (x + lean * y - extra, y) - the top goes right
    extra = int(np.ceil(lean * h)) + 2
    back = np.float32([[1.0, lean, -extra], [0.0, 1.0, 0.0]])
    a = cv2.warpAffine(up, back, (up.shape[1] + extra, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.0)
    a = np.clip(cv2.GaussianBlur(a, (0, 0), 0.8) * 1.5, 0.0, 1.5).astype(np.float32)
    cols = np.where((a > 0.3).any(0))[0]
    g = Glyph(0, "word", 0, "template", origin, int(cols.min()), base, int(cols.max() - cols.min() + 1), XH, 10, text=text, a=a)
    g.meta["drawn"] = edges  # where the letters were joined (upright, from the left end of the first letter)
    return g


def library(words: list[str] | None = None) -> Library:
    """A library of the drawn words (not cut into letters yet), named W3/L1/0, W3/L1/1 ..."""
    lib = Library()
    for i, text in enumerate(words or WORDS):
        lib.add(word(text, f"W3/L{1 + i // 4}/{i % 4}", wobble=(i % 3) - 1))
    return lib
