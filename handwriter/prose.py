"""Ukrainian prose in joined handwriting.

A word that the writer wrote as a whole is reused as a whole - but not twice within a page: nobody
writes a word twice alike, and the same eight letters four times down the left edge of a page
(«Навмання» at the start of four problems) show at once.  A written word rests for about a page
after it has been used; in between the word is assembled from pieces of other words (``wordsynth``),
like any word he never wrote.
"""
from __future__ import annotations

import numpy as np

from .layout import Box, Hand, glyph_box
from .library import Glyph, Library

RANK = {"template": 3, "sample": 2, "synth": 1}


SOFT_WORD = 0.19  # sharpness (build._sharpness) below which a written word is blurred: 9 of 448


class Prose:
    REST = 90  # words written before the same written instance of a word may be used again (about a page)

    def __init__(self, lib: Library, rng: np.random.Generator, synth=None):
        self.lib = lib
        self.rng = rng
        self.synth = synth  # callable(word, hand, avoid) -> Glyph | None
        self.count = 0  # words written so far
        self.last: dict[str, int] = {}  # name of a written word -> the number of the word it was last used for

    def instances(self, word: str) -> list[Glyph]:
        gs = self.lib.words.get(word) or []
        if not gs:
            return []
        best = max(RANK[g.source] for g in gs)
        return [g for g in gs if RANK[g.source] == best]

    def rested(self, word: str) -> list[Glyph]:
        """The written instances of the word that may be used now.  (Words of one or two letters
        are written alike every time and are never taken apart: they do not rest.)"""
        gs = self.instances(word)
        if len(word) <= 2 or self.synth is None:
            return gs
        # A word that is blurred in its photo (a few at the bottom rows of a page) stays soft and
        # rough however it is sharpened: where he wrote the word sharply too, those instances are
        # the word; where he did not, it is put together from sharp letters first (``word`` falls
        # back on the written one if that cannot be done).
        gs = [g for g in gs if g.meta.get("sharp", 1.0) >= SOFT_WORD]
        return [g for g in gs if self.count - self.last.get(g.origin, -10 ** 9) > self.REST]

    def whole(self, word: str, hand: Hand) -> Glyph | None:
        gs = self.rested(word)
        if not gs:
            return None
        g = hand.choose(gs)
        self.last[g.origin] = self.count
        return g

    def word(self, word: str, hand: Hand) -> Box | None:
        self.count += 1
        g = self.whole(word, hand)
        if g is None and self.synth is not None:
            written = self.instances(word)
            g = self.synth(word, hand, written or None)  # (never the word itself again: that would be the same ink)
            if g is not None:
                hand.note("assembled", word)
                from .wordsynth import describe_pieces
                made = hand.report.setdefault("pieces", {}).setdefault(word, [])
                d = describe_pieces(g)
                if d and d not in made:
                    made.append(d)
            elif written:
                g = hand.choose(written)  # it cannot be assembled: better the same word again than none
                self.last[g.origin] = self.count
        if g is None:
            return None
        return glyph_box(g, "word", "word")
