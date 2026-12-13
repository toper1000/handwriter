"""The glyph library: every piece of ink the renderer may place, with where it came from.

Sources, in order of preference: ``template`` (the handwritten template, when it exists),
``sample`` (harvested from real pages), ``synth`` (built from the writer's strokes because
the symbol was never seen).  A higher-priority source replaces lower ones for a symbol.

A glyph is a small raster of ink *amount* at ``PPC`` pixels per cell plus the position of
its reference point: x = left edge of the ink, y = the baseline of the row it was written
on.  Keeping the baseline (instead of cropping tight and forgetting it) is what makes
descenders hang and raised signs float where the writer put them.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .ink import PPC

SOURCE_PRIORITY = {"template": 3, "sample": 2, "synth": 1}
# A second file of ink beside ink.npz, there only in a library some glyph of which had its ink
# edited in the window (``fixing.put_ink``): "now_<name>" - the picture of a glyph as it is since
# Save, until the next build writes it into ink.npz; "was_<name>" - a written word as it was
# written: by that it goes on being chosen for other words (``wordsynth.as_seen``).
EDITED = "edited.npz"


def ink_name(origin: str) -> str:
    """The name of a glyph in file names and in ``EDITED``."""
    return origin.replace("/", "_").replace("#", "n")


def ink_stored(a: np.ndarray) -> np.ndarray:
    """A picture of ink as a library file holds it."""
    return np.round(np.clip(a, -0.5, 8.0) * 4000).astype(np.int16)
TEMPLATE_ALONE = 4  # this many template instances of a symbol replace the ones from sample pages

# how a symbol sits on the line: used to find baselines and to place symbols whose row gave none
SIT = set("0123456789abcdehiklmnorstuvwxzABCDEFGHIKLMNOPRSTUVWXYZ") | {
    "alpha", "delta", "epsilon", "theta", "kappa", "lambda", "nu", "pi", "sigma", "tau", "omega", "Gamma",
    "Delta", "Theta", "Lambda", "Sigma", "Pi", "Phi", "Psi", "Omega", "excl", "question", "percent",
    "partial", "infty", "forall", "exists", "numero"}
ROW_STARTERS = ("num", "den", "sub", "sup", "lo", "hi", "index")


@dataclass
class Glyph:
    id: int
    label: str  # "x", "eq", "fn:sin", "fracbar", "word", "pair:d+x", ...
    level: int  # 0 = main line size, 1 = index size
    source: str  # template | sample | synth
    origin: str  # "sample-7/L12/#5" or a recipe name
    ox: int  # column of the reference point inside ``a``
    oy: int  # row of the baseline inside ``a``
    w: int  # ink width
    asc: int  # ink above the baseline
    desc: int  # ink below the baseline
    quality: float = 1.0  # 0..1: lighting, cleanliness
    text: str = ""  # for words: the word; for pairs: the labels
    role: str = "main"
    cuts: list = field(default_factory=list)  # for words: letter boundaries (columns in ``a``)
    meta: dict = field(default_factory=dict)
    a: np.ndarray | None = None  # float32 ink amount
    was: np.ndarray | None = None  # a written word whose ink was edited in the window: its ink as it was written

    @property
    def h(self) -> int:
        return self.asc + self.desc


class Library:
    def __init__(self) -> None:
        self.glyphs: list[Glyph] = []
        self.by_label: dict[tuple[str, int], list[Glyph]] = defaultdict(list)
        self.words: dict[str, list[Glyph]] = defaultdict(list)
        self.stats: dict = {}
        self.colour: dict | None = None

    # ---- building ----------------------------------------------------------------------
    def add(self, g: Glyph) -> Glyph:
        g.id = len(self.glyphs)
        self.glyphs.append(g)
        if g.label == "word":
            self.words[g.text].append(g)
        else:
            self.by_label[(g.label, g.level)].append(g)
        return g

    # ---- queries -----------------------------------------------------------------------
    def variants(self, label: str, level: int = 0, sources: tuple[str, ...] | None = None) -> list[Glyph]:
        """Instances of a symbol at a size level from the best source (template beats sample beats
        synth).  A symbol that the template holds only a few times (a bracket that happens to stand
        on a page of words) does not push out the many instances from the sample pages: fewer than
        ``TEMPLATE_ALONE`` template instances are used together with the sample ones."""
        gs = self.by_label.get((label, level), [])
        if sources is not None:
            gs = [g for g in gs if g.source in sources]
        if not gs:
            return []
        real = [g for g in gs if g.source != "synth"]
        if not real:
            return gs
        tpl = [g for g in real if g.source == "template"]
        return tpl if len(tpl) >= TEMPLATE_ALONE else real

    def has(self, label: str, level: int | None = None) -> bool:
        if level is None:
            return any(k[0] == label and v for k, v in self.by_label.items())
        return bool(self.by_label.get((label, level)))

    def labels(self) -> dict[tuple[str, int], int]:
        return {k: len(v) for k, v in self.by_label.items() if v}

    # ---- persistence -------------------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = []
        arrays = {}
        was = {}
        for g in self.glyphs:
            d = asdict(g)
            d.pop("a")
            d.pop("was")
            meta.append(d)
            arrays[f"g{g.id}"] = ink_stored(g.a)
            if g.was is not None:
                was["was_" + ink_name(g.origin)] = ink_stored(g.was)
        # (first of all: what that file held of glyphs "as they are now" is in ink.npz from here
        # on, or belongs to a library that is no more - it must never lie over new ink)
        (folder / EDITED).unlink(missing_ok=True)
        np.savez_compressed(folder / "ink.npz", **arrays)
        (folder / "index.json").write_text(json.dumps(
            {"ppc": PPC, "glyphs": meta, "stats": self.stats, "colour": self.colour}, ensure_ascii=False),
            encoding="utf-8")
        if was:
            np.savez_compressed(folder / EDITED, **was)

    @staticmethod
    def load(folder: str | Path) -> "Library":
        folder = Path(folder)
        data = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if data.get("ppc") != PPC:
            raise ValueError(f"library was built at {data.get('ppc')} px per cell, the code uses {PPC}")
        z = np.load(folder / "ink.npz")
        lib = Library()
        lib.stats = data.get("stats", {})
        lib.colour = data.get("colour")
        for d in data["glyphs"]:
            g = Glyph(**d)
            g.a = z[f"g{g.id}"].astype(np.float32) / 4000.0
            lib.glyphs.append(g)
            if g.label == "word":
                lib.words[g.text].append(g)
            else:
                lib.by_label[(g.label, g.level)].append(g)
        if (folder / EDITED).exists():  # (ink edited in the window: see ``EDITED``)
            more = np.load(folder / EDITED)
            names = set(more.files)
            for g in lib.glyphs:
                name = ink_name(g.origin)
                if "now_" + name in names:
                    g.a = more["now_" + name].astype(np.float32) / 4000.0
                if "was_" + name in names:
                    g.was = more["was_" + name].astype(np.float32) / 4000.0
        return lib


_CASE_ROW = re.compile(r":r\d+c\d+$")  # a row of a system / piecewise definition


def row_key(path: tuple) -> tuple:
    """The part of a leaf's structural path that decides which baseline row it sits on."""
    return tuple(p for p in path if p.rsplit(":", 1)[-1] in ROW_STARTERS or _CASE_ROW.search(p))


def is_main_row(path: tuple) -> bool:
    return not row_key(path)
