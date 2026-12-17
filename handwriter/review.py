"""Pictures for looking at a library and correcting it - what the review pages of the window
show, made without the window.

    row_picture(place, page, line)     a row of a written template page: every piece of ink in the
                                       colour of the symbol it was given to, the symbol written
                                       beside it; ``RowPicture.blob_at`` says which piece of ink
                                       lies under a point of the picture
    glyph_picture(glyph)               one glyph of the built library, on its line
    letters_picture(word, cuts)        a written word with every letter's ink in its own colour, as
                                       the renderer takes it when the word is cut at ``cuts``; and
                                       the way from a point of the picture to a cut and back
    inks_at(layout, u, v)              which glyphs of a rendered page stand at a point of it
    origin_of(glyph)                   where its ink comes from: the glyph of the library, or the
                                       written words an assembled word was pieced together from
    word_again(lib, word, cuts_of)     an assembled word of a rendered page as the next render writes
                                       it when a written word one of its pieces comes from is cut
                                       elsewhere - or, in words, why it will be written another way
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from . import fixing, making
from .places import Place

COLOURS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 140, 160),
           (140, 86, 75), (227, 26, 150), (90, 90, 255), (120, 150, 0), (200, 100, 0), (0, 110, 60)]
LOOSE = (255, 0, 0)  # ink of the row that belongs to nothing
JUNK = (190, 190, 190)  # ink that was said to be no writing
OTHER = (150, 150, 150)  # ink of a neighbouring row
PICKED = (0, 0, 0)  # the entry that is being edited


@dataclass
class RowPicture:
    image: Image.Image
    box: tuple[int, int, int, int]  # the part of the prepared page that is shown (raster pixels)
    view: float  # picture pixels per raster pixel
    labels: np.ndarray  # blob number of every raster pixel of the box
    entries: list  # ``fixing.Entry`` of the row
    owner: dict[int, int]  # blob -> index of the entry it belongs to
    loose: list[int]  # blobs of this row that belong to nothing
    junk: set[int]
    origin: tuple[float, float, int] = (0.0, 0.0, 128)  # of the page raster: u0, v0, pixels per cell

    def cells(self, x: float, y: float) -> tuple[float, float]:
        """Where point (x, y) of the picture lies on the page, in cells (u, v)."""
        u0, v0, ppc = self.origin
        h, w = self.labels.shape
        px, py = min(max(x / self.view, 0.0), w - 1.0), min(max(y / self.view, 0.0), h - 1.0)
        return u0 + (self.box[0] + px) / ppc, v0 + (self.box[1] + py) / ppc

    def blob_at(self, x: float, y: float) -> int:
        """The piece of ink under point (x, y) of the picture (0: none); a near miss counts."""
        px, py = int(x / self.view), int(y / self.view)
        h, w = self.labels.shape
        if not (0 <= px < w and 0 <= py < h):
            return 0
        r = 6
        part = self.labels[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1]
        ids = part[part > 0]
        return int(np.bincount(ids).argmax()) if len(ids) else 0


def _prep(place: Place, page: str):
    with making.working_on(place):
        from .harvest import prepare
        return prepare(page)


def row_picture(place: Place, page: str, line: int, picked: int | None = None, view: float = 80 / 128,
                also_loose: frozenset[int] | set[int] = frozenset()) -> RowPicture:
    """Row ``line`` of the written page as the library understands it.  ``picked``: the entry shown
    in black (the one whose ink is being corrected).  ``also_loose``: pieces shown as belonging to
    nothing (red) whatever their size and row - what was just cut off."""
    from tools.harvest_cli import band, font, tinted
    prep = _prep(place, page)
    try:
        entries = fixing.entries(place, page, line)
    except KeyError:  # a row the alignment has no line for (crossed out, not in the template): its ink is shown all the same
        entries = []
    junk = fixing.junk_of(place, page)
    owner = {b: e.index for e in entries for b in e.ids}
    mine = [c for c in prep.comps.values() if c.line == line and (c.area >= 40 or c.id in owner)]
    xs = [c.x0 for c in mine] + [prep.comps[b].x0 for b in owner if b in prep.comps]
    xe = [c.x1 for c in mine] + [prep.comps[b].x1 for b in owner if b in prep.comps]
    ua = (min(xs) / prep.ppc if xs else 0.0) + prep.u0 - 1.0
    ub = (max(xe) / prep.ppc if xe else 20.0) + prep.u0 + 1.0
    box = band(prep, line, ua, ub)
    x0, y0, x1, y1 = box
    # ALL the ink of the row is in the picture.  The band is as tall as a row of words or of
    # plain formulas (four cells); a system of three lines, a table are taller - their last
    # line was not in the picture and could not be clicked.
    tall = [c for c in mine if c.area >= 150 or c.id in owner] + [prep.comps[b] for b in owner if b in prep.comps]
    if tall:
        rim = int(0.4 * prep.ppc)
        y0 = max(min(y0, int(min(c.y0 for c in tall)) - rim), 0)
        y1 = min(max(y1, int(max(c.y1 for c in tall)) + rim), prep.amount.shape[0])
        box = (x0, y0, x1, y1)
    loose = sorted(c.id for c in mine if c.id not in owner and c.id not in junk and c.area >= 150)

    def colour(i: int):
        if i in owner:
            return PICKED if owner[i] == picked else COLOURS[owner[i] % len(COLOURS)]
        if i in junk:
            return JUNK
        return LOOSE if i in loose or i in also_loose else OTHER
    img = Image.fromarray(tinted(prep, box, colour))
    img = img.resize((max(1, int(img.width * view)), max(1, int(img.height * view))), Image.LANCZOS)
    # What each entry is, under its ink - and in lines, as the ink stands: a row with several
    # lines of writing (a system, a table, a fraction over a fraction) gets a line of names for
    # each (at most four), so that the names of its second line stand under those of the first.
    # In one line they were pushed out to the right end, under nothing.  A name that would
    # stand on another one goes a line down, or - on the last line - moves right.
    f = font(15)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    named = [e for e in entries if e.ids and all(b in prep.comps for b in e.ids)]
    middle = {e.index: sum(0.5 * (prep.comps[b].y0 + prep.comps[b].y1) for b in e.ids) / len(e.ids) for e in named}
    line_of, top, k = {}, None, -1
    for e in sorted(named, key=lambda e: middle[e.index]):  # (a line of writing: what lies within 0.9 cell below its highest ink)
        if top is None or middle[e.index] - top > 0.9 * prep.ppc:
            top, k = middle[e.index], min(k + 1, 3)
        line_of[e.index] = k
    names: list[tuple[int, int, str, int]] = []  # (line, x, text, entry)
    taken: list[list[tuple[int, int]]] = [[] for _ in range(k + 1)] or [[]]  # for every line of names: where names stand
    for e in named:
        cx = int((sum(prep.comps[b].cx for b in e.ids) / len(e.ids) - x0) * view)
        text = e.what or "?"
        tw = int(probe.textlength(text, font=f))
        tx = min(max(0, cx - tw // 2), max(img.width - tw, 0))
        free = lambda j, x: all(x + tw + 5 <= a or x >= b + 5 for a, b in taken[j])
        j = next((j for j in range(line_of[e.index], len(taken)) if free(j, tx)), None)
        if j is None and len(taken) < 4:
            taken.append([])
            j = len(taken) - 1
        if j is None:
            j = len(taken) - 1
            tx = max(b for _, b in taken[j]) + 6
        names.append((j, tx, text, e.index))
        taken[j].append((tx, tx + tw))
    foot = Image.new("RGB", (img.width, img.height + 30 + 20 * (len(taken) - 1)), "white")
    foot.paste(img, (0, 0))
    draw = ImageDraw.Draw(foot)
    for j, tx, text, index in names:
        draw.text((tx, img.height + 6 + 20 * j), text, fill=PICKED if index == picked else COLOURS[index % len(COLOURS)], font=f)
    return RowPicture(foot, box, view, prep.labels[y0:y1, x0:x1], entries, owner, loose, junk,
                      (prep.u0, prep.v0, prep.ppc))


def glyph_picture(g, scale: float = 1.0, pad: int = 10, mark: np.ndarray | None = None) -> Image.Image:
    """A glyph of the library: its ink in dark blue on white, the line it stands on in grey.
    ``mark`` (same shape as the glyph's picture): pixels shown in red (ink that is being erased)."""
    a = np.clip(np.asarray(g.a, np.float32) / 1.4, 0.0, 1.0)
    h, w = a.shape
    rgb = np.full((h + 2 * pad, w + 2 * pad, 3), 255.0, np.float32)
    base = int(g.oy) + pad
    if 0 <= base < rgb.shape[0]:
        rgb[base, :] = 205
    ink = np.array([30, 35, 110], np.float32)
    part = rgb[pad:pad + h, pad:pad + w]
    part[:] = part * (1 - a[..., None]) + ink * a[..., None]
    if mark is not None and mark.shape == a.shape:
        part[mark] = part[mark] * 0.35 + np.array([255, 40, 40], np.float32) * 0.65
    img = Image.fromarray(rgb.astype(np.uint8))
    if scale != 1.0:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                         Image.LANCZOS if scale < 1 else Image.NEAREST)
    return img


# ---- the letters of a written word ----------------------------------------------------------------

LETTER_MIN = 8  # pixels: no nearer than this may two cuts of a word lie (or a cut and the end of the word)


@dataclass
class LettersPicture:
    """A written word as it is taken apart at ``cuts``.

    A cut is a column of the word's UPRIGHT picture (its lean taken out, ``wordcut.upright``),
    counted from the left end of its ink - the unit of ``harvest/wordcuts.txt``.  In the word as
    it was written a cut is therefore a line that leans like the writing; ``line`` gives it,
    ``cut_at`` the cut whose line passes through a point."""

    image: Image.Image  # the word as written, every letter's ink in its colour
    scale: float  # picture pixels per pixel of the glyph
    pad: int  # white around the glyph (pixels of the glyph)
    chars: list[str]  # the letters (apostrophes are no letters)
    cuts: list[int]
    ok: bool  # can the word be taken apart at these cuts
    starved: list[int]  # letters the program will not reuse: they hold too little ink of their own
    tied: list[int]  # cuts (their index) at which the program does not take the word apart
    span: tuple[int, int]  # the two ends of the word's letters, in the unit of the cuts
    x0: int  # the left end of the ink in the upright picture
    oy: int  # the row of the line the word stands on
    rows: tuple[int, int]  # the rows a cut line spans: the band of the letters (not every loop and flag)
    slant: float

    def x_of(self, cut: float, y: float) -> float:
        """Picture x of a cut at picture row ``y``."""
        return (self.x0 + cut - self.slant * (y / self.scale - self.pad) + self.pad) * self.scale

    def line(self, cut: float) -> tuple[float, float, float, float]:
        """The cut as a line of the picture: x, y of its top and of its foot."""
        y0, y1 = (self.rows[0] + self.pad) * self.scale, (self.rows[1] + self.pad) * self.scale
        return self.x_of(cut, y0), y0, self.x_of(cut, y1), y1

    def cut_at(self, x: float, y: float) -> int:
        """The cut whose line passes through point (x, y) of the picture."""
        return int(round(x / self.scale - self.pad + self.slant * (y / self.scale - self.pad) - self.x0))

    def limits(self, k: int, cuts: list[int] | None = None) -> tuple[int, int]:
        """Between which values cut ``k`` may be moved: it stays between its neighbours."""
        cuts = self.cuts if cuts is None else cuts
        lo = (cuts[k - 1] if k > 0 else self.span[0]) + LETTER_MIN
        hi = (cuts[k + 1] if k + 1 < len(cuts) else self.span[1]) - LETTER_MIN
        return lo, max(lo, hi)

    def centre(self, k: int) -> float:
        """Picture x of the middle of letter ``k`` on the line the word stands on."""
        edges = [self.span[0]] + list(self.cuts) + [self.span[1]]
        if len(edges) != len(self.chars) + 1:  # (the word is not cut: the letters are spread evenly)
            edges = [self.span[0] + (self.span[1] - self.span[0]) * i / len(self.chars) for i in range(len(self.chars) + 1)]
        return self.x_of(0.5 * (edges[k] + edges[k + 1]), (self.oy + self.pad) * self.scale)


def proposed_cuts(g) -> list[int]:
    """Cuts for a written word that has none (it was not to be taken apart): from the usual widths
    of its letters and the thin places of its ink - a start for the user to move."""
    from .wordcut import prepare_word, width_cuts
    p = prepare_word(g)
    if p.n <= 1:
        return []
    cuts = [int(e - p.x0) for e in width_cuts(p)]
    if len(cuts) != p.n - 1 or any(b - a < LETTER_MIN for a, b in zip([p.b0 - p.x0] + cuts, cuts + [p.b1 - p.x0])):
        cuts = [int(round(p.b0 - p.x0 + (p.b1 - p.b0) * i / p.n)) for i in range(1, p.n)]
    return cuts


def letters_picture(g, cuts: list[int] | None = None, scale: float = 1.0, pad: int = 26) -> LettersPicture:
    """The written word ``g`` taken apart at ``cuts`` (default: the cuts it has in the library):
    which ink the renderer takes for which letter.  Nothing is changed; the renderer's own code
    (``wordsynth.Source``) is asked, on a copy of the glyph."""
    import copy

    import cv2

    from .wordcut import SLANT, XH, ink_span, prepare_word
    from .wordsynth import Source
    cuts = [int(c) for c in (g.cuts if cuts is None else cuts)]
    prep = prepare_word(g)
    chars = list(prep.chars)
    span = (int(prep.b0 - prep.x0), int(prep.b1 - prep.x0))
    a = np.asarray(g.a, np.float32)
    h, w = a.shape
    inked = np.where((a > 0.25).any(1))[0]
    rows = (int(inked.min()), int(inked.max())) if len(inked) else (0, h - 1)
    rows = (int(max(rows[0] - 10, g.oy - 1.75 * XH, -pad + 12)), int(min(rows[1] + 10, g.oy + 0.9 * XH, h + pad - 4)))
    lab = None
    starved: list[int] = []
    tied: list[int] = []
    if len(cuts) == len(chars) - 1 and all(b > c for c, b in zip([span[0]] + cuts, cuts + [span[1]])):
        g2 = copy.copy(g)
        g2.cuts = list(cuts)
        g2.meta = {k: v for k, v in (g.meta or {}).items() if k not in ("cuts", "fit", "starved")}
        try:
            src = Source(g2, 0)
            src.load()
            if src.ok:
                up_lab = src.labels()
                starved = [int(k) for k in src.starved()]
                tied = sorted(int(k) - 1 for k in src.tied)
                # from the upright picture back to the word as it was written
                back = np.float32([[1.0, SLANT, 0.0], [0.0, 1.0, 0.0]])
                lab = cv2.warpAffine(up_lab.astype(np.float32), back, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0).astype(np.int32)
        except Exception:  # noqa: BLE001  (cuts no word can be taken apart at: shown as "cannot")
            lab = None
    colour = np.full((h, w, 3), 110.0, np.float32)
    if lab is not None:
        for k in range(len(chars)):
            colour[lab == k] = COLOURS[k % len(COLOURS)]
        colour[lab < -1] = (120, 120, 120)  # an apostrophe
    strength = np.clip(a / 1.4, 0.0, 1.0)[..., None]
    rgb = np.full((h + 2 * pad, w + 2 * pad, 3), 255.0, np.float32)
    base = int(g.oy) + pad
    if 0 <= base < rgb.shape[0]:
        rgb[base, :] = 215
    part = rgb[pad:pad + h, pad:pad + w]
    part[:] = part * (1 - strength) + colour * strength
    img = Image.fromarray(rgb.astype(np.uint8))
    if scale != 1.0:
        img = img.resize((max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))), Image.LANCZOS)
    return LettersPicture(img, scale, pad, chars, cuts, lab is not None, starved, tied, span, int(prep.x0),
                          int(g.oy), rows, SLANT)


# ---- from a rendered page back to the glyph ------------------------------------------------------

@dataclass
class Hit:
    """One placed glyph under a point of a rendered page."""

    glyph: object
    box: tuple[float, float, float, float]  # where it stands on the page: u0, v0, u1, v1 (cells)
    src_line: int  # the line of the solution it was written for

    @property
    def area(self) -> float:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def glyph_box(line, ink, ppc: int) -> tuple[float, float, float, float]:
    """Where a placed glyph stands on its page, in cells (its picture, not counting the little
    it is moved and turned when it is drawn)."""
    g = ink.g
    h, w = g.a.shape
    u0 = line.u + (ink.x - g.ox * ink.sx) / ppc
    v0 = line.v + (ink.y - g.oy * ink.sy) / ppc + line.slope * ink.x / ppc
    return u0, v0, u0 + w * ink.sx / ppc, v0 + h * ink.sy / ppc


def inks_at(layout, u: float, v: float, ppc: int = 128, reach: float = 0.12) -> list[Hit]:
    """The glyphs of a page (``compose.PageLayout``) whose picture holds the point (u, v) - the
    smallest first (a letter before the bracket around it); a near miss counts (``reach`` cells)."""
    hits: list[Hit] = []
    for line in layout.lines:
        for ink in line.box.inks:
            if getattr(ink, "fixed", False) or ink.g.a is None:
                continue
            u0, v0, u1, v1 = glyph_box(line, ink, ppc)
            if u0 - reach <= u <= u1 + reach and v0 - reach <= v <= v1 + reach:
                hits.append(Hit(ink.g, (u0, v0, u1, v1), line.src_line))
    return sorted(hits, key=lambda h: h.area)


@dataclass
class Origin:
    """Where the ink of a placed glyph comes from, in words a user can act on."""

    title: str  # "the word «телевізорів»", "the symbol α"
    kind: str  # written | assembled | symbol | made (built by the program from strokes, or changed)
    origin: str  # the glyph's name in the library ("" when it is none of the library's)
    pieces: list[tuple[str, str, str, int, int]]  # assembled: (letters, written word, its name, from, to)
    note: str = ""


def origin_of(g) -> Origin:
    from .symbols import BY_LABEL
    meta = g.meta or {}
    if g.label == "word":
        units = meta.get("units") or []
        if units:
            from .wordcut import footprint
            pieces = []
            for text, origin, k0, k1 in units:
                chars = [text[i] for i in footprint(text)]
                pieces.append(("".join(chars[k0:k1]), text, origin, int(k0), int(k1)))
            return Origin(f"the word «{g.text}»", "assembled", "", pieces,
                          "put together from pieces of words you wrote")
        slip = f" ({meta['slip']})" if meta.get("slip") else ""
        return Origin(f"the word «{g.text}»{slip}", "written", g.origin or "", [], "written by you as a whole")
    s = BY_LABEL.get(g.label)
    name = (s.name if s is not None else g.label)
    if g.source == "synth" or not g.origin or "/" not in g.origin:
        return Origin(f"the symbol {name}", "made", "", [], "built by the program from your strokes (it is not one of your glyphs)")
    return Origin(f"the symbol {name}", "symbol", g.origin, [], "")


# ---- an assembled word once more, after the cuts of one of its pieces were moved -----------------

@dataclass
class Again:
    """An assembled word of a rendered page as the next render writes it (``word_again``)."""

    glyph: object | None  # None: the next render does not write it from these pieces
    note: str = ""  # ... and why, in words for the user


OTHER_PIECES = "the next render writes this word from other pieces."


def word_again(lib, word, cuts_of: dict[str, list[int]] | None = None,
               struck: dict[str, set[int]] | None = None) -> Again:
    """The assembled word ``word`` (a glyph of a rendered page) as a render with the same seed
    writes it once the written words named in ``cuts_of`` (name -> cuts; ``[-1]``: not taken
    apart at all) are cut there - what the window shows right after a cut was saved, so that
    nobody has to render the page to see one word.  ``struck``: name -> letters of that written
    word that are not reused any more.  ``lib``: the built library, loaded.

    The pieces stay the ones the word was written from (a cut moved in the window changes the
    ink, never the choice: ``wordsynth.as_seen``), and where the pen was lifted the letters
    stand as far apart as on the page (``wordsynth.again``).  Only where the renderer itself
    would refuse the word - a piece that lost a letter, two pieces on top of each other, a
    piece that may not be taken any more - there is no picture: it will look for another way,
    and which one nobody knows without rendering."""
    from . import wordsynth
    from .wordcut import footprint
    units = (word.meta or {}).get("units") or []

    def piece(text: str, k0: int, k1: int) -> str:
        chars = [text[i] for i in footprint(text)]
        return "".join(chars[int(k0):int(k1)])

    for text, origin, k0, k1 in units:
        if list((cuts_of or {}).get(origin) or []) == [-1]:
            return Again(None, f"«{text}» is not taken apart any more: {OTHER_PIECES}")
        gone = sorted(k for k in (struck or {}).get(origin, ()) if int(k0) <= k < int(k1))
        if gone:
            return Again(None, f"«{piece(text, k0, k1)}» of «{text}» holds a letter that is not reused any more: {OTHER_PIECES}")
    try:
        return Again(wordsynth.again(lib, word, cuts_of))
    except wordsynth.LostLetter as e:
        u = e.unit
        return Again(None, f"Cut like this, the piece «{''.join(u.src.chars[u.k0:u.k1])}» of «{u.src.text}» keeps too little "
                           f"ink of one of its letters, and no word is written with a letter missing: {OTHER_PIECES}")
    except wordsynth.Collision:
        return Again(None, f"Cut like this, two of the pieces come to lie on each other: {OTHER_PIECES}")
    except wordsynth.MissingMark:
        return Again(None, f"Cut like this, the apostrophe of the word finds no place: {OTHER_PIECES}")
    except KeyError:
        return Again(None, f"A piece of this word comes from a written word that is not taken apart any more: {OTHER_PIECES}")
