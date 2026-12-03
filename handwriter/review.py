"""Pictures for looking at a library and correcting it - what the review pages of the window
show, made without the window.

    row_picture(place, page, line)     a row of a written template page: every piece of ink in the
                                       colour of the symbol it was given to, the symbol written
                                       beside it; ``RowPicture.blob_at`` says which piece of ink
                                       lies under a point of the picture
    glyph_picture(glyph)               one glyph of the built library, on its line
    inks_at(layout, u, v)              which glyphs of a rendered page stand at a point of it
    origin_of(glyph)                   where its ink comes from: the glyph of the library, or the
                                       written words an assembled word was pieced together from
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
    loose = sorted(c.id for c in mine if c.id not in owner and c.id not in junk and c.area >= 150)

    def colour(i: int):
        if i in owner:
            return PICKED if owner[i] == picked else COLOURS[owner[i] % len(COLOURS)]
        if i in junk:
            return JUNK
        return LOOSE if i in loose or i in also_loose else OTHER
    img = Image.fromarray(tinted(prep, box, colour))
    img = img.resize((max(1, int(img.width * view)), max(1, int(img.height * view))), Image.LANCZOS)
    foot = Image.new("RGB", (img.width, img.height + 30), "white")
    foot.paste(img, (0, 0))
    draw = ImageDraw.Draw(foot)
    f = font(15)
    last = -10
    for e in entries:  # what each entry is, under its ink
        if not e.ids or not all(b in prep.comps for b in e.ids):
            continue
        cx = int((sum(prep.comps[b].cx for b in e.ids) / len(e.ids) - x0) * view)
        text = e.what or "?"
        tw = int(draw.textlength(text, font=f))
        tx = max(last + 6, min(max(0, cx - tw // 2), foot.width - tw))
        draw.text((tx, img.height + 6), text, fill=PICKED if e.index == picked else COLOURS[e.index % len(COLOURS)], font=f)
        last = tx + tw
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
