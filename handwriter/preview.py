"""Small helpers for looking at ink: amount -> picture on plain paper, contact sheets."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ink import InkColour
from .library import Glyph, Library

DEFAULT_COLOUR = InkColour(np.array([0.0, 1.0, 2.0], np.float32),
                           np.array([[0, 0, 0], [0.98, 1.02, 0.72], [1.95, 2.08, 1.42]], np.float32))


def lib_colour(lib: Library | None) -> InkColour:
    if lib is not None and lib.colour and lib.colour.get("mean"):
        return InkColour.from_json(lib.colour["mean"])
    return DEFAULT_COLOUR


def ink_to_rgb(amount: np.ndarray, colour: InkColour = DEFAULT_COLOUR, paper: float = 0.80) -> np.ndarray:
    """Ink amount on evenly lit white paper -> sRGB uint8."""
    d = colour(np.maximum(amount, -0.03))
    lin = paper * np.power(10.0, -d)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-6), 1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def thumb(g: Glyph, scale: float, colour: InkColour, pad: int = 3) -> tuple[Image.Image, int]:
    """(picture of the glyph, row of its baseline in the picture)."""
    img = Image.fromarray(ink_to_rgb(g.a, colour))
    w, h = img.size
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (nw + 2 * pad, nh + 2 * pad), tuple(int(v) for v in ink_to_rgb(np.zeros((1, 1)), colour)[0, 0]))
    out.paste(img, (pad, pad))
    return out, int(round(g.oy * scale)) + pad


def contact_sheets(groups: list[tuple[str, list[Glyph]]], colour: InkColour, scale: float = 0.42,
                   width: int = 2000, max_height: int = 1500, show_ids: bool = True) -> list[Image.Image]:
    """Rows of glyph pictures, one group after another, on a shared baseline per row."""
    bg = tuple(int(v) for v in ink_to_rgb(np.zeros((1, 1)), colour)[0, 0])
    f, fs = font(15), font(10)
    label_w = 150
    rows: list[Image.Image] = []
    for title, gs in groups:
        items = [thumb(g, scale, colour) for g in gs]
        i = 0
        first = True
        while i < len(items):
            x = label_w
            j = i
            while j < len(items) and x + items[j][0].width + 4 <= width:
                x += items[j][0].width + 4
                j += 1
            j = max(j, i + 1)
            asc = max(b for _, b in items[i:j])
            desc = max(im.height - b for im, b in items[i:j])
            row = Image.new("RGB", (width, asc + desc + (12 if show_ids else 2)), bg)
            d = ImageDraw.Draw(row)
            d.line([(label_w, asc), (width, asc)], fill=(205, 225, 240))
            if first:
                d.text((4, max(0, asc - 18)), title, fill=(160, 0, 0), font=f)
            x = label_w
            for (im, b), g in zip(items[i:j], gs[i:j]):
                row.paste(im, (x, asc - b))
                if show_ids:
                    d.text((x + 2, asc + desc), str(g.id), fill=(120, 120, 120), font=fs)
                x += im.width + 4
            rows.append(row)
            i = j
            first = False
    sheets: list[Image.Image] = []
    cur: list[Image.Image] = []
    hgt = 0
    for r in rows + [None]:
        if r is None or hgt + r.height > max_height:
            if cur:
                sheet = Image.new("RGB", (width, hgt), bg)
                y = 0
                for c in cur:
                    sheet.paste(c, (0, y))
                    y += c.height
                    ImageDraw.Draw(sheet).line([(0, y - 1), (width, y - 1)], fill=(232, 232, 232))
                sheets.append(sheet)
            cur, hgt = [], 0
        if r is not None:
            cur.append(r)
            hgt += r.height
    return sheets


def word_tile(g: Glyph, colour: InkColour, scale: float, title: str, sub: str = "") -> Image.Image:
    """A word as it will be written, with a title and a line of small print (what it was made of);
    red ticks mark the seams between its pieces."""
    img = Image.fromarray(ink_to_rgb(g.a, colour))
    img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    f, fs = font(15), font(11)
    w = max(img.width + 12, int(8.2 * len(title)) + 12, int(6.0 * len(sub)) + 12)
    out = Image.new("RGB", (w, img.height + 40), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((6, 1), title, fill=(0, 0, 120), font=f)
    out.paste(img, (6, 20))
    y = 20 + int(g.oy * scale)
    d.line([(0, y), (4, y)], fill=(200, 0, 0))
    for x in g.meta.get("seam_x", []):
        d.line([(6 + x * scale, 20), (6 + x * scale, 25)], fill=(230, 0, 0))
    if sub:
        d.text((6, 24 + img.height), sub, fill=(110, 110, 110), font=fs)
    return out


def pack_tiles(tiles: list[Image.Image], width: int = 1800, gap: tuple[int, int] = (16, 10)) -> Image.Image:
    """Tiles laid out in rows on one sheet."""
    x = y = row_h = 0
    places = []
    for t in tiles:
        if x and x + t.width > width:
            x, y, row_h = 0, y + row_h + gap[1], 0
        places.append((x, y))
        x += t.width + gap[0]
        row_h = max(row_h, t.height)
    sheet = Image.new("RGB", (max(width, max((t.width for t in tiles), default=10)), y + row_h + 4), (255, 255, 255))
    for t, p in zip(tiles, places):
        sheet.paste(t, p)
    return sheet
