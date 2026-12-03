"""Crop a region of an input photo (EXIF-oriented, full-resolution coordinates) for viewing.

usage: crop.py <image> <x0> <y0> <x1> <y1> [--scale S] [--out PATH] [--ticks N]

--ticks N draws a ruler every N source pixels along the top and left edges so that
positions can be read back off the picture.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "study"


def find(name: str) -> Path:
    p = Path(name)
    if p.exists():
        return p
    for sub in ("samples", "blank", "template"):
        for ext in ("", ".jpg", ".jpeg", ".png"):
            q = ROOT / "input" / sub / (name + ext)
            if q.exists():
                return q
    raise FileNotFoundError(name)


def load(name: str) -> Image.Image:
    im = Image.open(find(name))
    return ImageOps.exif_transpose(im).convert("RGB")


def crop(name: str, box: tuple[int, int, int, int], scale: float = 1.0, ticks: int = 0) -> Image.Image:
    im = load(name)
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im.width, x1), min(im.height, y1)
    c = im.crop((x0, y0, x1, y1))
    if scale != 1.0:
        c = c.resize((max(1, round(c.width * scale)), max(1, round(c.height * scale))),
                     Image.LANCZOS if scale < 1 else Image.BICUBIC)
    if ticks:
        pad = 26
        canvas = Image.new("RGB", (c.width + pad, c.height + pad), (255, 255, 255))
        canvas.paste(c, (pad, pad))
        d = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 13)
        except OSError:
            font = ImageFont.load_default()
        first = (x0 // ticks + (1 if x0 % ticks else 0)) * ticks
        for x in range(first, x1 + 1, ticks):
            px = pad + (x - x0) * scale
            d.line([(px, pad - 7), (px, pad)], fill=(255, 0, 0), width=1)
            d.text((px + 2, 1), str(x), fill=(200, 0, 0), font=font)
        first = (y0 // ticks + (1 if y0 % ticks else 0)) * ticks
        for y in range(first, y1 + 1, ticks):
            py = pad + (y - y0) * scale
            d.line([(pad - 7, py), (pad, py)], fill=(255, 0, 0), width=1)
            d.text((0, py + 1), str(y)[-4:], fill=(200, 0, 0), font=font)
        c = canvas
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("box", type=int, nargs=4)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ticks", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = crop(a.image, tuple(a.box), a.scale, a.ticks)
    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else OUT / f"{Path(a.image).stem}_{a.box[0]}_{a.box[1]}_{a.box[2]}_{a.box[3]}.png"
    c.save(out)
    print(out, c.size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
