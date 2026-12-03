"""Print basic facts about every input photo: size, EXIF, JPEG quantisation."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import ExifTags, Image

ROOT = Path(__file__).resolve().parents[2]


def describe(path: Path) -> None:
    with Image.open(path) as im:
        exif = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        try:
            sub = exif.get_ifd(ExifTags.IFD.Exif)
            tags.update({ExifTags.TAGS.get(k, k): v for k, v in sub.items()})
        except Exception:  # noqa: BLE001
            pass
        q = im.quantization
        # Rough JPEG quality estimate from the luminance table (IJG formula inverted).
        lum = q.get(0)
        qual = None
        if lum:
            base = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
            # zig-zag order differs between PIL versions; use sum ratio which is order independent
            ratio = sum(lum) / sum(base)
            s = ratio * 100
            qual = round((200 - s) / 2) if s <= 100 else round(5000 / s)
        keep = ["Make", "Model", "Orientation", "Software", "DateTime", "FocalLength",
                "FNumber", "ExposureTime", "ISOSpeedRatings", "FocalLengthIn35mmFilm",
                "ExifImageWidth", "ExifImageHeight", "LensModel", "DigitalZoomRatio"]
        short = {k: tags[k] for k in keep if k in tags}
        print(f"{path.name}: {im.size} mode={im.mode} subsampling={im.info.get('subsampling', '?')} "
              f"progressive={im.info.get('progressive', False)} q~{qual} dpi={im.info.get('dpi')}")
        print(f"    exif: {short if short else 'none'}  icc={'yes' if im.info.get('icc_profile') else 'no'}")
        try:
            from PIL import JpegImagePlugin
            print(f"    sampling: {JpegImagePlugin.get_sampling(im)}  lum_q[:8]={list(lum)[:8] if lum else None}")
        except Exception as e:  # noqa: BLE001
            print("    sampling: ?", e)


def main() -> None:
    for sub in ("samples", "blank", "template"):
        d = ROOT / "input" / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                describe(p)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
