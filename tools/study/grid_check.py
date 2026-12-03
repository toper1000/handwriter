"""Run grid detection on photos and write overlays + numbers for inspection."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handwriter.grid import detect_grid, draw_grid  # noqa: E402
from handwriter.imageio import list_images, load_photo, save_jpeg  # noqa: E402

OUT = ROOT / "out" / "study"


def main() -> None:
    names = sys.argv[1:]
    paths = list_images(ROOT / "input" / "samples") + list_images(ROOT / "input" / "blank")
    if names:
        paths = [p for p in paths if p.stem in names]
    for p in paths:
        t = time.time()
        photo = load_photo(p)
        try:
            dbg: dict = {}
            g = detect_grid(photo.rgb, dbg)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"{p.stem}: FAILED {e!r}")
            continue
        u0, v0, u1, v1 = g.extent()
        print(f"{p.stem}: size={photo.size} pitch(px) x={g.pitch_px[0]:.1f} y={g.pitch_px[1]:.1f} "
              f"extent u {u0:.1f}..{u1:.1f} ({u1 - u0:.1f} cells) v {v0:.1f}..{v1:.1f} ({v1 - v0:.1f} cells); "
              f"residual rms u={g.rms_px[0]:.2f}px v={g.rms_px[1]:.2f}px; support={g.support.mean():.2f} "
              f"({time.time() - t:.1f}s)")
        ov = draw_grid(photo.rgb, g)
        scale = 1600 / max(ov.shape[:2])
        small = cv2.resize(ov, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        save_jpeg(OUT / f"grid_{p.stem}.jpg", small, quality=88)
        h, w = ov.shape[:2]
        save_jpeg(OUT / f"grid_{p.stem}_mid.jpg", ov[h // 2 - 350: h // 2 + 350, w // 2 - 600: w // 2 + 600], 92)
        save_jpeg(OUT / f"grid_{p.stem}_tl.jpg", ov[0:700, 0:1200], 92)
        save_jpeg(OUT / f"grid_{p.stem}_br.jpg", ov[h - 700:h, w - 1200:w], 92)


if __name__ == "__main__":
    main()
