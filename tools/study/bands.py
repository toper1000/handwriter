"""Cut every sample page into overlapping horizontal bands with rulers, for reading/transcription."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop import OUT, crop, load  # noqa: E402


def main() -> None:
    names = sys.argv[1:] or [f"sample-{i}" for i in range(1, 9)]
    n_bands = 4
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        im = load(name)
        w, h = im.size
        band = h / n_bands
        overlap = 90
        for i in range(n_bands):
            y0 = int(max(0, i * band - overlap))
            y1 = int(min(h, (i + 1) * band + overlap))
            scale = 1640 / w
            c = crop(name, (0, y0, w, y1), scale=scale, ticks=200)
            out = OUT / f"band_{name}_{i + 1}.png"
            c.save(out)
            print(out, c.size)


if __name__ == "__main__":
    main()
