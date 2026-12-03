"""A written template page without a photo, for tests of what happens AFTER the photo was read:
the ink layer of a small page is drawn here and put into the cache of a library, and the page is
divided into rows and pieces by the real code (``harvest.prepare_again``).

The page (128 px per cell, 12 x 7 cells): a heading, then two rows of five "letters" each.  In
the first row the second and the third letter ran into each other (a thin bridge: ONE piece of
ink), and the fourth carries a dot on a thin neck (one piece too).  ``SPOTS`` names points of the
raster (x, y) inside these things."""
from __future__ import annotations

import json

import cv2
import numpy as np
from PIL import Image

from handwriter import making

PPC = 128
U0, V0 = 1.0, 2.0  # the page cell at the corner of the raster
SPOTS = {
    "А": (190, 448), "Б": (390, 448), "bridge": (485, 447), "В": (555, 448), "Г": (760, 448), "neck": (760, 405),
    "dot": (760, 385), "Д": (990, 448), "paper": (640, 300), "row2": (190, 704),
}


def make(place, page: str = "W2"):
    """Put the page into ``place`` (cache, photos.txt, an alignment that names every piece) and
    return it prepared."""
    h, w = 7 * PPC, 12 * PPC
    body = np.zeros((h, w), bool)
    body[160:224, 120:260] = True  # the heading
    for x0, x1 in ((150, 230), (330, 450), (520, 590), (720, 800), (950, 1030)):  # row 1
        body[413:483, x0:x1] = True
    body[444:450, 450:520] = True  # the second and the third letter ran into each other
    body[398:413, 757:763] = True  # a dot sitting on the fourth letter: its neck ...
    body[372:398, 742:778] = True  # ... and the dot
    for x0 in (150, 350, 550, 750, 950):  # row 2
        body[669:739, x0:x0 + 80] = True
    matte = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    colour = {"grid": [0.0, 1.0, 2.0], "dens": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.3], [1.0, 1.0, 0.6]]}
    place.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(place.cache / f"{page}.layer.npz", amount=(body * 1.2).astype(np.float16), matte=matte, body=body,
                        light=np.ones((h // 8 + 1, w // 8 + 1), np.float32),
                        meta=json.dumps(dict(colour=colour, u0=U0, v0=V0, ppc=PPC)))
    Image.new("RGB", (w // 4, h // 4), "white").save(place.cache / f"{page}.rect.jpg")
    making._write_photos(place, {**making.photos(place), page: f"{page}.jpg"})
    with making.working_on(place):
        from handwriter import harvest
        prep = harvest.prepare_again(page)
    at = {name: int(prep.labels[y, x]) for name, (x, y) in SPOTS.items()}
    rows = {k: sorted((c.x0, c.id) for c in prep.comps.values() if c.line == k) for k in (1, 2)}
    assert at["Б"] == at["В"] == at["bridge"] and at["Г"] == at["dot"] and at["paper"] == 0, at
    assert len(rows[1]) == 4 and len(rows[2]) == 5, rows
    (place.harvest / f"{page}.txt").write_text(
        f"# {page}\n"
        f"L1: А@{at['А']} Б@{at['Б']} В@- Г@{at['Г']} Ґ@- Д@{at['Д']}\n"
        "L2: " + " ".join(f"{name}@{i}" for name, (_, i) in zip("ЕЄЖЗИ", rows[2])) + "\n", encoding="utf-8")
    return prep


def cells(x: float, y: float) -> tuple[float, float]:
    """A point of the raster in cells of the page."""
    return U0 + x / PPC, V0 + y / PPC


def piece_at(place, page: str, spot: str) -> int:
    """The number of the piece of ink at a named point, as the page is divided now."""
    with making.working_on(place):
        from handwriter import harvest
        x, y = SPOTS[spot]
        return int(harvest.prepare(page).labels[y, x])
