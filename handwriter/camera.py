"""The camera filter (experimental, on request): what the phone did to his real ink and has not
done to the ink the program adds.

A phone does not store what its sensor saw: it sharpens the picture and makes its colours a
little fuller.  The paper of a page photo has been through that; the ink the program lays on it
afterwards has not, and it comes from glyphs that were cut out, resampled and softened once
more.  Measured in the pixels of the photos (scratch ``pixmeasure.py``, ``q_pix.py``; the same
notebook, pen and phone: template pages W2, W3, W4 against rendered pages), real -> rendered:

* how steep the edge of a stroke is (density per px against the core): 0.43 -> 0.38;
* the foot of a stroke 2-3 px outside its edge: +0.04 -> +0.06 (rendered strokes end softer),
  and just beyond it the paper is a touch BRIGHTER beside real ink (-0.005) - the overshoot of
  the phone's sharpening;
* the darkest tenth of the stroke cores: 1.87 -> 1.63 (rendered ink is flatter: no deep darks),
  its fine grain 10.5 -> 8.3 levels, its texture at 2-8 px 0.21 -> 0.17;
* the colour of the cores, density of blue against red: 0.51 -> 0.56 (rendered ink is greyer).

No colour fringes (red against blue edges: under 0.05 px in both) and no wide glow were found, so
none is made.

The filter does to the added ink what a phone's processing does to a picture: the luminance of
what the ink changed is sharpened with an unsharp mask of about a pixel, its colour is made
fuller, and - because sharpening darkens thin strokes - the ink is laid on a little lighter
first.  Fitted until the numbers above came out as on the real pages.  Pixels that no ink comes
near stay bit for bit the photo.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

REF_PITCH = 87.0  # px per cell in the photos the numbers were fitted on (a page filling a 3000 x 4000 frame)
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass(frozen=True)
class CameraFilter:
    gain: float = 0.91  # density of the ink before the rest (the sharpening darkens the cores of thin strokes)
    sharpen: float = 0.48  # strength of the unsharp mask on the luminance
    radius: float = 1.2  # ... and its radius, px of a photo with REF_PITCH px per cell
    clarity: float = 0.04  # a second, wider mask (the faint brighter rim 4-9 px beside real strokes)
    clarity_radius: float = 6.0
    colour: float = 1.17  # how much fuller the colour of the ink is made

    @staticmethod
    def _scale(pitch: float) -> float:
        """Radii follow the size of the page in the photo - within limits: a phone sharpens at the
        scale of its pixels, however small the page is in the frame."""
        return float(np.clip(float(pitch) / REF_PITCH, 0.6, 2.5))

    def reach(self, pitch: float) -> int:
        """How far from ink a pixel may be changed (px of the photo)."""
        return int(np.ceil(3.0 * max(self.radius, self.clarity_radius if self.clarity else 0.0) * self._scale(pitch))) + 2

    def __call__(self, paper: np.ndarray, written: np.ndarray, pitch: float) -> np.ndarray:
        """``paper``: the photo, ``written``: the photo with the ink on it (both sRGB, float 0..1,
        the same shape); ``pitch``: px per cell.  Returns the filtered picture (sRGB, float)."""
        k = self._scale(pitch)
        d = written - paper  # what the ink changed
        y = d @ _LUMA
        ch = d - y[..., None]
        y2 = y + self.sharpen * (y - cv2.GaussianBlur(y, (0, 0), self.radius * k))
        if self.clarity:
            y2 += self.clarity * (y - cv2.GaussianBlur(y, (0, 0), self.clarity_radius * k))
        return np.clip(paper + y2[..., None] + self.colour * ch, 0.0, 1.0)
