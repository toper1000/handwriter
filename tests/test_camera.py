"""The camera filter (``handwriter/camera.py``, experimental): off unless asked for; on, the ink is
sharper, deeper and fuller in colour, what is written is the same, and pixels no ink comes near
are the photo."""
from __future__ import annotations

import inspect

import cv2
import numpy as np
import pytest

from handwriter import pipeline
from handwriter.camera import REF_PITCH, CameraFilter
from handwriter.ink import PPC, InkColour, PageRaster
from handwriter.render import composite

from test_showthrough import LONG, L, R, Rendering, flat_grid

BLUE = InkColour(np.array([0.0, 1.0, 2.0], np.float32), np.array([[0, 0, 0], [1.0, 0.95, 0.55], [2.0, 1.9, 1.1]], np.float32))


PITCH = REF_PITCH  # px per cell, as in his photos


def page(seed: int = 0):
    """A grey photo with grain, square on (8 x 6 cells), and a canvas with one horizontal stroke on it:
    at v = 3 from u = 1.5 to 6.5, as wide as one of his strokes (5.6 px of the photo)."""
    h, w = int(6 * PITCH), int(8 * PITCH)
    photo = np.clip(np.random.default_rng(seed).normal(200, 3, (h, w, 3)), 0, 255).astype(np.uint8)
    canvas = PageRaster(np.zeros((6 * PPC, 8 * PPC), np.float32), 0.0, 0.0, PPC)
    canvas.data[int(2.968 * PPC):int(3.032 * PPC), int(1.5 * PPC):int(6.5 * PPC)] = 1.3
    return photo, flat_grid(w, h, PITCH), canvas


def test_the_filter_is_off_unless_asked_for(monkeypatch, tmp_path):
    from handwriter import cli, gui
    assert inspect.signature(pipeline.render).parameters["camera_filter"].default is False
    assert inspect.signature(gui.Session.render).parameters["camera_filter"].default is False
    assert inspect.signature(composite).parameters["camera"].default is None
    off = Rendering(monkeypatch, [L, R] * 6)
    res_off = off.run(LONG, tmp_path)
    assert all("camera" not in call for call in off.laid) and not res_off.filtered  # off: the call of before
    on = Rendering(monkeypatch, [L, R] * 6)
    res_on = on.run(LONG, tmp_path, camera_filter=True)
    assert all(isinstance(call.get("camera"), CameraFilter) for call in on.laid)
    assert len(on.drawn) == len(off.drawn) and all(np.array_equal(a, b) for a, b in zip(off.drawn, on.drawn))
    assert all(np.array_equal(a["ink"], b["ink"]) for a, b in zip(off.laid, on.laid))  # what is written is the same
    assert "camera filter" in res_on.filtered and res_on.filtered in res_on.summary()
    both = Rendering(monkeypatch, [L, R] * 6)
    both.run(LONG, tmp_path, camera_filter=True, show_through=True)
    assert all("camera" in call for call in both.laid) and any("under" in call for call in both.laid)
    with pytest.raises(SystemExit):
        cli.main(["render", "x.txt", "--page", "p.jpg", "--filter", "strong"])


def test_filtered_ink_is_sharper_deeper_and_fuller_and_the_paper_is_left_alone():
    photo, grid, canvas = page()
    plain = composite(photo, grid, canvas, BLUE)
    assert np.array_equal(plain, composite(photo, grid, canvas, BLUE, camera=None))
    cam = CameraFilter()
    out = composite(photo, grid, canvas, BLUE, camera=cam)
    assert out.shape == plain.shape and out.dtype == np.uint8
    y0, xa, xb = int(3 * PITCH), int(2.0 * PITCH), int(6.0 * PITCH)  # the stroke lies at y0, from 1.5 to 6.5 cells
    row = lambda im, c: im[y0 - 20:y0 + 20, xa:xb, c].astype(float).mean(1)  # a cut across the stroke
    # deeper in the core, steeper at the edge
    assert row(out, 1).min() < row(plain, 1).min() - 2.0
    assert np.abs(np.diff(row(out, 1))).max() > 1.1 * np.abs(np.diff(row(plain, 1))).max()
    # fuller in colour: blue against red in the core
    core = lambda im: im[y0 - 1:y0 + 1, xa:xb].astype(float).mean((0, 1))
    assert (core(out)[2] - core(out)[0]) > 1.08 * (core(plain)[2] - core(plain)[0])
    # beside the stroke the paper is a touch brighter (the overshoot of a sharpening) - a touch
    beside = lambda im: im[y0 - 9:y0 - 6, xa:xb].astype(float).mean()
    assert 0.0 < beside(out) - beside(plain) < 6.0
    # ... and where no ink comes near, the photo, bit for bit
    far = np.ones(plain.shape[:2], bool)
    r = cam.reach(PITCH)
    far[y0 - 6 - r:y0 + 6 + r, int(1.5 * PITCH) - 4 - r:int(6.5 * PITCH) + 4 + r] = False
    assert np.array_equal(out[far], photo[far]) and (out[~far] != photo[~far]).any()
    # an empty page: the photo
    empty = PageRaster(np.zeros_like(canvas.data), 0.0, 0.0, PPC)
    assert np.array_equal(composite(photo, grid, empty, BLUE, camera=cam), photo)


def test_the_filter_itself():
    cam = CameraFilter()
    rng = np.random.default_rng(1)
    paper = np.clip(rng.normal(0.78, 0.01, (120, 160, 3)), 0, 1).astype(np.float32)
    assert np.allclose(cam(paper, paper, REF_PITCH), paper, atol=1e-6)  # nothing written: nothing done
    written = paper.copy()
    written[58:63, 20:140] *= np.array([0.25, 0.27, 0.48], np.float32)  # a blue stroke
    out = cam(paper, written, REF_PITCH)
    assert out.min() >= 0.0 and out.max() <= 1.0
    lum = lambda im: im @ np.array([0.299, 0.587, 0.114], np.float32)
    assert lum(out)[60, 30:130].mean() < lum(written)[60, 30:130].mean()  # the core darker
    assert np.allclose(out[:40], paper[:40], atol=1e-4) and np.allclose(out[85:], paper[85:], atol=1e-4)  # far paper untouched
    assert cam.reach(REF_PITCH) >= 3 * cam.clarity_radius and cam.reach(2 * REF_PITCH) > cam.reach(REF_PITCH)
    assert cam.reach(5.0) == cam.reach(0.6 * REF_PITCH)  # a page small in the frame: still sharpened at the scale of pixels
    # a larger photo of the same page: the same filter, twice as wide
    big = lambda im: cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    out2 = cam(big(paper), big(written), 2 * REF_PITCH)
    assert abs(float(lum(out2)[120, 60:260].mean()) - float(lum(out)[60, 30:130].mean())) < 0.01
    strong = CameraFilter(sharpen=1.0)
    assert lum(strong(paper, written, REF_PITCH))[60, 30:130].mean() < lum(out)[60, 30:130].mean()
