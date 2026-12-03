"""Image loading/saving that is safe for phone photos and for Windows paths.

- EXIF orientation is applied on load (phone photos are stored rotated).
- Files are read/written through Pillow or through ``np.fromfile`` + ``cv2.imdecode`` so
  that non-ASCII paths work on Windows (``cv2.imread`` does not handle them).
- Colour is handled as float32 RGB in [0, 1]; ``srgb_to_linear`` / ``linear_to_srgb``
  convert between the encoded values and linear light.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Photo:
    """A decoded photo plus what is needed to re-encode it the way it came."""

    rgb: np.ndarray  # float32, HxWx3, sRGB-encoded values in [0, 1], EXIF orientation applied
    path: Path | None = None
    exif: bytes | None = None  # original EXIF blob (orientation still as in the file)
    icc: bytes | None = None
    orientation: int = 1  # EXIF orientation of the file on disk
    qtables: Any = None  # JPEG quantisation tables of the source, if it was a JPEG
    subsampling: int | None = None
    info: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def load_photo(path: str | Path) -> Photo:
    path = Path(path)
    with Image.open(path) as im:
        orientation = int(im.getexif().get(0x0112, 1) or 1)
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        qtables = getattr(im, "quantization", None)
        subsampling = None
        if im.format == "JPEG":
            try:
                from PIL import JpegImagePlugin

                subsampling = JpegImagePlugin.get_sampling(im)
            except Exception:  # noqa: BLE001
                subsampling = None
        info = {"format": im.format, "dpi": im.info.get("dpi")}
        upright = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(upright, dtype=np.float32) / 255.0
    return Photo(rgb=rgb, path=path, exif=exif, icc=icc, orientation=orientation,
                 qtables=qtables, subsampling=subsampling, info=info)


def save_png(path: str | Path, rgb: np.ndarray) -> None:
    """Save a float [0,1] or uint8 array (HxW or HxWx3) as PNG. For debug output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def save_jpeg(path: str | Path, rgb: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=quality)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, None)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)
