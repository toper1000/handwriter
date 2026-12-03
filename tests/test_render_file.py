"""The file a render is saved as: what other programs show of it."""
from __future__ import annotations

import io
import struct

import numpy as np
from PIL import Image

from handwriter.render import exif_with_thumbnail


def jpeg(colour: tuple[int, int, int], size: tuple[int, int] = (160, 120)) -> bytes:
    """A small picture of a sheet of paper of that colour (with the grain a photo has)."""
    grain = np.random.default_rng(1).normal(0, 6, (size[1], size[0], 3))
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.array(colour) + grain, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def exif_block(thumb: bytes, tail: bytes = b"") -> bytes:
    """A minimal EXIF block as a phone writes it: IFD0 (orientation), IFD1 with a small picture."""
    ifd0 = struct.pack("<H", 1) + struct.pack("<HHII", 0x0112, 3, 1, 6)
    ifd1_at = 8 + len(ifd0) + 4
    data_at = ifd1_at + 2 + 3 * 12 + 4
    ifd1 = struct.pack("<H", 3) + struct.pack("<HHII", 0x0103, 3, 1, 6) \
        + struct.pack("<HHII", 0x0201, 4, 1, data_at) + struct.pack("<HHII", 0x0202, 4, 1, len(thumb)) \
        + struct.pack("<I", 0)
    return b"Exif\x00\x00" + b"II*\x00" + struct.pack("<I", 8) + ifd0 + struct.pack("<I", ifd1_at) + ifd1 + thumb + tail


def small_picture(exif: bytes) -> Image.Image:
    t = exif[6:]
    ifd0 = struct.unpack("<I", t[4:8])[0]
    n0 = struct.unpack("<H", t[ifd0:ifd0 + 2])[0]
    ifd1 = struct.unpack("<I", t[ifd0 + 2 + 12 * n0:ifd0 + 6 + 12 * n0])[0]
    assert ifd1, "the block has no small picture"
    tags = {}
    for j in range(struct.unpack("<H", t[ifd1:ifd1 + 2])[0]):
        tag, typ, cnt, val = struct.unpack("<HHII", t[ifd1 + 2 + 12 * j:ifd1 + 14 + 12 * j])
        tags[tag] = val
    im = Image.open(io.BytesIO(t[tags[0x0201]:tags[0x0201] + tags[0x0202]]))
    im.load()
    return im


def test_the_small_picture_inside_the_file_shows_the_rendered_page():
    """File managers and phone galleries show the picture embedded in the EXIF block.  Copied
    from the photo of the empty page it showed an empty page (2026-11-29: "there is no text on
    them, they are blank")."""
    page = Image.new("RGB", (800, 600), (200, 30, 30))  # "the rendered page": red
    for tail in (b"", b"MAKERNOTE-AFTER-THE-PICTURE"):
        old = exif_block(jpeg((240, 240, 240)), tail)
        new = exif_with_thumbnail(old, page)
        small = small_picture(new)
        assert small.size == (160, 120)
        r, g, b = np.asarray(small.convert("RGB")).reshape(-1, 3).mean(0)
        assert r > 150 and g < 90 and b < 90, (r, g, b)
        assert len(new) < 65500
        if tail:
            assert new.endswith(tail)  # what stands behind the picture is where it was
        buf = io.BytesIO()
        page.save(buf, "JPEG", exif=new)  # ... and the block is still one a JPEG can carry
        again = Image.open(io.BytesIO(buf.getvalue()))
        assert again.getexif().get(0x0112) == 6


def test_a_block_without_a_small_picture_stays_as_it_is():
    plain = b"Exif\x00\x00" + b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", 1) \
        + struct.pack("<HHII", 0x0112, 3, 1, 1) + struct.pack("<I", 0)
    assert exif_with_thumbnail(plain, Image.new("RGB", (40, 30))) == plain


def test_a_block_that_cannot_be_read_never_stops_a_render():
    page = Image.new("RGB", (40, 30))
    for junk in (b"", b"Exif\x00\x00", b"Exif\x00\x00II*\x00\xff\xff\xff\xff", b"not an exif block at all"):
        assert isinstance(exif_with_thumbnail(junk, page), bytes)
    # the directory of the small picture points at nothing: the picture is cut off, never left stale
    broken = bytearray(exif_block(jpeg((240, 240, 240))))
    broken[-40:] = b"\x00" * 40
    cut = exif_with_thumbnail(bytes(broken[:len(broken) - 2000] if len(broken) > 2600 else broken[:60]), page)
    assert isinstance(cut, bytes)
