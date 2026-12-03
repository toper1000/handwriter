"""The library the library-dependent tests were written against.

Many tests check what the program does with real handwriting: they name words and pages of the
author's own library.  They run when the current library says in its ``library.json`` that it is
that one (``"reference": true``, or the layout of before 2026-12-02 in the project folder);
with no library, or with someone else's, they are skipped - they would say nothing about it."""
from __future__ import annotations

from pathlib import Path

import pytest

from handwriter import places


def folder() -> Path:
    """The folder with index.json and ink.npz of the reference library, or skip the test."""
    place = places.find()
    if place is None or not place.built:
        pytest.skip("no glyph library built")
    if place.root.parent == places.libraries_dir() and not place.info().get("reference"):
        pytest.skip("the current library is not the one these tests were written against")
    return place.library
