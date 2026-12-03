"""Hygiene of the text files of the repository."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "out", "library", "libraries", "backup", "__pycache__", ".pytest_cache"}
CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def text_files():
    for p in ROOT.rglob("*"):
        if p.suffix in (".py", ".md", ".txt") and p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP):
            yield p


def test_text_files_hold_no_control_characters():
    """A path written with backslashes inside a string of a helper script turns into a backspace or a
    carriage return in the file it writes (``out\\before`` -> ``out`` + BS + ``efore``); it has
    happened to the documents twice.  Files are UTF-8 without BOM, with LF line ends."""
    bad = []
    for p in text_files():
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bad.append(f"{p.relative_to(ROOT)}: starts with a BOM")
        if b"\r" in raw:
            bad.append(f"{p.relative_to(ROOT)}: carriage return")
        for n, line in enumerate(raw.decode("utf-8").split("\n"), 1):
            if CONTROL.search(line):
                bad.append(f"{p.relative_to(ROOT)}:{n}: control character")
            if "\t" in line and p.suffix == ".md":
                bad.append(f"{p.relative_to(ROOT)}:{n}: tab")
    assert not bad, bad[:20]
