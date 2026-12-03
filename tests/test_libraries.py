"""Libraries as folders (``handwriter/places.py``, ``handwriter/libraries.py``): which one is the
current one, making / renaming / putting away, and taking over the library of before 2026-12-02
from the project folder without changing a byte of it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from handwriter import libraries, places
from handwriter.places import Place


@pytest.fixture()
def home(tmp_path, monkeypatch):
    """An empty folder for libraries; no library is current."""
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    yield tmp_path
    places.use(None)


def old_layout(root: Path) -> dict[str, bytes]:
    """A project folder as it was: one library spread over it.  Returns what must arrive where."""
    files = {"library/index.json": b'{"ppc": 128}', "library/ink.npz": bytes(range(256)) * 40,
             "harvest/W1.txt": "L1: слово@1\n".encode(), "harvest/W1.comps.json": b"{}",
             "harvest/badletters.txt": b"W1/L1/0: 2\n", "harvest/hints/W1.txt": b"L1: x\n",
             "harvest/README.md": b"the format", "out/cache/W1.prep.npz": b"prep", "out/cache/W1.layer.npz": b"layer",
             "out/cache/W1.rect.jpg": b"jpg", "out/cache/page_0123_v6.pkl": b"a blank page",
             "template/photos.txt": b"W1: W1_2.jpg\n", "template/manifest.txt": b"== W1", "input/template/W1_2.jpg": b"photo"}
    for name, data in files.items():
        f = root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    moved = {"library/index.json": "library/index.json", "library/ink.npz": "library/ink.npz", "harvest/W1.txt": "harvest/W1.txt",
             "harvest/W1.comps.json": "harvest/W1.comps.json", "harvest/badletters.txt": "harvest/badletters.txt",
             "harvest/hints/W1.txt": "harvest/hints/W1.txt", "out/cache/W1.prep.npz": "cache/W1.prep.npz",
             "out/cache/W1.layer.npz": "cache/W1.layer.npz", "out/cache/W1.rect.jpg": "cache/W1.rect.jpg",
             "template/photos.txt": "photos.txt"}
    return {new: files[old] for old, new in moved.items()}


def test_the_current_library_is_the_one_chosen(home):
    assert places.everything() == [] and places.find("nobody") is None
    a, b = libraries.create("Anna"), libraries.create("Борис 2")
    assert [p.name for p in places.everything()] == ["Anna", "Борис 2"]
    assert a.harvest.is_dir() and a.cache.is_dir() and a.library.is_dir() and not a.built
    assert a.info()["template"] == libraries.TEMPLATE_VERSION
    assert places.current().name == "Anna"  # nothing chosen: the first
    seen = []
    places.when_changed(lambda: seen.append(places.current().name))
    try:
        places.use("Борис 2", remember=True)
        assert places.current().root == b.root and seen[-1] == "Борис 2"
        assert (home / "libraries" / places.ACTIVE).read_text(encoding="utf-8").strip() == "Борис 2"
        places.use(None)  # a new start: what was remembered
        assert places.current().name == "Борис 2"
        with pytest.raises(places.NoLibrary):
            places.use("nobody")
    finally:
        places._hooks.pop()
    for bad in ("", "  ", "a/b", "..", "x" * 41, ".hidden", "con:"):
        with pytest.raises(ValueError):
            places.valid_name(bad)
    with pytest.raises(ValueError):
        libraries.create("anna")  # the same name in other letters: one folder on Windows


def test_a_library_can_be_renamed_and_put_away_but_is_never_erased(home):
    a = libraries.create("Anna")
    (a.harvest / "exclude.txt").write_text("W1/L1/0\n", encoding="utf-8")
    places.use(a, remember=True)
    b = libraries.rename(a, "Anna K")
    assert b.name == "Anna K" and b.info()["name"] == "Anna K" and (b.harvest / "exclude.txt").exists()
    assert places.current().root == b.root and not a.root.exists()
    gone = libraries.put_away(b)
    assert gone.parent.name == libraries.TRASH and (gone / "harvest" / "exclude.txt").exists()
    assert places.everything() == [] and places.find() is None
    with pytest.raises(places.NoLibrary):
        places.current()


def test_the_old_library_is_taken_over_file_for_file(home):
    root = home / "project"
    want = old_layout(root)
    assert places.find() is None  # (the real project folder is not looked at: HANDWRITER_LIBRARIES is elsewhere)
    old = Place.legacy(root)
    assert old.library == root / "library" and old.cache == root / "out" / "cache"
    log: list[str] = []
    place = libraries.adopt_legacy("Author", root, log.append)
    got = {f.relative_to(place.root).as_posix(): f.read_bytes() for f in place.root.rglob("*") if f.is_file()}
    info = json.loads(got.pop("library.json"))
    sums = got.pop("CHECKSUMS.sha256").decode()
    assert got == want  # every file where it belongs, byte for byte, and nothing else
    assert len(sums.splitlines()) == len(want) and place.built
    assert info["reference"] is True and info["name"] == "Author"
    # what is not the library's stays: the description of the format, the analyses of blank pages, the template, the photos
    assert (root / "harvest" / "README.md").exists() and (root / "out" / "cache" / "page_0123_v6.pkl").exists()
    assert (root / "template" / "manifest.txt").exists() and not (root / "library").exists()
    assert not (root / "template" / "photos.txt").exists()
    # ... and the photos are found where they are
    assert (root / "input" / "template").resolve() in place.photo_dirs
    assert places.current().root == place.root
    with pytest.raises(ValueError):
        libraries.adopt_legacy("Author", root, log.append)


def test_a_move_that_goes_wrong_is_undone(home, monkeypatch):
    root = home / "project"
    old_layout(root)
    before = {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}
    calls = {"n": 0}
    real = libraries._sha

    def flaky(f):
        calls["n"] += 1
        return "0" * 64 if calls["n"] == 14 else real(f)  # one file reads differently after the move
    monkeypatch.setattr(libraries, "_sha", flaky)
    with pytest.raises(OSError):
        libraries.adopt_legacy("Author", root, lambda s: None)
    after = {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}
    assert after == before and places.everything() == []
