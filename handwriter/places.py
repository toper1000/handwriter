"""Where a library lives.

A library is everything that was made from one person's handwriting, in ONE folder:

    libraries/<name>/
        library.json     its name, when it was made, which template it was written to
        photos.txt       which photo is which written page
        photos/          the photos themselves (copies of what was given to the window)
        harvest/         what is written where on the pages (<page>.txt, <page>.comps.json) and
                         every correction: cuts.txt, wordcuts.txt, badletters.txt, exclude.txt ...
        cache/           the prepared pages (ink, blobs): the numbers in harvest/ refer to them
        library/         the built library the renderer loads: index.json, ink.npz
        work/            sheets made while a page is analysed (may be deleted)

Nothing in the program builds a path to any of these by itself: it asks ``current()``.  Which
library is the current one: what ``use()`` was told in this process; else the environment
variable ``HANDWRITER_LIBRARY`` (a name or a folder); else ``libraries/active.txt`` (what the
window chose last); else the only library there is.

Until 2026-12-02 there was one library and it lay in the project folder itself (``library/``,
``harvest/``, ``out/cache/``, ``template/photos.txt``, photos in ``input/``): ``Place.legacy``
describes that layout, ``adopt_legacy`` moves it into ``libraries/`` (nothing is rewritten: the
files are moved, and checked by their checksums).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ROOT / "libraries"
ACTIVE = "active.txt"
INFO = "library.json"


class NoLibrary(Exception):
    """There is no library yet (or not the one asked for)."""


@dataclass(frozen=True)
class Place:
    name: str
    root: Path  # the folder of the library
    library: Path  # the built library: index.json, ink.npz
    harvest: Path  # alignment and corrections
    cache: Path  # prepared pages
    photos_txt: Path  # <page>: <photo file>
    photo_dirs: tuple[Path, ...]  # where its photos are looked for, in this order
    work: Path  # sheets made while analysing

    @staticmethod
    def at(folder: Path | str) -> "Place":
        """The library in ``folder`` (the layout of ``libraries/<name>/``)."""
        root = Path(folder)
        dirs = [root / "photos"]
        info = root / INFO
        if info.exists():
            try:
                for extra in json.loads(info.read_text(encoding="utf-8")).get("photo_dirs", []):
                    p = Path(extra)
                    dirs.append(p if p.is_absolute() else (root / p).resolve())
            except (OSError, ValueError):
                pass
        return Place(root.name, root, root / "library", root / "harvest", root / "cache", root / "photos.txt",
                     tuple(dirs), root / "work")

    @staticmethod
    def legacy(root: Path | str = ROOT) -> "Place":
        """The one library of before 2026-12-02, spread over the project folder."""
        root = Path(root)
        return Place("(project folder)", root, root / "library", root / "harvest", root / "out" / "cache",
                     root / "template" / "photos.txt",
                     (root / "input" / "template", root / "input" / "samples", root / "input" / "blank"),
                     root / "out" / "harvest")

    @property
    def built(self) -> bool:
        return (self.library / "index.json").exists() and (self.library / "ink.npz").exists()

    def info(self) -> dict:
        f = self.root / INFO
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            return {}


_current: Place | None = None
_hooks: list[Callable[[], None]] = []


def libraries_dir() -> Path:
    """The folder the libraries are kept in (``HANDWRITER_LIBRARIES`` moves it: tests, a shared disk)."""
    return Path(os.environ["HANDWRITER_LIBRARIES"]) if os.environ.get("HANDWRITER_LIBRARIES") else LIBRARIES


def valid_name(name: str) -> str:
    """A name a folder can have on any system: letters (any script), digits, space, - and _."""
    name = re.sub(r"\s+", " ", name or "").strip()
    if not name or not re.fullmatch(r"[\w][\w \-]{0,39}", name) or name.strip(". ") != name:
        raise ValueError("a library name is 1 to 40 letters, digits, spaces, - or _ (and begins with a letter or digit)")
    return name


def everything() -> list[Place]:
    """All libraries, by name (a folder is a library once it has its ``library.json``)."""
    d = libraries_dir()
    if not d.exists():
        return []
    return sorted((Place.at(p) for p in d.iterdir() if p.is_dir() and (p / INFO).exists()), key=lambda q: q.name.lower())


def find(name: str | Path | None = None) -> Place | None:
    """The library called ``name`` (or lying in that folder); without a name: the current one.  None if there is none."""
    if name:
        p = Path(name)
        if p.is_dir() and ((p / INFO).exists() or (p / "library").is_dir()):
            return Place.at(p)
        for q in everything():
            if q.name == str(name):
                return q
        return None
    if _current is not None:
        return _current
    env = os.environ.get("HANDWRITER_LIBRARY")
    if env:
        return find(env)
    places = everything()
    active = libraries_dir() / ACTIVE
    if active.exists():
        try:
            want = active.read_text(encoding="utf-8-sig").strip()
        except OSError:
            want = ""
        for q in places:
            if q.name == want:
                return q
    if places:
        return places[0]
    if os.environ.get("HANDWRITER_LIBRARIES"):
        return None  # (libraries are kept elsewhere: the project folder is not looked at)
    old = Place.legacy()  # nothing in libraries/ yet: the one library of before 2026-12-02, if it is still there
    return old if (old.library / "index.json").exists() or old.harvest.is_dir() and any(old.harvest.glob("*.txt")) else None


def current() -> Place:
    """The library everything works on.  Raises ``NoLibrary`` when there is none yet."""
    p = find()
    if p is None:
        raise NoLibrary("there is no library yet: create one in the window (Library > New library...)")
    return p


def when_changed(hook: Callable[[], None]) -> None:
    """Call ``hook`` whenever another library becomes the current one (modules that keep something
    of a library in memory forget it then)."""
    _hooks.append(hook)


def use(which: Place | str | Path | None, remember: bool = False) -> Place | None:
    """Make ``which`` the current library of this process (None: back to the default choice).
    ``remember``: also for the next start (``libraries/active.txt``)."""
    global _current
    place = which if isinstance(which, Place) or which is None else find(which)
    if which is not None and place is None:
        raise NoLibrary(f"no library called {which!r}")
    _current = place
    if remember and place is not None and place.root.parent == libraries_dir():
        libraries_dir().mkdir(parents=True, exist_ok=True)
        (libraries_dir() / ACTIVE).write_text(place.name + "\n", encoding="utf-8", newline="\n")
    for hook in _hooks:
        hook()
    return place
