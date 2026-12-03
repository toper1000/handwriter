"""Libraries as things one has several of: make one, list them, choose one, rename, put away -
and take over the one library of before 2026-12-02 from the project folder.

Nothing here touches what a library CONTAINS (that is ``harvest`` / ``build`` / the window's
review); this module only knows the folders of ``handwriter.places``.  Nothing is ever erased:
"delete" moves a library into ``libraries/.trash/``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from . import places
from .places import INFO, Place

TEMPLATE_VERSION = 1  # which template (template/manifest.txt) a library was written to
TRASH = ".trash"


def _write_info(root: Path, info: dict) -> None:
    (root / INFO).write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def create(name: str) -> Place:
    """A new, empty library called ``name``."""
    name = places.valid_name(name)
    root = places.libraries_dir() / name
    if root.exists() or any(p.name.lower() == name.lower() for p in places.everything()):
        raise ValueError(f"there is a library called {name!r} already")
    for sub in ("photos", "harvest", "cache", "library"):
        (root / sub).mkdir(parents=True)
    (root / "photos.txt").write_text("# <page>: <photo in photos/>\n", encoding="utf-8", newline="\n")
    _write_info(root, {"name": name, "created": time.strftime("%Y-%m-%d"), "template": TEMPLATE_VERSION})
    return Place.at(root)


def rename(place: Place, new: str) -> Place:
    new = places.valid_name(new)
    target = place.root.parent / new
    if target.exists():
        raise ValueError(f"there is a library called {new!r} already")
    was_current = places.find() is not None and places.find().root == place.root
    place.root.rename(target)
    info = Place.at(target).info()
    info["name"] = new
    _write_info(target, info)
    if was_current:
        places.use(Place.at(target), remember=True)
    return Place.at(target)


def put_away(place: Place) -> Path:
    """"Delete": the library is moved to ``libraries/.trash/<name> <time>`` - never erased."""
    trash = place.root.parent / TRASH
    trash.mkdir(exist_ok=True)
    target = trash / f"{place.name} {time.strftime('%Y-%m-%d %H%M%S')}"
    was_current = places.find() is not None and places.find().root == place.root
    place.root.rename(target)
    if was_current:
        places.use(None)
    return target


def summary(place: Place) -> dict:
    """What the window shows of a library without loading it: glyphs, words, pages, when built."""
    out = {"name": place.name, "built": place.built, "glyphs": 0, "words": 0, "pages": [], "when": ""}
    idx = place.library / "index.json"
    if idx.exists():
        try:
            data = json.loads(idx.read_text(encoding="utf-8"))
            glyphs = data.get("glyphs", [])
            out["glyphs"] = len(glyphs)
            out["words"] = sum(1 for g in glyphs if g.get("label") == "word")
            out["pages"] = sorted({str(g.get("origin", "")).split("/")[0] for g in glyphs if g.get("origin")})
            out["when"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(idx.stat().st_mtime))
        except (OSError, ValueError):
            out["built"] = False
    return out


# ---- the library of before 2026-12-02 ------------------------------------------------------------

def _sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(p: Path) -> list[Path]:
    return [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())


def legacy_moves(root: Path, target: Path) -> list[tuple[Path, Path]]:
    """What ``adopt_legacy`` moves where: the built library, everything of ``harvest/`` but its
    README, the prepared pages of ``out/cache`` (not the analyses of blank pages, ``page_*.pkl``:
    those belong to the photos one writes on), and ``template/photos.txt``."""
    old = Place.legacy(root)
    moves: list[tuple[Path, Path]] = []
    if old.library.is_dir():
        moves.append((old.library, target / "library"))
    if old.harvest.is_dir():
        for p in sorted(old.harvest.iterdir()):
            if p.name != "README.md":  # (the description of the file format: it stays with the program)
                moves.append((p, target / "harvest" / p.name))
    if old.cache.is_dir():
        for p in sorted(old.cache.iterdir()):
            if p.is_file() and not p.name.startswith("page_") and p.suffix in (".npz", ".jpg"):
                moves.append((p, target / "cache" / p.name))
    if old.photos_txt.exists():
        moves.append((old.photos_txt, target / "photos.txt"))
    return moves


def adopt_legacy(name: str, root: Path | str = places.ROOT, log: Callable[[str], None] = print) -> Place:
    """Take over the one library that lay spread over the project folder: its files are MOVED
    into ``libraries/<name>/`` - not copied, not rewritten - and every one is checked by its
    checksum afterwards.  If anything goes wrong, what was moved is moved back.  The photos stay
    where they are (``input/``); ``library.json`` says where."""
    root = Path(root)
    name = places.valid_name(name)
    target = places.libraries_dir() / name
    if target.exists():
        raise ValueError(f"{target} exists already")
    moves = legacy_moves(root, target)
    if not any(src.name == "library" for src, _ in moves):
        raise places.NoLibrary(f"no library/ in {root}")
    before: dict[str, str] = {}
    for src, dst in moves:
        for f in _files(src):
            rel = (dst / f.relative_to(src)).relative_to(target).as_posix() if src.is_dir() else dst.relative_to(target).as_posix()
            before[rel] = _sha(f)
    log(f"{len(before)} files to move into {target}")
    done: list[tuple[Path, Path]] = []
    try:
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            done.append((src, dst))
        after = {f.relative_to(target).as_posix(): _sha(f) for f in _files(target)}
        if after != before:
            wrong = sorted(set(before) ^ set(after)) + sorted(k for k in before if k in after and before[k] != after[k])
            raise OSError(f"after the move {len(wrong)} files are not what they were: {wrong[:5]}")
    except Exception:
        for src, dst in reversed(done):  # put everything back where it was
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
        if target.exists() and not any(target.rglob("*.*")):
            shutil.rmtree(target, ignore_errors=True)
        raise
    old = Place.legacy(root)
    info = {"name": name, "created": time.strftime("%Y-%m-%d"), "template": TEMPLATE_VERSION,
            "adopted": f"{time.strftime('%Y-%m-%d')}: moved here from the project folder (library/, harvest/, out/cache/, "
                       f"template/photos.txt); {len(before)} files, checksums equal",
            "reference": True,  # the library the library-dependent tests were written against
            "photo_dirs": [Path(os.path.relpath(d, target)).as_posix() for d in old.photo_dirs]}
    _write_info(target, info)
    (target / "CHECKSUMS.sha256").write_text("".join(f"{v} *{k}\n" for k, v in sorted(before.items())), encoding="utf-8", newline="\n")
    log(f"moved and verified: {len(before)} files")
    place = Place.at(target)
    places.use(place, remember=True)
    return place
