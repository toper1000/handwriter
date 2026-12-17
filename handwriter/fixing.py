"""What a user corrects in a library - recorded in the library's own ``harvest/`` files, the way
the author's library was corrected by hand, and applied when the library is built again
(``making.build``).  The built library stays a function of the photos and of these files: what is
written into it between two builds (``apply_cuts``: a cut moved in the window; ``put_ink``: the
ink of a glyph edited there) is what the next build writes there too, as far as a render reads it.

    exclude.txt      a glyph (a symbol, a written word) that must not be used at all
    badletters.txt   letters of a written word that must not be reused in other words
                     (works at once: the renderer reads it at every start)
    wordcuts.txt     where the letters of a written word are cut apart (``set_cuts``; the line it
                     replaces is kept as ``#was# ...`` and comes back with ``restore_cuts``; the
                     cuts the built word had as ``#seen# ...``: by those it goes on being chosen);
                     ``apply_cuts`` puts a cut set in the window into the built library at once
    edits/           the ink of a glyph edited by hand - erased, drawn (``put_ink``: one file
                     ``<name>.npz`` per glyph, the picture as it is now and as it was written;
                     put into the built library at once) - and, from before 2026-12-13, ink
                     that was only erased (``<name>.png``: a mask; still applied by every build)
    <page>.txt       which pieces of ink are which symbol (``assign``, ``junk``)
    cuts.txt         where one piece of ink is two things that touch (``cut_ink``): the page is
                     divided again at once, the pieces keep their numbers

Every function takes the ``Place`` of the library; nothing here knows about the window.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .library import ink_name, ink_stored
from .places import Place

BY_USER = "by the user"


def _lines(f: Path) -> list[str]:
    return f.read_text(encoding="utf-8-sig").splitlines() if f.exists() else []


def _write(f: Path, lines: list[str]) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _key(line: str) -> str:
    """What a line of one of the correction files is about (its part before the comment, before ``:``)."""
    body = line.split("#")[0].strip()
    return body.rsplit(":", 1)[0].strip() if ":" in body else body


def _stamp(why: str) -> str:
    return f"# {why or BY_USER} ({time.strftime('%Y-%m-%d')})"


# ---- glyphs that are not to be used ---------------------------------------------------------------

def excluded(place: Place) -> set[str]:
    return {_key(ln) for ln in _lines(place.harvest / "exclude.txt") if _key(ln)}


def exclude(place: Place, origin: str, why: str = "") -> bool:
    """Do not use the glyph ``origin`` (as the report of a render names it: ``W3/L2/3``).  True if
    it was not excluded before.  Takes effect with the next build."""
    f = place.harvest / "exclude.txt"
    lines = _lines(f)
    if any(_key(ln) == origin for ln in lines):
        return False
    _write(f, lines + [f"{origin}   {_stamp(why)}"])
    return True


def include(place: Place, origin: str) -> bool:
    """Take back ``exclude``.  True if there was something to take back."""
    f = place.harvest / "exclude.txt"
    lines = _lines(f)
    kept = [ln for ln in lines if _key(ln) != origin]
    if len(kept) == len(lines):
        return False
    _write(f, kept)
    return True


# ---- letters of a written word --------------------------------------------------------------------

def struck(place: Place, origin: str) -> set[int]:
    """The letters of the written word ``origin`` that are not reused (positions from 0)."""
    out: set[int] = set()
    for ln in _lines(place.harvest / "badletters.txt"):
        if _key(ln) == origin:
            out.update(int(v) for v in ln.split("#")[0].rsplit(":", 1)[1].split() if v.isdigit())
    return out


def strike(place: Place, origin: str, letters: list[int] | set[int], why: str = "") -> None:
    """These letters of the written word ``origin`` are no longer taken for other words (the word
    itself is still written whole).  Works with the next render - no build is needed."""
    letters = sorted(set(int(k) for k in letters) - struck(place, origin))
    if letters:
        f = place.harvest / "badletters.txt"
        _write(f, _lines(f) + [f"{origin}: {' '.join(map(str, letters))}   {_stamp(why)}"])
        _forget_letters()


def unstrike(place: Place, origin: str, letters: list[int] | set[int]) -> None:
    """Take back ``strike`` for these letters (ties ``a-b`` written by hand are left alone)."""
    drop = {str(int(k)) for k in letters}
    f = place.harvest / "badletters.txt"
    out = []
    for ln in _lines(f):
        if _key(ln) != origin:
            out.append(ln)
            continue
        body, _, comment = ln.partition("#")
        vals = [v for v in body.rsplit(":", 1)[1].split() if v not in drop]
        if vals:
            out.append(f"{origin}: {' '.join(vals)}" + (f"   #{comment}" if comment else ""))
    _write(f, out)
    _forget_letters()


def _forget_letters() -> None:
    from . import wordsynth
    wordsynth._forget()  # (the renderer keeps the list in memory)


# ---- where a written word is cut into its letters -------------------------------------------------

from .wordcut import EXACT, SEEN, WAS  # noqa: E402  ("exact": set in the window; "#was# ": the line that one replaced)


def _cut_line(ln: str) -> tuple[str, list[int], bool] | None:
    """(word name, cuts, exact) of a line of wordcuts.txt, or None if it is none."""
    body = ln.split("#")[0].strip()
    if ":" not in body:
        return None
    key, vals = body.rsplit(":", 1)
    toks = vals.split()
    exact = bool(toks) and toks[0] == EXACT
    try:
        return key.strip(), [int(v) for v in toks[1 if exact else 0:]], exact
    except ValueError:
        return None


def cuts_by_hand(place: Place) -> dict[str, list[int]]:
    """Word name -> the cuts ``harvest/wordcuts.txt`` gives it (``[-1]``: not to be taken apart)."""
    return {c[0]: c[1] for c in map(_cut_line, _lines(place.harvest / "wordcuts.txt")) if c is not None}


def cuts_exact(place: Place) -> set[str]:
    """The words whose cuts were set in the window (they stand exactly, and for that word alone)."""
    return {c[0] for c in map(_cut_line, _lines(place.harvest / "wordcuts.txt")) if c is not None and c[2]}


def cuts_by_user(place: Place, origin: str) -> bool:
    """Did the user set the cuts of this word in the window (``set_cuts``)?  Then ``restore_cuts``
    has something to take back."""
    return any(_key(ln) == origin and BY_USER in ln.partition("#")[2] for ln in _lines(place.harvest / "wordcuts.txt"))


def set_cuts(place: Place, origin: str, cuts: list[int] | None, text: str = "", exact: bool = False) -> None:
    """Where the written word ``origin`` is cut between its letters: columns of its UPRIGHT picture
    (``wordcut.upright``), counted from the left end of its ink - one fewer than it has letters;
    ``[-1]`` says "do not take this word apart"; ``None`` takes the user's cuts back
    (``restore_cuts``).  ``exact`` - what the window writes: the cuts stand exactly there, and no
    other word is cut differently because of them; otherwise the build moves each to the cheapest
    column within a few pixels and learns its letter templates from the word, as it does with the
    cuts of the author's file.  Next build.

    Nothing reviewed is lost: a line that was not written here (the author's file holds the cuts
    of every word, checked by eye) is kept above the new one as ``#was# <line>``."""
    if cuts is None:
        restore_cuts(place, origin)
        return
    f = place.harvest / "wordcuts.txt"
    nums = " ".join(str(int(c)) for c in cuts)
    new = f"{origin}: {EXACT + ' ' if exact else ''}{nums}   # {BY_USER} {text}".rstrip()
    lines = _lines(f)
    kept = any(ln.startswith(WAS) and _key(ln[len(WAS):]) == origin for ln in lines)
    # The first time a cut of the word is moved in the window: the cuts it has in the built
    # library are kept (``#seen#``).  By those the word was chosen for other words in every
    # render so far, and by those it goes on being chosen (``wordsynth.as_seen``).
    seen = None
    if exact and not any(ln.startswith(SEEN) and _key(ln[len(SEEN):]) == origin for ln in lines):
        d = built_word(place, origin)
        meta = (d or {}).get("meta") or {}
        if meta.get("seen"):  # (the built word knows them already)
            was, window = meta["seen"].get("cuts"), meta["seen"].get("how") == "user"
        else:
            was = d.get("cuts") if d is not None and meta.get("cuts") != "bad" else None
            # (were THOSE set in the window - a line of the user's that a build has made the word's
            # cuts?  Then nothing but a build can say how the word is cut without them.)
            mine = [c for c in map(_cut_line, lines) if c is not None and c[0] == origin and c[2]]
            window = any(c[1] == list(was or []) for c in mine)
        if was:
            seen = f"{SEEN}{origin}: {EXACT + ' ' if window else ''}{' '.join(str(int(c)) for c in was)}"
    out, done = [], False
    for ln in lines:
        if _key(ln) != origin:
            out.append(ln)
        elif not done:
            if not kept and BY_USER not in ln.partition("#")[2]:
                out.append(WAS + ln)
            if seen is not None:
                out.append(seen)
            out.append(new)
            done = True
    if not done:
        if seen is not None:
            out.append(seen)
        out.append(new)
    _write(f, out)


def built_word(place: Place, origin: str) -> dict | None:
    """The written word ``origin`` as the built library holds it (its entry of index.json), or None."""
    f = place.library / "index.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text(encoding="utf-8"))
    return next((d for d in data.get("glyphs", []) if d.get("label") == "word" and d.get("origin") == origin), None)


def apply_cuts(place: Place, origin: str) -> dict | None:
    """What wordcuts.txt says about the written word ``origin`` now - cuts set in the window, or
    taken back - put into the BUILT library at once, so that the next render writes with it
    and no build is needed.  Returns the word's new entry, or None where only a build can do it.

    What a render reads of a word whose cuts were moved in the window is little: the cuts
    themselves, and the word as it was cut before (``meta["seen"]``: cuts, fit, letters without
    ink) - by that the pieces of other words are chosen (``wordsynth.as_seen``).  Both are known
    here without building anything: the cuts are the user's, and "before" is what the built
    library holds of the word.  So this is what the next build writes there too, as far as a
    render can tell: a page rendered after this is the page rendered after a build.  (What a
    render does NOT read of such a word - how well its letters match their kind at the new cuts -
    only a build can work out: it is left out until then.)

    Only a build can do it when the word has no cuts in the built library (a word that was only
    written whole is given cuts: nothing says how it would have been chosen), when the cuts
    given are no cuts of the word (the build says so), and when cuts are taken back that were
    set before the library knew what the word was like before them (or whose "before" was
    itself a line of the window: without it the program cuts the word anew).  Taken back, the
    word's entry is the one a build writes, entry for entry: the library is the one it was."""
    from .wordcut import footprint
    f = place.library / "index.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text(encoding="utf-8"))
    d = next((x for x in data.get("glyphs", []) if x.get("label") == "word" and x.get("origin") == origin), None)
    if d is None:
        return None
    meta = d.setdefault("meta", {})
    lines = _lines(place.harvest / "wordcuts.txt")
    # the cuts the window set for this word - and "exact" lines that somebody wrote into the file
    # by hand: those are no cuts moved in the window, they are how the word was cut before
    mine: list[list[int]] = []
    by_hand: list[list[int]] = []
    for ln in lines:
        c = _cut_line(ln)
        if c is not None and c[0] == origin and c[2]:
            (mine if BY_USER in ln.partition("#")[2] else by_hand).append(c[1])
    seen = meta.get("seen")
    if mine:
        cuts = [int(c) for c in mine[-1]]
        if seen is None:
            # the word as it is in the built library is the word as it was before: is that what the file says?
            said = next((_cut_line(ln[len(SEEN):]) for ln in lines if ln.startswith(SEEN) and _key(ln[len(SEEN):]) == origin), None)
            if said is None or meta.get("cuts") == "bad" or list(d.get("cuts") or []) != list(said[1]) or not d.get("cuts"):
                return None
            seen = {"cuts": [int(c) for c in d["cuts"]], "fit": meta.get("fit"), "how": "user" if said[2] else meta.get("cuts"),
                    "body": meta.get("body"), "starved": meta.get("starved")}
        if cuts == [-1]:
            d["cuts"] = []
            meta["cuts"] = "bad"
            meta.pop("body", None)
        else:
            body = seen.get("body") or meta.get("body")
            edges = ([body[0]] if body else []) + cuts + ([body[1]] if body else [])
            if len(cuts) != len(footprint(d.get("text", ""))) - 1 or any(b <= a for a, b in zip(edges, edges[1:])):
                return None
            d["cuts"] = cuts
            meta["cuts"] = "hand"
            if body:
                meta["body"] = list(body)
        meta.pop("fit", None)  # (of the new cuts: the next build works them out; no render reads them)
        meta.pop("starved", None)
        meta["seen"] = seen
    else:
        # taken back: the word is what it was - if the library knows what that was, and if the
        # file is back at what gave the word those cuts: no exact line (the program's cuts, or
        # a reviewed line), or the exact line somebody wrote by hand.  "Before" a line the
        # WINDOW had set, and that is gone now: the program cuts the word anew - a build.
        if seen is None:
            return None
        if by_hand:
            if seen.get("how") != "user" or [int(c) for c in by_hand[-1]] != [int(c) for c in seen["cuts"]]:
                return None
            how = "hand"
        elif seen.get("how") in ("auto", "hand"):
            how = seen["how"]
        else:
            return None
        d["cuts"] = [int(c) for c in seen["cuts"]]
        # (entry for entry in the order a build writes them: a library in which a cut was moved
        # and taken back is the library it was, byte for byte - its checksums hold)
        before: dict = {}
        for key, v in meta.items():
            if key == "cuts":
                before["cuts"] = how
                before.update({k: seen[k] for k in ("fit", "body") if seen.get(k) is not None})
            elif key not in ("fit", "body", "starved", "seen"):
                before[key] = v
        if seen.get("starved") is not None:
            before["starved"] = seen["starved"]
        d["meta"] = before
    # (written beside the file and put in its place in one step: a render that is loading the
    # library reads the old file or the new one, never half of one; if the file cannot be
    # replaced right now - Windows, while somebody reads it - nothing is left behind)
    tmp = f.with_name("index.json.new")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return d


def restore_cuts(place: Place, origin: str) -> bool:
    """Take the user's cuts of the word ``origin`` back: the line his replaced is there again, or -
    if there was none - the program cuts the word itself again.  True if there was something to
    take back.  Next build."""
    f = place.harvest / "wordcuts.txt"
    lines = _lines(f)
    out, changed = [], False
    for ln in lines:
        if ln.startswith(WAS) and _key(ln[len(WAS):]) == origin:
            out.append(ln[len(WAS):])
            changed = True
        elif ln.startswith(SEEN) and _key(ln[len(SEEN):]) == origin:
            changed = True  # (what the word was like before the user's cuts: it is that again)
        elif _key(ln) == origin and BY_USER in ln.partition("#")[2]:
            changed = True
        else:
            out.append(ln)
    if changed:
        _write(f, out)
    return changed


# ---- ink erased from a glyph ----------------------------------------------------------------------

def _edit_file(place: Place, origin: str) -> Path:
    return place.harvest / "edits" / (ink_name(origin) + ".png")


def erased(place: Place, origin: str) -> np.ndarray | None:
    """The mask of what the user erased from glyph ``origin`` (True = erased), or None.  (Until
    2026-12-13 that was all the window could do to the ink of a glyph; now: ``put_ink``.)"""
    f = _edit_file(place, origin)
    return np.asarray(Image.open(f).convert("L")) > 127 if f.exists() else None


def erase(place: Place, origin: str, mask: np.ndarray | None) -> None:
    """Ink of the glyph ``origin`` that is not part of it (a neighbour's stroke, a speck, a bit of
    the printed grid): ``mask`` has the shape of the glyph's picture, True where ink goes.  ``None``
    or an empty mask takes the erasing back.  Next build."""
    f = _edit_file(place, origin)
    if mask is None or not np.asarray(mask).any():
        if f.exists():
            f.unlink()
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(np.asarray(mask, bool), 255, 0).astype(np.uint8)).save(f)


@dataclass
class InkEdit:
    """The ink of a glyph as the user edited it in the window (``harvest/edits/<name>.npz``)."""

    ink: np.ndarray  # the glyph's picture as it is now
    was: np.ndarray  # ... and as it was written: as a build cuts it out of its page
    at: tuple[int, int] = (0, 0)  # where the corner of ``was`` lies in ``ink`` (dx, dy): ink may be drawn past the old picture


@dataclass
class Inked:
    """A glyph of the BUILT library after its ink was put there at once (``put_ink``, ``take_ink_back``)."""

    entry: dict  # its entry of index.json
    a: np.ndarray  # its picture
    was: np.ndarray | None  # a written word whose ink is edited: as it was written (``Glyph.was``)


def _ink_file(place: Place, origin: str) -> Path:
    return place.harvest / "edits" / (ink_name(origin) + ".npz")


def _read_ink(f: Path) -> InkEdit | None:
    try:
        with np.load(f) as z:
            return InkEdit(z["ink"].astype(np.float32) / 4000.0, z["was"].astype(np.float32) / 4000.0,
                           (int(z["at"][0]), int(z["at"][1])))
    except (OSError, KeyError, ValueError, IndexError):
        return None


def ink_edit(place: Place, origin: str) -> InkEdit | None:
    """What the user made of the ink of glyph ``origin`` in the window, or None."""
    f = _ink_file(place, origin)
    return _read_ink(f) if f.exists() else None


def save_ink(place: Place, origin: str, ink: np.ndarray | None, was: np.ndarray | None = None, at: tuple[int, int] = (0, 0)) -> None:
    """Record the ink of glyph ``origin`` as the user edited it (``InkEdit``); ``ink`` None takes
    the edit back.  Next build - ``put_ink`` records it AND puts it into the built library."""
    f = _ink_file(place, origin)
    if ink is None:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".new.npz")
    np.savez_compressed(tmp, ink=ink_stored(ink), was=ink_stored(was), at=np.array([int(at[0]), int(at[1])], np.int16))
    os.replace(tmp, f)


def _same_ink(a: np.ndarray, b: np.ndarray) -> bool:
    """Are two pictures the same glyph cut out the same way?  (Not to the last digit: a picture
    that went through a library file is rounded.)"""
    if a.shape != b.shape:
        return False
    return float((np.abs(ink_stored(a).astype(np.int32) - ink_stored(b).astype(np.int32)) > 40).mean()) < 0.002


def _edit_glyph(g, edit: InkEdit) -> None:
    """The glyph ``g`` as a build made it becomes the glyph as the user edited it: its picture;
    its box (reference point, width, how far it reaches above and below the line), moved on
    every side by as much as the edge of its ink moved - a glyph from which a neighbour's
    stroke was erased is as wide as its own ink, ink drawn under the line reaches there; the
    box as written is kept (``meta["as_written"]``: it comes back with ``take_ink_back``).
    A written word: its cuts stay at the places they were put at (``meta["cut_from"]``,
    ``wordcut.cuts_from``), and its ink as written is kept with it (``Glyph.was``): by that it
    goes on being chosen for other words (``wordsynth.as_seen``)."""
    from .glyphops import INK, ink_box
    dx, dy = int(edit.at[0]), int(edit.at[1])
    old, new = np.asarray(g.a, np.float32), np.asarray(edit.ink, np.float32)
    box = [int(g.ox), int(g.oy), int(g.w), int(g.asc), int(g.desc)]
    left = right = top = bottom = 0
    if (old > INK).any() and (new > INK).any():
        ox0, oy0, ox1, oy1 = ink_box(old)
        nx0, ny0, nx1, ny1 = ink_box(new)
        left, right, top, bottom = nx0 - dx - ox0, nx1 - dx - ox1, ny0 - dy - oy0, ny1 - dy - oy1
    word = g.label == "word"
    if word:
        from .wordcut import SLANT, ink_span, upright
        end = ink_span(upright(g)[0])[0]  # the left end of its ink, upright: its cuts are counted from there
    g.a = new
    g.ox, g.oy = box[0] + dx + left, box[1] + dy
    g.w, g.asc, g.desc = max(box[2] + right - left, 1), box[3] - top, box[4] + bottom
    g.meta = dict(g.meta or {})
    g.meta["as_written"] = box
    g.meta.pop("cut_from", None)
    if word:
        shift = int(round(end + dx + SLANT * dy - ink_span(upright(g)[0])[0]))
        if shift:
            g.meta["cut_from"] = shift
        g.was = old


def apply_edits(lib, place: Place) -> list[str]:
    """What the user did to the ink of glyphs, put into a freshly built library: ink erased with
    an older version of the program (masks), then the pictures edited in the window
    (``InkEdit``).  Returns the origins of edits that no longer fit their glyph (it is cut out
    of its page differently now: the edit is skipped and should be made again)."""
    folder = place.harvest / "edits"
    stale: list[str] = []
    if not folder.is_dir():
        return stale
    by_name = {ink_name(g.origin): g for g in lib.glyphs if g.origin}
    for f in sorted(folder.glob("*.png")):
        g = by_name.get(f.stem)
        if g is None:
            continue
        mask = np.asarray(Image.open(f).convert("L")) > 127
        if mask.shape != g.a.shape:
            stale.append(g.origin)
            continue
        g.a = np.where(mask, 0.0, g.a).astype(g.a.dtype)
    for f in sorted(folder.glob("*.npz")):
        g = by_name.get(f.stem)
        if g is None or f.stem.endswith(".new"):
            continue
        edit = _read_ink(f)
        if edit is None or not _same_ink(g.a, edit.was):
            stale.append(g.origin)
            continue
        _edit_glyph(g, edit)
    return stale


def _replace(f: Path, write) -> None:
    """A file written beside itself and put in its place in one step (``write(path)``)."""
    tmp = f.with_name(f.stem + ".new" + f.suffix)
    try:
        write(tmp)
        os.replace(tmp, f)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _ink_at_once(place: Place, origin: str, edit: InkEdit | None, was: np.ndarray | None = None) -> Inked | None:
    """The glyph ``origin`` of the BUILT library as ``edit`` says it is (None: as it was written,
    ``was``) - at once, so that the next render writes with it and no build is needed.

    What a build does with an edit is little and needs nothing but the edit (``_edit_glyph``):
    the picture, the box, for a word where its cuts are counted from and its ink as written.
    The same is done here to the glyph's entry of index.json; the picture goes into the second
    ink file of the library (``library.EDITED``: ``Library.load`` lays it over ink.npz; the next
    build writes it into ink.npz).  A page rendered after this is the page rendered after a build."""
    from .library import EDITED, Glyph
    index = place.library / "index.json"
    if not index.exists() or not (place.library / "ink.npz").exists():
        return None
    data = json.loads(index.read_text(encoding="utf-8"))
    d = next((x for x in data.get("glyphs", []) if x.get("origin") == origin), None)
    if d is None or (edit is None and was is None):
        return None
    written = json.loads(json.dumps(d))  # the entry as a build wrote it
    box = written.setdefault("meta", {}).pop("as_written", None)
    if box:
        written["ox"], written["oy"], written["w"], written["asc"], written["desc"] = (int(v) for v in box)
    written["meta"].pop("cut_from", None)
    g = Glyph(**written)
    g.a = np.asarray(edit.was if edit is not None else was, np.float32)
    if edit is not None:
        _edit_glyph(g, edit)
    name = ink_name(origin)
    side = place.library / EDITED
    arrays: dict[str, np.ndarray] = {}
    before = side.read_bytes() if side.exists() else None
    if before is not None:
        with np.load(side) as z:
            arrays = {k: z[k] for k in z.files}
    stored = ink_stored(g.a)
    with np.load(place.library / "ink.npz") as z:
        built = z[f"g{d['id']}"]
    if built.shape == stored.shape and np.array_equal(built, stored):
        arrays.pop("now_" + name, None)  # (ink.npz holds this very picture)
    else:
        arrays["now_" + name] = stored
    if g.was is not None:
        arrays["was_" + name] = ink_stored(g.was)
    else:
        arrays.pop("was_" + name, None)
    if arrays:
        _replace(side, lambda tmp: np.savez_compressed(tmp, **arrays))
    else:
        side.unlink(missing_ok=True)
    for key in ("ox", "oy", "w", "asc", "desc"):
        d[key] = int(getattr(g, key))
    d["meta"] = g.meta
    try:
        _replace(index, lambda tmp: tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8"))
    except OSError:  # (the picture must not be there without its box)
        if before is None:
            side.unlink(missing_ok=True)
        else:
            side.write_bytes(before)
        raise
    return Inked(d, np.asarray(g.a, np.float32), g.was)


def put_ink(place: Place, origin: str, ink: np.ndarray, was: np.ndarray, at: tuple[int, int] = (0, 0)) -> Inked | None:
    """The ink of glyph ``origin`` as the user edited it in the window: ``ink`` - its picture
    now; ``was`` - as it was written (the glyph of the built library before anything was edited:
    ``ink_edit(...).was`` once there is an edit, the glyph itself before); ``at`` - where the
    corner of ``was`` lies in ``ink``.  Recorded (``harvest/edits``: every build applies it) and
    put into the built library at once.  Returns the glyph as it is there now - or None where
    only a build can put it there (no built library; the glyph is not in it)."""
    save_ink(place, origin, ink, was, at)
    return _ink_at_once(place, origin, ink_edit(place, origin))


def take_ink_back(place: Place, origin: str) -> Inked | None:
    """The ink of glyph ``origin`` is what was written again: the edit is dropped, the built
    library has the glyph as it was.  None: there was no edit, or only a build can do it."""
    edit = ink_edit(place, origin)
    if edit is None:
        return None
    save_ink(place, origin, None)
    return _ink_at_once(place, origin, None, edit.was)


# ---- which ink is which symbol: the rows of a page ------------------------------------------------

_ANN = re.compile(r"@(-|\d+(?:\+\d+)*)")


@dataclass
class Entry:
    """One thing of a row of ``harvest/<page>.txt`` that has ink of its own, in the order it
    stands there: a symbol, a word - or a function name written in one go (``_names``)."""

    index: int  # the number of its annotation in the row (of its first one, if it has several)
    what: str  # the text right before its annotation (the symbol or word, as far as it can be told)
    ids: list[int]  # its pieces of ink; empty = "@-", none
    more: int = 0  # annotations after the first that are the same thing (the other letters of a function name)


_FN = re.compile(r"\\fn\{([^{}]*)\}")


def _names(body: str) -> dict[int, tuple[int, str]]:
    """The function names of a row that are ONE piece of ink: number of the first annotation of
    the name -> (how many annotations it has, the name).

    A function name is spelled letter by letter, ``\\fn{s@1 i@2+3 n@4}``, so that a name whose
    letters stand apart gives the name AND its letters.  A name written in one go cannot be cut
    into letters: every letter is given ALL the pieces of the name, ``\\fn{s@5+6+7 i@5+6+7
    n@5+6+7}`` (docs/alignment-format.md; the analysis of a template page always writes names
    so).  To the user that is one thing, «sin», with one lot of ink - not three letters that
    share it.  (Until 2026-12-17 the tab Rows listed s, i, n: a click on «s» or «i» showed
    nothing, a click on «n» the whole name - each piece was counted to the last letter that
    named it - and ink given to one letter was taken from the other two.)  A name counts as one
    piece when its letters share ink, or when none of them has any."""
    out: dict[int, tuple[int, str]] = {}
    marks = [m.start() for m in _ANN.finditer(body)]
    for m in _FN.finditer(body):
        inside = list(_ANN.finditer(m.group(1)))
        if len(inside) < 2:
            continue
        sets = [set() if a.group(1) == "-" else set(a.group(1).split("+")) for a in inside]
        joined = all(not s for s in sets) or all(sets[k] & sets[k + 1] for k in range(len(sets) - 1))
        if joined:
            first = sum(1 for at in marks if at < m.start(1))
            out[first] = (len(inside), re.sub(r"\s+", "", _ANN.sub("", m.group(1))))
    return out


def _row(place: Place, page: str, line: int) -> tuple[list[str], int]:
    f = place.harvest / f"{page}.txt"
    lines = _lines(f)
    for i, ln in enumerate(lines):
        if re.match(rf"L{int(line)}\s*:", ln):
            return lines, i
    raise KeyError(f"{page}: no row L{line}")


def entries(place: Place, page: str, line: int) -> list[Entry]:
    lines, i = _row(place, page, line)
    body = lines[i].split(":", 1)[1]
    names = _names(body)
    out, last, skip = [], 0, 0
    for k, m in enumerate(_ANN.finditer(body)):
        text, last = body[last:m.start()].strip(), m.end()
        if skip:  # (another letter of a name that is one piece: its ink is the name's)
            skip -= 1
            out[-1].ids = sorted(set(out[-1].ids) | ({int(v) for v in m.group(1).split("+")} if m.group(1) != "-" else set()))
            continue
        what = re.split(r"[\s{}$]+", text)[-1] if text else ""
        ids = [] if m.group(1) == "-" else [int(v) for v in m.group(1).split("+")]
        if k in names:
            skip, what = names[k][0] - 1, names[k][1]
        out.append(Entry(k, what, ids, skip))
    return out


def assign(place: Place, page: str, line: int, index: int, ids: list[int] | set[int]) -> None:
    """Entry ``index`` of row ``line`` is made of exactly these pieces of ink (blob numbers of the
    prepared page).  A piece given to it is taken from whatever else in the row had it, and from
    the page's junk.  (A function name that is one piece: every letter of it gets them.)"""
    ids = sorted(set(int(v) for v in ids))
    lines, i = _row(place, page, line)
    head, body = lines[i].split(":", 1)
    same = range(index, index + _names(body).get(index, (1, ""))[0])
    k = -1

    def swap(m: re.Match) -> str:
        nonlocal k
        k += 1
        if k in same:
            return "@" + ("+".join(map(str, ids)) if ids else "-")
        if m.group(1) == "-":
            return m.group(0)
        rest = [v for v in m.group(1).split("+") if int(v) not in ids]
        return "@" + ("+".join(rest) if rest else "-")
    lines[i] = head + ":" + _ANN.sub(swap, body)
    _write(place.harvest / f"{page}.txt", lines)
    if ids:
        junk(place, page, ids, False)


def junk_of(place: Place, page: str) -> set[int]:
    out: set[int] = set()
    for ln in _lines(place.harvest / f"{page}.txt"):
        if ln.startswith("J:"):
            for tok in ln.split("#")[0][2:].split():
                a, _, b = tok.partition("-")
                if a.isdigit():
                    out.update(range(int(a), int(b) + 1) if b.isdigit() else [int(a)])
    return out


def junk(place: Place, page: str, ids: list[int] | set[int], on: bool = True) -> None:
    """These pieces of ink are no writing (a speck, the fold, a crossed-out bit) - or, with
    ``on=False``, they are writing after all."""
    ids = set(int(v) for v in ids)
    now = junk_of(place, page)
    want = (now | ids) if on else (now - ids)
    f = place.harvest / f"{page}.txt"
    lines = _lines(f)
    if on:  # what is no writing belongs to no symbol
        def strip(m: re.Match) -> str:
            if m.group(1) == "-":
                return m.group(0)
            rest = [v for v in m.group(1).split("+") if int(v) not in ids]
            return "@" + ("+".join(rest) if rest else "-")
        lines = [ln.split(":", 1)[0] + ":" + _ANN.sub(strip, ln.split(":", 1)[1]) if re.match(r"L\d+\s*:", ln) else ln
                 for ln in lines]
    elif want == now:
        return
    lines = [ln for ln in lines if not ln.startswith("J:")]
    if want:
        lines.append("J: " + " ".join(map(str, sorted(want))))
    _write(f, lines)


# ---- one piece of ink that is two things: cutting it ---------------------------------------------

CUTS_HEAD = """\
# Places where two things that touch are separated by hand:
#   <page>: u0 v0 u1 v1      a straight cut through the ink, in cells of the page
"""
CUT_END = 4.0  # px: an open line is cut this much further at both ends (it was to end on white paper)
LOOP = 0.25  # a line whose ends are nearer to each other than this part of its length goes around something


@dataclass
class Cut:
    """What dividing the ink of a page again did to its pieces."""

    new: list[int]  # pieces that are new: they belong to nothing yet
    renamed: dict[int, int]  # a piece the rows used has another number now (the rows were told)
    dropped: list[int]  # a piece the rows used is no more (its ink is part of another piece)


def _cuts_file(place: Place) -> Path:
    return place.harvest / "cuts.txt"


def _cut_mark(n: int) -> str:
    return f"# {BY_USER}, cut {n}"


def ink_cuts(place: Place, page: str) -> list[list[str]]:
    """The cuts the user made on ``page`` (``cut_ink``), oldest first: the lines of each in
    ``harvest/cuts.txt``."""
    groups: dict[int, list[str]] = {}
    for ln in _lines(_cuts_file(place)):
        m = re.search(rf"#\s*{BY_USER}, cut (\d+)\s*$", ln)
        if m and ln.split(":", 1)[0].strip() == page:
            groups.setdefault(int(m.group(1)), []).append(ln)
    return [groups[k] for k in sorted(groups)]


def forget_cuts(place: Place, page: str) -> None:
    """Every line of ``harvest/cuts.txt`` about ``page`` goes (the page has a new photo: what was
    cut on the old one is somewhere else now)."""
    f = _cuts_file(place)
    lines = _lines(f)
    rest = [ln for ln in lines if not (":" in ln.split("#")[0] and ln.split(":", 1)[0].strip() == page)]
    if rest != lines:
        _write(f, rest)


def _ids_under(labels: np.ndarray, a, b) -> set[int]:
    """The pieces of ink a cut from point ``a`` to point ``b`` (pixels of the page raster) passes through."""
    import cv2
    h, w = labels.shape
    x0, y0 = max(0, int(min(a[0], b[0])) - 3), max(0, int(min(a[1], b[1])) - 3)
    x1, y1 = min(w, int(max(a[0], b[0])) + 4), min(h, int(max(a[1], b[1])) + 4)
    if x1 <= x0 or y1 <= y0:
        return set()
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.line(m, (int(round(a[0])) - x0, int(round(a[1])) - y0), (int(round(b[0])) - x0, int(round(b[1])) - y0), 1, 3)
    return {int(v) for v in np.unique(labels[y0:y1, x0:x1][m > 0]) if v > 0}


def _referenced(place: Place, page: str) -> set[int]:
    """Every piece of ink the rows of the page name (as a symbol's ink, as no writing; also in the
    rows kept from a correction by hand)."""
    from . import making
    out = set(junk_of(place, page)) | set(making.kept_junk(place, page))
    for ln in _lines(place.harvest / f"{page}.txt") + list(making.kept_rows(place, page).values()):
        if re.match(r"L\d+\s*:", ln):
            for m in _ANN.finditer(ln.split(":", 1)[1]):
                if m.group(1) != "-":
                    out.update(int(v) for v in m.group(1).split("+"))
    return out


def _follow(place: Place, page: str, old, new) -> tuple[dict[int, int], list[int]]:
    """The page was divided again (``old`` -> ``new``, prepared pages).  A piece the rows name that
    is no more: its number goes on to the piece that holds most of its ink now, unless the rows
    name that one already - then it is dropped from the rows.  Returns (renamed, dropped)."""
    from . import making
    named = _referenced(place, page)
    gone = sorted(k for k in named if k in old.comps and k not in new.comps)
    if not gone:
        return {}, []
    taken = {k for k in named if k in new.comps}
    renamed: dict[int, int] = {}
    dropped: list[int] = []
    for k in gone:
        c = old.comps[k]
        was = old.labels[c.y0:c.y1, c.x0:c.x1] == k
        now = new.labels[c.y0:c.y1, c.x0:c.x1][was]
        ids, counts = np.unique(now[now > 0], return_counts=True)
        best = [(int(n), int(i)) for i, n in zip(ids, counts) if int(i) not in taken and n >= 0.15 * max(int(was.sum()), 1)]
        if best:
            renamed[k] = max(best)[1]
            taken.add(renamed[k])
        else:
            dropped.append(k)

    def swap(m: re.Match) -> str:
        if m.group(1) == "-":
            return m.group(0)
        rest = [str(renamed.get(int(v), int(v))) for v in m.group(1).split("+") if int(v) not in dropped]
        return "@" + ("+".join(rest) if rest else "-")

    def rows(lines: list[str]) -> list[str]:
        return [ln.split(":", 1)[0] + ":" + _ANN.sub(swap, ln.split(":", 1)[1]) if re.match(r"L\d+\s*:", ln) else ln
                for ln in lines]

    def specks(ids: set[int]) -> set[int]:
        return {renamed.get(v, v) for v in ids if v not in dropped}
    f = place.harvest / f"{page}.txt"
    was_junk = junk_of(place, page)
    lines = rows(_lines(f))
    if specks(was_junk) != was_junk:
        lines = [ln for ln in lines if not ln.startswith("J:")] + ["J: " + " ".join(map(str, sorted(specks(was_junk))))]
    _write(f, lines)
    kept, kept_junk = making.kept_rows(place, page), making.kept_junk(place, page)
    if kept or kept_junk:
        making._write_kept(place, page, dict(zip(kept, rows(list(kept.values())))), specks(kept_junk))
    return renamed, dropped


def _divide_again(place: Place, page: str, cuts: list[str], may_vanish: int, must_divide: bool) -> Cut:
    """``harvest/cuts.txt`` becomes ``cuts`` and the page is divided into rows and pieces again
    (from its cached ink: a quarter of a minute); the rows follow.  If that fails, or
    ``must_divide`` and no new piece came of it, everything is put back as it was."""
    import shutil

    from . import making
    with making.working_on(place):
        from . import harvest
        old = harvest.prepare(page)
        files = [_cuts_file(place), harvest.signature_path(page), place.harvest / f"{page}.txt", making._kept_file(place, page)]
        before = {f: (f.read_bytes() if f.exists() else None) for f in files}
        prep_f = place.cache / f"{page}.prep.npz"
        aside = place.cache / f"{page}.prep.before.npz"
        if aside.exists():
            aside.unlink()

        def put_back() -> None:
            for f, data in before.items():
                if data is None:
                    if f.exists():
                        f.unlink()
                else:
                    f.write_bytes(data)
            if aside.exists():
                aside.replace(prep_f)
        shutil.copy2(prep_f, aside)  # (a copy: the page can still be shown while it is divided again)
        try:
            _write(_cuts_file(place), cuts)
            harvest._MAY_VANISH = may_vanish
            try:
                new = harvest.prepare_again(page)
            finally:
                harvest._MAY_VANISH = 0
            fresh = sorted(set(new.comps) - set(old.comps))
            if must_divide and not fresh:
                raise ValueError("This line divides nothing. Draw it right through the ink where the two things touch, "
                                 "from white paper to white paper - or once around the part that is to come off.")
            renamed, dropped = _follow(place, page, old, new)
        except BaseException as e:
            put_back()
            if isinstance(e, RuntimeError):
                raise ValueError(f"The ink of page {page} could not be divided again ({e}). Nothing was changed.") from e
            raise
        aside.unlink()
        return Cut([k for k in fresh if k not in renamed.values()], renamed, dropped)


def cut_ink(place: Place, page: str, points: list[tuple[float, float]]) -> Cut:
    """One piece of ink of a written page is two things that touch (the dot of an «і» of the row
    below on a letter of this row; two words that ran into each other): it is divided along the
    line the user drew - ``points`` in cells of the page.  A line across the place where they
    touch, from paper to paper; or a line once around the part that is to come off (its ends near
    each other: it is closed).

    The straight pieces of the line that pass through ink go into ``harvest/cuts.txt`` and the
    page is divided again at once: every other piece keeps its number, the bigger part of a
    divided piece keeps its number too, the part cut off is new and belongs to nothing.  A line
    that divides nothing is not recorded (``ValueError``)."""
    import cv2

    from . import making
    if len(points) < 2:
        raise ValueError("A cut is a line: press the mouse button and draw.")
    with making.working_on(place):
        from . import harvest
        prep = harvest.prepare(page)
    xy = np.array([((float(u) - prep.u0) * prep.ppc, (float(v) - prep.v0) * prep.ppc) for u, v in points], np.float32)
    length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
    closed = len(xy) >= 4 and float(np.hypot(*(xy[-1] - xy[0]))) < LOOP * length
    xy = cv2.approxPolyDP(xy.reshape(-1, 1, 2), 1.5, closed).reshape(-1, 2).astype(np.float64)
    if len(xy) < 2:
        raise ValueError("A cut is a line: press the mouse button and draw.")
    if closed:
        xy = np.vstack([xy, xy[:1]])
    else:
        for end, nxt in ((0, 1), (-1, -2)):
            d = xy[end] - xy[nxt]
            xy[end] = xy[end] + d / max(float(np.hypot(*d)), 1e-6) * CUT_END
    n = len(ink_cuts(place, page)) + 1
    lines, hit = [], set()
    for a, b in zip(xy[:-1], xy[1:]):
        ua, va, ub, vb = (round(float(v), 3) for v in (prep.u0 + a[0] / prep.ppc, prep.v0 + a[1] / prep.ppc,
                                                       prep.u0 + b[0] / prep.ppc, prep.v0 + b[1] / prep.ppc))
        # (looked up the way the cut will be made: from the rounded numbers of the file)
        ids = _ids_under(prep.labels, ((ua - prep.u0) * prep.ppc, (va - prep.v0) * prep.ppc),
                         ((ub - prep.u0) * prep.ppc, (vb - prep.v0) * prep.ppc))
        if ids:
            hit |= ids
            lines.append(f"{page}: {ua:.3f} {va:.3f} {ub:.3f} {vb:.3f}   {_cut_mark(n)}")
    if not lines:
        raise ValueError("The line touches no ink. Draw it right through the ink where the two things touch.")
    now = _lines(_cuts_file(place)) or CUTS_HEAD.splitlines()
    return _divide_again(place, page, now + lines, len(hit), must_divide=True)


def undo_cut(place: Place, page: str) -> Cut:
    """The last cut the user made on ``page`` is taken back: the pieces are one again (under the
    number the piece had before); a symbol that was given the part cut off loses it."""
    made = ink_cuts(place, page)
    if not made:
        raise ValueError(f"No cut was made on page {page}.")
    last = set(made[-1])
    with_out = [ln for ln in _lines(_cuts_file(place)) if not (ln in last and ln.split(":", 1)[0].strip() == page)]
    return _divide_again(place, page, with_out, may_vanish=10 ** 6, must_divide=False)
