"""Making a library from photos of the written template pages - everything the window does for
"New library", without the window (so that it can be tested and used from a script).

    place = libraries.create("Anna")
    making.set_photo(place, "W2", "C:/photos/IMG_0012.jpg")
    report = making.analyse(place, "W2")         # photo -> prepared page -> what is written where
    report.rows                                   # every row: its text, whether it was understood
    making.set_row(place, "W2", 5, "~")           # "I crossed this row out": it is not used
    making.analyse(place, "W2")                   # again, with what the user said
    making.build(place)                           # -> libraries/Anna/library/

The page is analysed with the tools the author's own library was made with: ``harvest.prepare``
(grid, ink, rows, blobs), then the text of every row - known from the template - is distributed
over the blobs (``tools.template_align`` for the pages of words, ``tools.template_math`` for the
pages of symbols and formulas).  What the author's library had on top of that was a person
looking at every row; here the program says which rows it is not sure of and the user looks at
those (``PageReport``), says what is really written there, or leaves the row out.

Everything is kept in the library's own folder (``handwriter.places``): the photo in
``photos/``, what the user said about rows in ``harvest/hints/<page>.txt``, the result in
``harvest/<page>.txt``.
"""
from __future__ import annotations

import contextlib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from . import places
from .places import Place

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "template" / "manifest.txt"
PHOTO_TYPES = (".jpg", ".jpeg", ".png")
SKIP = "~"  # what a row is called that is not to be used (crossed out, written wrongly)


@contextlib.contextmanager
def working_on(place: Place) -> Iterator[Place]:
    """Everything inside works on ``place`` (the tools ask ``places.current()``); afterwards the
    library that was current before is current again."""
    before = places._current
    places.use(place)
    try:
        yield place
    finally:
        places.use(before)


# ---- the template ---------------------------------------------------------------------------------

def template_pages(extras: bool = False) -> list:
    """The pages of the template (``handwriter.template.TPage``): words and core; with ``extras``
    also the pages of rare symbols."""
    from .template import load_manifest
    return [p for p in load_manifest(MANIFEST) if extras or p.part != "ext"]


def template_page(page: str):
    from .template import load_manifest
    for p in load_manifest(MANIFEST):
        if p.id == page:
            return p
    raise KeyError(f"{page} is not a page of the template")


def row_texts(page: str) -> dict[int, str]:
    """Row number -> what the template asks to be written there (its items separated by spaces),
    for a page of words.  A page of running text (W1) has no rows of its own: see ``flow``."""
    out: dict[int, str] = {}
    for k, row in enumerate(template_page(page).rows):
        if k and row.kind == "text":
            out[k] = " ".join(c.src.strip() for c in row.cells)
    return out


# ---- photos ----------------------------------------------------------------------------------------

def photos(place: Place) -> dict[str, str]:
    """Page -> photo file name, as ``photos.txt`` of the library says."""
    out: dict[str, str] = {}
    if place.photos_txt.exists():
        for line in place.photos_txt.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def _write_photos(place: Place, table: dict[str, str]) -> None:
    lines = ["# <page>: <photo in photos/>"] + [f"{k}: {table[k]}" for k in sorted(table)]
    place.photos_txt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def set_photo(place: Place, page: str, src: Path | str) -> Path:
    """The photo of a written template page: copied into the library (``photos/<page>.jpg``).  A
    new photo of a page that was analysed before throws that analysis away - not what the user
    said about its rows."""
    template_page(page)  # (raises for a page that is none)
    src = Path(src)
    if src.suffix.lower() not in PHOTO_TYPES:
        raise ValueError(f"{src.name}: a photo is a .jpg or .png file")
    if not src.exists():
        raise FileNotFoundError(str(src))
    folder = place.root / "photos"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{page}.*"):
        old.unlink()
    dst = folder / f"{page}{src.suffix.lower()}"
    shutil.copy2(src, dst)
    table = photos(place)
    table[page] = dst.name
    _write_photos(place, table)
    forget_analysis(place, page)
    return dst


def forget_analysis(place: Place, page: str) -> None:
    """Remove what was computed from the photo of ``page`` (prepared page, blob numbers, alignment)
    and what was cut by hand on it."""
    from . import fixing
    fixing.forget_cuts(place, page)
    for f in list(place.cache.glob(f"{page}.*")) + [place.harvest / f"{page}.txt", place.harvest / f"{page}.comps.json",
                                                    _notes_file(place, page), _kept_file(place, page),
                                                    _right_file(place, page)]:
        if f.exists():
            f.unlink()


# ---- what the user says about rows ---------------------------------------------------------------

def _hints_file(place: Place, page: str) -> Path:
    return place.harvest / "hints" / f"{page}.txt"


def said(place: Place, page: str) -> dict[int, str]:
    """Row -> what the user said is written there (``~`` = do not use the row)."""
    f = _hints_file(place, page)
    out: dict[int, str] = {}
    if f.exists():
        for raw in f.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"L(\d+)\s*:\s*(.*)$", raw.split("#")[0].strip())
            if m:
                out[int(m.group(1))] = m.group(2).strip()
    return out


def _write_said(place: Place, page: str, rows: dict[int, str], head: str = "") -> None:
    f = _hints_file(place, page)
    f.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {page}: the rows as written ({SKIP} = not used).  {head}".rstrip()]
    lines += [f"L{k}: {rows[k]}" for k in sorted(rows)]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---- analysis --------------------------------------------------------------------------------------

@dataclass
class RowReport:
    line: int  # L<k> on the photo (0 = the page code)
    text: str  # what is taken to be written there ("" = nothing known, "~" = left out)
    notes: list[str] = field(default_factory=list)  # why it deserves a look; empty = understood
    hidden: list[str] = field(default_factory=list)  # what the program doubted and the user said is right
    right: bool = False  # the user looked at the row and said it is right (``say_right``)

    @property
    def ok(self) -> bool:
        return not self.notes

    @property
    def words(self) -> list[str]:
        """``notes`` as the window says them."""
        return [in_words(n) for n in self.notes]

    @property
    def hidden_words(self) -> list[str]:
        return [in_words(n) for n in self.hidden]


@dataclass
class PageReport:
    page: str
    rows: list[RowReport]
    notes: list[str]  # things about the page as a whole
    symbols: int = 0  # how many symbols / words were found a place for

    @property
    def words(self) -> list[str]:
        return [in_words(n) for n in self.notes]

    @property
    def doubtful(self) -> list[RowReport]:
        return [r for r in self.rows if not r.ok and r.text != SKIP]

    @property
    def ok(self) -> bool:
        return not self.notes and not self.doubtful


def _row_width(prep, line: int) -> tuple[float, float] | None:
    """Left and right end (cells) of the writing of a row: its blobs of some size."""
    xs = [(c.x0, c.x1) for c in prep.comps.values() if c.line == line and c.area >= 300]
    return (min(a for a, _ in xs) / prep.ppc, max(b for _, b in xs) / prep.ppc) if xs else None


def flow(prep, text: str, first: int = 1) -> dict[int, str]:
    """A page of running text: which words stand in which row of the photo.  The text is known, the
    writer's line breaks are not; they are found from how long the rows are - the words are dealt
    out to the rows in order so that every row holds as much text as it is long (a letter is taken
    to be as wide as it is on the average of the page)."""
    from tools.template_align import expected_width
    words = text.split()
    rows = [(k, _row_width(prep, k)) for k in range(first, len(prep.lines))]
    rows = [(k, w[1] - w[0]) for k, w in rows if w is not None and w[1] - w[0] > 1.0]
    if not words or not rows:
        return {}
    gap = 1.0  # cells between words, about
    need = [expected_width(w, 1.0) for w in words]
    unit = max(0.3, (sum(w for _, w in rows) - gap * (len(words) - len(rows))) / max(sum(need), 1e-6))
    n, m = len(words), len(rows)
    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    best[0][0] = 0.0
    pre = [0.0]
    for w in need:
        pre.append(pre[-1] + w * unit)
    for r in range(1, m + 1):
        width = rows[r - 1][1]
        for j in range(r, n - (m - r) + 1):
            for i in range(r - 1, j):
                if best[r - 1][i] == INF:
                    continue
                est = pre[j] - pre[i] + gap * (j - i - 1)
                cost = best[r - 1][i] + (est - width) ** 2
                if cost < best[r][j]:
                    best[r][j], back[r][j] = cost, i
    out: dict[int, str] = {}
    j = n
    for r in range(m, 0, -1):
        i = back[r][j]
        out[rows[r - 1][0]] = " ".join(words[i:j])
        j = i
    return out


def _check(prep, al) -> tuple[dict[int, list[str]], list[str], int]:
    """What is wrong with an alignment: per row and for the page; and how many symbols have a place."""
    by_row: dict[int, list[str]] = {}
    page: list[str] = list(al.errors)
    assigned: set[int] = set()
    placed = 0
    for ln in al.lines:
        if not 0 <= ln.line < len(prep.lines):
            page.append(f"there is no row {ln.line} on the photo")
            continue
        for leaf in ln.leaves:
            if leaf.comps is None:
                continue
            if not leaf.comps:
                by_row.setdefault(ln.line, []).append("a symbol of this row has no ink")
                continue
            placed += 1
            for c in leaf.comps:
                if c not in prep.comps:
                    by_row.setdefault(ln.line, []).append(f"blob {c} does not exist")
                assigned.add(c)
            for _, cs in leaf.letters:
                assigned.update(cs or [])
    done = {ln.line for ln in al.lines}
    loose: dict[int, int] = {}
    for c in prep.comps.values():
        if c.id not in assigned and c.id not in al.junk and c.line in done and c.area >= 150:
            loose[c.line] = loose.get(c.line, 0) + 1
    for k, n in loose.items():
        by_row.setdefault(k, []).append(f"{n} piece{'s' if n > 1 else ''} of ink in this row belong{'' if n > 1 else 's'} to nothing")
    return by_row, page, placed


def _kept_file(place: Place, page: str) -> Path:
    return place.harvest / "hints" / f"{page}.kept.txt"


def kept_rows(place: Place, page: str) -> dict[int, str]:
    """Rows whose ink the user dealt out by hand (``fixing.assign``): row -> its whole line of the
    alignment file.  They are put back after every new analysis of the page."""
    out: dict[int, str] = {}
    f = _kept_file(place, page)
    if f.exists():
        for ln in f.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"L(\d+)\s*:", ln)
            if m:
                out[int(m.group(1))] = ln
    return out


def kept_junk(place: Place, page: str) -> set[int]:
    """Pieces of ink the user said are no writing."""
    f = _kept_file(place, page)
    out: set[int] = set()
    if f.exists():
        for ln in f.read_text(encoding="utf-8-sig").splitlines():
            if ln.startswith("J:"):
                out.update(int(t) for t in ln[2:].split() if t.isdigit())
    return out


def _write_kept(place: Place, page: str, rows: dict[int, str], junk: set[int]) -> None:
    f = _kept_file(place, page)
    lines = [f"# {page}: rows corrected by hand in the window (kept when the page is analysed again)"]
    lines += [rows[k] for k in sorted(rows)]
    if junk:
        lines.append("J: " + " ".join(map(str, sorted(junk))))
    if len(lines) == 1:
        if f.exists():
            f.unlink()
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def keep_row(place: Place, page: str, line: int) -> None:
    """Remember row ``line`` as it stands in the alignment now (after the user corrected its ink)."""
    from . import fixing
    lines, i = fixing._row(place, page, line)
    rows = kept_rows(place, page)
    rows[int(line)] = lines[i]
    _write_kept(place, page, rows, kept_junk(place, page))


def keep_junk(place: Place, page: str, ids: set[int] | list[int], on: bool = True) -> None:
    now = kept_junk(place, page)
    now = (now | set(ids)) if on else (now - set(ids))
    _write_kept(place, page, kept_rows(place, page), now)


# ---- a row the user looked at and said is right -------------------------------------------------

def _right_file(place: Place, page: str) -> Path:
    return place.harvest / "hints" / f"{page}.ok.txt"


def _rows_now(place: Place, page: str) -> dict[int, str]:
    """Every row of the alignment of the page as it stands in the file now."""
    f = place.harvest / f"{page}.txt"
    out: dict[int, str] = {}
    if f.exists():
        for ln in f.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"L(\d+)\s*:", ln)
            if m:
                out[int(m.group(1))] = " ".join(ln.split())
    return out


def _said_right(place: Place, page: str) -> dict[int, str]:
    f = _right_file(place, page)
    out: dict[int, str] = {}
    if f.exists():
        for ln in f.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"L(\d+) =\s?(.*)$", ln)
            if m:
                out[int(m.group(1))] = m.group(2).strip()
    return out


def right_rows(place: Place, page: str) -> set[int]:
    """The rows of the page the user looked at and said are right - and that still read as they
    did then."""
    now = _rows_now(place, page)
    return {k for k, was in _said_right(place, page).items() if now.get(k, "") == was}


def say_right(place: Place, page: str, line: int, on: bool = True) -> None:
    """The user looked at row ``line`` and says it is right as it stands (``on=False``: takes that
    back).  The program then no longer doubts it: ``report`` gives the row without its doubts.

    NOTHING ELSE reads this mark.  The doubts of a row are advice - a build uses a doubted row
    like any other - so the mark changes no alignment, no analysis and no library; it is one
    line in ``harvest/hints/<page>.ok.txt``, and taking it back gives the page as it was.  The
    line holds the row AS IT STOOD when the user looked: a row that reads otherwise later (its
    ink dealt out anew by another version of the program, corrected by hand, said to be another
    row of the template) is not the row he saw, and is doubted again as far as there is a
    doubt.  What is an ERROR is never hidden: a piece of ink named in the row that does not
    exist (``_is_error``).  A new photo of the page drops the marks with the rest.

    (Until 2026-12-18 there was no way to say so: a row that was right stayed orange until the
    user took a piece of ink from a symbol and gave it back - the row then counted as corrected
    by hand.  A stranger's F2: seven rows of seven doubted, the table for a «4» written in two
    strokes.)"""
    marks = _said_right(place, page)
    if on:
        marks[int(line)] = _rows_now(place, page).get(int(line), "")
    elif marks.pop(int(line), None) is None:
        return
    f = _right_file(place, page)
    if not marks:
        if f.exists():
            f.unlink()
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {page}: rows the user looked at and said are right - each as it stood then (a row that reads otherwise now is doubted again)"]
    lines += [f"L{k} = {marks[k]}".rstrip() for k in sorted(marks)]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _is_error(note: str) -> bool:
    """A remark that is no doubt but a fault of the alignment: never hidden."""
    return re.match(r"blob \d+ does not exist", note) is not None


# ---- the doubts of a row in the words of the window -----------------------------------------------

def _q(text: str) -> str:
    return "«" + text.strip() + "»"


def _n(count: str | int, what: str) -> str:
    return f"{count} {what}{'' if int(count) == 1 else 's'}"


_IN_WORDS: list[tuple[str, Callable[[re.Match], str]]] = [
    # (pages of symbols: tools.template_math.propose)
    (r"(.*): \? cost [\d.]+ \((\d+) blobs for (\d+) symbols\) \| (.+)$", lambda m: m.group(4)),
    (r"(.*): \? cost [\d.]+ \((\d+) blobs for (\d+) symbols\)$",  # (written before 2026-12-18: no reason with it)
     lambda m: f"{_q(m.group(1))}: {_n(m.group(2), 'piece')} of ink for {_n(m.group(3), 'symbol')} "
               f"(Analyse again says what is unusual about it)"),
    (r"(.*): (\d+) blobs \([\d ]*\) for (\d+) symbols - NOT ASSIGNED$",
     lambda m: f"{_q(m.group(1))}: the program could not tell which ink is which symbol ({_n(m.group(2), 'piece')} of ink "
               f"for {_n(m.group(3), 'symbol')}) - give each symbol its ink by hand"),
    (r"(\d+) blobs for the (\d+) cells of the table$",
     lambda m: f"too little ink for a table of {m.group(2)} cells ({m.group(1)} pieces): is the whole table in this row?"),
    (r"(\d+) blobs for (\d+) items$",
     lambda m: f"the template has {m.group(2)} things in this row and only {m.group(1)} pieces of ink are here: is this the right row?"),
    (r"the items are not clearly apart \(ratio [\d.]+\): check where the row was cut$",
     lambda m: "the things of this row stand close together and may have been parted at the wrong places: "
               "check that each has its own ink"),
    (r"no row of the manifest left for it \((\d+) blobs\)$",
     lambda m: "the template has no row left for this one: leave it out, or say which row of the template it is"),
    (r"(\d+) row\(s\) of the manifest were not found on the page$",
     lambda m: f"{m.group(1)} row{'s' if m.group(1) != '1' else ''} of the template "
               f"{'were' if m.group(1) != '1' else 'was'} not found on the page"),
    # (pages of words: tools.template_align.propose)
    (r"(\d+) blobs cannot be distributed over (\d+) chunks$",
     lambda m: f"too little ink for the {m.group(2)} things written in this row ({_n(m.group(1), 'piece')} of ink): "
               f"is this what is written here?"),
    (r"(['\"])(.+)\1 is ([\d.]+) cells wide, expected ([\d.]+)$",
     lambda m: f"{_q(m.group(2))} is {m.group(3)} cells wide where about {m.group(4)} were expected: "
               f"a letter too many or too few, or something crossed out beside it?"),
    (r"no blob left for (['\"])(.+?)\1 in (['\"])(.+)\3$",
     lambda m: f"no ink was left for {_q(m.group(2))} in {_q(m.group(4))}"),
    (r"no blob left for (['\"])(.+)\1$", lambda m: f"no ink was left for {_q(m.group(2))}"),
    # (the alignment itself: _check)
    (r"blob (\d+) does not exist$",
     lambda m: f"a piece of ink named in this row is not on the page any more (number {m.group(1)}): "
               f"give its symbol the ink again, or press Analyse again"),
]


def in_words(note: str) -> str:
    """A remark of the analysis as the window says it: in words of the page ("«4» is in 2 pieces of
    ink"), not of the program ("4: ? cost 1.0 (2 blobs for 1 symbols)").  The remarks themselves
    stay as the tools write them (``hints/<page>.notes.txt``, the tools' own output; other
    functions here read them: ``_worth_a_look``) - a remark nobody knows is given as it is."""
    for pattern, say in _IN_WORDS:
        m = re.match(pattern, note)
        if m:
            return say(m)
    return note


def _put_back(place: Place, page: str) -> None:
    """After a new analysis: the rows the user corrected by hand are as he left them."""
    from . import fixing
    rows, junk = kept_rows(place, page), kept_junk(place, page)
    f = place.harvest / f"{page}.txt"
    if rows and f.exists():
        lines = f.read_text(encoding="utf-8-sig").splitlines()
        for k, text in rows.items():
            at = [i for i, ln in enumerate(lines) if re.match(rf"L{k}\s*:", ln)]
            if at:
                lines[at[0]] = text
            else:
                lines.append(text)
        f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if junk:
        fixing.junk(place, page, junk, True)


def set_row(place: Place, page: str, row: int, text: str) -> None:
    """The user says what row ``row`` of the photo really holds: on a page of words its text as
    written (``~`` inside it for a crossed-out bit); on any page ``~`` alone to leave the row out;
    on a page of symbols also a number: "this is row N of the template" (a row written again lower
    down).  Takes effect with the next ``analyse``; what was corrected by hand in that row before
    is dropped (it belonged to the old reading of the row)."""
    rows = said(place, page)
    rows[int(row)] = (text or "").strip() or SKIP
    _write_said(place, page, rows)
    kept = kept_rows(place, page)
    if kept.pop(int(row), None) is not None:
        _write_kept(place, page, kept, kept_junk(place, page))


def unset_row(place: Place, page: str, row: int) -> bool:
    """Take back what the user said about row ``row`` - above all that it is to be left out: with
    the next ``analyse`` the row is what the template has there again (a page of words: its text;
    a page of symbols: the next row of the template, in order).  Returns whether there was
    anything to take back.

    (Until 2026-12-12 a row that was left out stayed out: an empty field changed nothing, and that
    typing its text - or, on a page of symbols, the number of its row in the template - brings
    it back was said nowhere.  A stranger: "if you cancel the use of a row it is then impossible
    to return it to use".)"""
    rows = said(place, page)
    if rows.pop(int(row), None) is None:
        return False
    if rows:
        _write_said(place, page, rows)
    else:
        _hints_file(place, page).unlink()
    return True


def _worth_a_look(note: str) -> bool:
    """A single letter or a mark is written twice as wide by one hand as by another: its width
    says nothing unless it is far off (a crossed-out letter beside it, a missing one)."""
    m = re.match(r"'(.+)' is ([\d.]+) cells wide, expected ([\d.]+)$", note)
    if m and len(m.group(1)) <= 2 and float(m.group(3)) > 0:
        return not 0.33 < float(m.group(2)) / float(m.group(3)) < 2.3
    return True


def analyse(place: Place, page: str, log: Callable[[str], None] = lambda s: None) -> PageReport:
    """Photo of a template page -> what is written where (``harvest/<page>.txt`` of the library).
    May be run again after ``set_row``: the photo is not prepared anew, only the rows are dealt out
    again; rows whose ink the user corrected by hand stay as he left them."""
    import io
    from contextlib import redirect_stdout

    tpage = template_page(page)
    with working_on(place):
        from .harvest import prepare, prepare_again
        if page not in photos(place):
            raise FileNotFoundError(f"{page}: no photo yet")
        log(f"{page}: reading the photo (grid, ink, rows) ...")
        if (place.cache / f"{page}.prep.npz").exists() and not (place.harvest / f"{page}.txt").exists():
            # The page was prepared but never analysed to the end (the analysis failed, or the
            # program has learned to divide a page better since): its rows and pieces are made
            # anew from the ink that was read, the way rows are found today - nothing refers to
            # their numbers yet.  (A page that failed once kept its wrong rows for good
            # otherwise, whatever was mended.)
            prep = prepare_again(page, anew=True)
        else:
            prep = prepare(page)
        user = said(place, page)
        quiet = io.StringIO()
        if tpage.part == "words":
            from tools import template_align
            rows = row_texts(page)
            if any(r.kind == "para" for r in tpage.rows[1:]):
                text = " ".join(c.src.strip() for r in tpage.rows[1:] if r.kind == "para" for c in r.cells)
                rows = flow(prep, text)
            rows.update(user)
            _write_said(place, page, rows, "From the template; rows the user changed are his.")
            log(f"{page}: finding the words of {len(rows)} rows ...")
            with redirect_stdout(quiet):
                notes = template_align.propose(page, force=True) or []
        else:
            from tools import template_math
            if user:
                _write_said(place, page, user)
            log(f"{page}: finding the symbols of {len(tpage.rows) - 1} rows ...")
            with redirect_stdout(quiet):
                notes = template_math.propose(page, force=True, auto_crossed=True)
        _put_back(place, page)
        kept = kept_rows(place, page)
        notes = [n for n in notes if not (re.match(r"L(\d+):", n) and int(re.match(r"L(\d+):", n).group(1)) in kept)]
        nl = chr(10)
        _notes_file(place, page).parent.mkdir(parents=True, exist_ok=True)
        _notes_file(place, page).write_text(nl.join(notes) + (nl if notes else ""), encoding="utf-8", newline=nl)
        return report(place, page)


def _notes_file(place: Place, page: str) -> Path:
    return place.harvest / "hints" / f"{page}.notes.txt"


def report(place: Place, page: str) -> PageReport:
    """What the alignment of an analysed page looks like now - nothing is analysed again.  What
    the last analysis remarked about its rows is read from where ``analyse`` left it; a row the
    user corrected by hand since is no longer doubted for that."""
    tpage = template_page(page)
    f = _notes_file(place, page)
    kept = kept_rows(place, page)
    notes = [n for n in (f.read_text(encoding="utf-8-sig").splitlines() if f.exists() else [])
             if not (re.match(r"L(\d+):", n) and int(re.match(r"L(\d+):", n).group(1)) in kept)]
    with working_on(place):
        from .harvest import load_alignment, prepare
        prep = prepare(page)
        user = said(place, page)
        al = load_alignment(place.harvest / f"{page}.txt")
        by_row, page_notes, placed = _check(prep, al)
        for n in notes:
            m = re.match(r"L(\d+):\s*(.*)$", n)
            if m and _worth_a_look(m.group(2)):
                by_row.setdefault(int(m.group(1)), []).append(m.group(2))
            elif not m:
                page_notes.append(n)
        texts = {ln.line: ln.clean for ln in al.lines}
        words = tpage.part == "words"
        right = right_rows(place, page)
        out = []
        for k in range(1, len(prep.lines)):
            if user.get(k) == SKIP:
                text = SKIP
            else:
                text = (user.get(k) if words else None) or texts.get(k, "")
            row_notes = by_row.get(k, [])
            if not text and not row_notes and any(c.line == k and c.area >= 300 for c in prep.comps.values()):
                row_notes = ["there is writing in this row, and no row of the template for it"]
            hidden: list[str] = []
            if k in right and text != SKIP:  # the user looked at it: its doubts are his to keep quiet
                hidden = [n for n in row_notes if not _is_error(n)]
                row_notes = [n for n in row_notes if _is_error(n)]
            if text or row_notes or hidden:
                out.append(RowReport(k, text, [] if text == SKIP else row_notes, hidden, k in right and text != SKIP))
        return PageReport(page, out, page_notes, placed)


# ---- build -----------------------------------------------------------------------------------------

def analysed(place: Place) -> list[str]:
    """The pages that have an alignment (they go into the library when it is built)."""
    table = photos(place)
    return sorted(p for p in table if (place.harvest / f"{p}.txt").exists())


def build(place: Place, log: Callable[[str], None] = lambda s: None) -> dict:
    """All analysed pages -> the library (``library/index.json``, ``ink.npz``).  Returns counts."""
    with working_on(place):
        from .build import build_library
        pages = analysed(place)
        if not pages:
            raise ValueError("no page has been analysed yet")
        log(f"building the library from {len(pages)} page{'s' if len(pages) > 1 else ''}: {' '.join(pages)} ...")
        lib, lines = build_library()
        for line in lines:
            log(line)
        from . import fixing
        stale = fixing.apply_edits(lib, place)  # the ink of glyphs edited by hand: erased, drawn
        for origin in stale:
            log(f"the ink of {origin} that was edited by hand no longer fits it (the glyph is cut out differently now): edit it again")
        place.library.mkdir(parents=True, exist_ok=True)
        lib.save(place.library)
        labels = lib.labels()
        return {"glyphs": len(lib.glyphs), "symbols": len({k[0] for k in labels}), "stale_edits": stale,
                "words": sum(len(v) for v in lib.words.values()), "different_words": len(lib.words), "pages": pages}
