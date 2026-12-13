"""A window for the renderer: ``python -m handwriter gui`` (or ``Handwriter.bat``).

Left: the text of the solution (the format of FORMAT.md) with its problems, line by line.
Right: the page photos in the order they are written on, seed / name / output folder, the Render
button; then the written pages (wheel = zoom, drag = move, double click = whole page) and the
report of what was not taken from the handwriting as it stands.

Nothing here knows how a page is made: it calls ``check.check_document`` and ``pipeline.render``,
the same two functions the command line calls.  ``Session`` holds that part and works without a
window (and is what the tests use); the window is tkinter, which comes with Python.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "out" / "gui.json"
PHOTO_TYPES = [("Photos", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"), ("All files", "*.*")]
TEXT_TYPES = [("Solution text", "*.txt"), ("All files", "*.*")]
KEYS = {86: "v", 67: "c", 88: "x", 65: "a", 90: "z", 89: "y", 83: "s", 79: "o"}  # Windows key codes


# ---- the part without a window ---------------------------------------------------------------
@dataclass
class Row:
    """One line of the list under the text: a problem of the solution, or a note."""
    line: int  # 0: not about a line
    kind: str  # error | warning | note
    message: str


@dataclass
class Checked:
    ok: bool
    rows: list[Row] = field(default_factory=list)
    summary: str = ""


class Session:
    """The library (loaded once, when first needed) and the two things done with it."""

    def __init__(self, library: Path | None = None):
        self.library = library  # a folder with index.json and ink.npz; None: the current library (handwriter.places)
        self._lib = None
        self._from: Path | None = None

    def lib(self):
        from . import places
        from .library import Library
        folder = self.library
        if folder is None:
            place = places.find()
            if place is None or not place.built:
                raise RuntimeError("There is no library yet.\nCreate one: Library > New library...")
            folder = place.library
        if self._lib is None or self._from != folder:  # (loaded once; again when another library is chosen)
            if not (folder / "index.json").exists():
                raise RuntimeError("There is no library yet.\nCreate one: Library > New library...")
            self._lib = Library.load(folder)
            self._from = folder
        return self._lib

    def check(self, text: str) -> Checked:
        from .check import check_document
        from .document import parse_document
        res = check_document(parse_document(text), self.lib())
        rows = [Row(p.line, p.severity, p.message) for p in res.problems]
        if res.synthesized:
            rows.append(Row(0, "note", "built from your strokes, not written by you: " + ", ".join(sorted(res.synthesized))))
        if res.assembled:
            rows.append(Row(0, "note", f"{len(res.assembled)} word(s) will be put together from pieces of your words: "
                            + ", ".join(sorted(res.assembled))))
        errors = sum(p.severity == "error" for p in res.problems)
        warnings = len(res.problems) - errors
        return Checked(res.ok, rows, f"{'OK' if res.ok else 'NOT OK'}: {errors} error(s), {warnings} warning(s)")

    def render(self, text: str, pages: list[Path], out_dir: Path, seed: int | None, name: str, slips: str = "off",
               show_through: bool = False, camera_filter: bool = False, deform: float = 0.0, word_space: float = 1.0):
        """Write the solution onto the page photos.  Returns pipeline.RenderResult.
        ``slips``: "off", "few" or "more" - slips of the pen added by the program (``slips.py``).
        ``show_through``: the writing on the other side of a leaf shows through the paper.
        ``camera_filter``: experimental - the ink sharpened and coloured as the phone does it.
        ``deform``: 0 = off; else how strongly every glyph is bent each time it is written (1 = usual).
        ``word_space``: 1 = the room between words as the library gives it; 1.3 = wider by three tenths."""
        from .document import parse_document
        from .pipeline import render
        doc = parse_document(text)
        if not doc.ok:
            raise ValueError("the solution has errors: check it first")
        for p in pages:
            if not Path(p).exists():
                raise FileNotFoundError(f"page photo not found: {p}")
        more = {"deform": float(deform)} if deform and deform > 0 else {}  # (off: the call of before)
        if word_space and word_space != 1.0:
            more["word_space"] = float(word_space)
        return render(doc, [Path(p) for p in pages], self.lib(), Path(out_dir), seed=seed, name=name or "render",
                      slips=slips, show_through=show_through, camera_filter=camera_filter, **more)


# Slips of the pen (words begun and struck out, numbers struck out, letters gone over twice):
# what the window calls the three settings, and what the renderer calls them.
SLIP_CHOICES = (("none - a spotless page", "off"), ("a few", "few"), ("more", "more"))


def slips_level(choice: str) -> str:
    """The renderer's name of a setting shown in the window (anything unknown: off)."""
    return dict(SLIP_CHOICES).get(choice, choice if choice in ("off", "few", "more") else "off")


def slips_choice(level: str) -> str:
    """What the window shows for a level."""
    return {v: k for k, v in SLIP_CHOICES}.get(level, SLIP_CHOICES[0][0])


def looped_message(written: int, photos: int) -> str:
    """What the window says when the text took more pages than photos were given."""
    return (f"There were not enough page photos for the whole text.\n\nIt took {written} pages and you gave {photos} "
            f"photo{'s' if photos != 1 else ''}, so {'they were' if photos != 1 else 'it was'} used again from the first: "
            f"page {photos + 1} is written on the photo of page 1, and so on.\n\n"
            "Add more page photos if every page should be on a sheet of its own.")


def after_render_notes(res, written: int, photos: int) -> str:
    """What the window tells after a render that went well but not as one might think: the photos
    were used more than once; show-through was asked for and no two photos are one leaf."""
    notes = []
    if res.looped:
        notes.append(looped_message(written, photos))
    if any("nothing was added" in t for t in res.through):
        notes.append("Nothing shows through the paper on these pages: among the photos no right-hand page is directly "
                     "followed by a left-hand page, so no two of them are the two sides of a leaf.\n\n"
                     "Give the photos in the order of a notebook: left, right, left, right ...")
    return "\n\n".join(notes)


DEFORM_USUAL = 1.0  # the strength of "no two the same" the slider starts at
DEFORM_RANGE = (0.25, 2.0)  # ... and its two ends (beyond them nothing new: deform.py holds every stretch and lean to a limit)


def deform_strength(value) -> float:
    """A strength the slider can show, whatever was stored or dragged (steps of 0.05)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return DEFORM_USUAL
    if not v == v:  # (NaN)
        return DEFORM_USUAL
    return round(min(max(v, DEFORM_RANGE[0]), DEFORM_RANGE[1]) * 20) / 20


def deform_amount(on: bool, strength) -> float:
    """What a render is asked for: 0 when the option is off, else the strength of the slider."""
    return deform_strength(strength) if on else 0.0


def deform_stored(settings: dict) -> float:
    """The strength kept in the settings.  Until 2026-12-02 it was kept as "deform_strength" on a
    scale twice as fine (what is 1 now was 2 there): such a value is carried over, halved."""
    if "deform_level" in settings:
        return deform_strength(settings["deform_level"])
    try:
        return deform_strength(float(settings["deform_strength"]) / 2.0)
    except (KeyError, TypeError, ValueError):
        return DEFORM_USUAL


DEFORM_LABEL = 19  # characters: room for the longest text of the label beside the slider ("2.00 - very strong");
# the whole row - tick, slider, label - has to fit beside "Letters" in the window as it opens (the label said
# "strength 3.00 (very strong)" at first and was cut off at the edge of the window - the user)


def deform_text(strength) -> str:
    v = deform_strength(strength)
    word = "slight" if v < 0.7 else "usual" if v <= 1.3 else "strong" if v <= 1.7 else "very strong"
    return f"{v:.2f} - {word}"


SPACE_USUAL = 100  # per cent: where the slider "Word spacing" starts - the room between words as the library gives it
SPACE_RANGE = (50, 200)  # ... and its two ends (``layout.WORD_SPACE_RANGE`` in per cent; a test holds the two together)
SPACE_LABEL = 24  # characters: room for the longest text beside that slider ("95 % - closer together")


def space_percent(value) -> int:
    """A word spacing the slider can show, whatever was stored or dragged (steps of 5 per cent)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return SPACE_USUAL
    if not v == v:  # (NaN)
        return SPACE_USUAL
    return int(round(min(max(v, SPACE_RANGE[0]), SPACE_RANGE[1]) / 5.0)) * 5


def space_text(value) -> str:
    v = space_percent(value)
    return f"{v} % - " + ("as usual" if v == SPACE_USUAL else "closer together" if v < SPACE_USUAL else "further apart")


SCREEN_EDGE = 64  # pixels of the screen's height that are not a window's: the task bar, the title bar of the window
PREVIEW_LEAST = 64  # pixels: how low the preview of a page photo may become before the tab scrolls (it was 80 until
# the row "Spaces" came: with it the settings would scroll in a window 550 pixels tall - a laptop of 1366 x 768 at 125 %)
SPLIT_LEFT = 47  # pixels: the divider between the text and the pages stands so far left of the middle of the window ...
SPLIT_LEAST = 300  # ... and leaves the text at least this much


def fit_geometry(geometry: str, screen_w: int, screen_h: int) -> str:
    """A window geometry ("1500x900" or "1500x900+40+20") for this screen: as it is if the window
    fits the screen, else no wider and no taller than what the screen leaves a window, at the
    corner of the screen.

    The screen a program is given can be much smaller than the monitor: with a display scale of
    150 % Windows magnifies a program that does not scale itself and gives it a screen of
    1280 x 720 for one of 1920 x 1080 (a laptop of 1366 x 768 at 125 %: 1093 x 614).  A window
    opened at 1500 x 900 there had its foot - the button "Render" - below the screen."""
    import re
    m = re.fullmatch(r"\s*(\d+)x(\d+)((?:[+-]-?\d+){2})?\s*", geometry or "")
    if not m:
        return geometry
    w, h = int(m.group(1)), int(m.group(2))
    room_w, room_h = max(200, screen_w), max(200, screen_h - SCREEN_EDGE)
    if w <= room_w and h <= room_h:
        return geometry.strip()  # (it fits: exactly as it was left, its place too)
    return f"{min(w, room_w)}x{min(h, room_h)}+0+0"


def least_size(width: int, height: int, screen_w: int, screen_h: int) -> tuple[int, int]:
    """The smallest size a window lets itself be given - never more than the screen has room
    for (a window that cannot be made as small as the screen keeps its foot outside it)."""
    return min(width, max(200, screen_w)), min(height, max(200, screen_h - SCREEN_EDGE))


def parse_seed(text: str) -> int | None:
    """'' -> None (a different page every time); otherwise a whole number."""
    text = text.strip()
    if not text:
        return None
    if not text.lstrip("-").isdigit():
        raise ValueError("the seed is a whole number, or empty for a different page every time")
    return int(text)


def load_settings(path: Path | None = None) -> dict:
    # (``SETTINGS`` is looked up when called, not when defined: as a default argument it was the
    # user's own file for good, and the tests of the window - which point SETTINGS elsewhere -
    # opened his last solution and read his choices)
    path = SETTINGS if path is None else path
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(data: dict, path: Path | None = None) -> None:
    path = SETTINGS if path is None else path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    except OSError:
        pass  # (settings are a convenience)


def photo_image(path: Path):
    """A photo as a PIL image, upright (through ``imageio.load_photo``: EXIF orientation, any path)."""
    import numpy as np
    from PIL import Image

    from .imageio import load_photo
    rgb = load_photo(path).rgb
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(rgb)


def open_path(path: Path) -> None:
    """Show a file or a folder with whatever the system uses for it."""
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # noqa: S606
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


# ---- the window ------------------------------------------------------------------------------
def create():
    """Build the window; returns (root, app).  ``main`` runs it; a script can drive ``app`` instead."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import Image, ImageTk

    class ImageView(tk.Canvas):
        """A picture that can be looked at closely: wheel = zoom at the pointer, drag = move,
        double click = the whole picture.  The right button moves it as well - always, also while
        the left one does something else on the picture (``locked``: a cut is drawn on a row, ink
        on a glyph).

        A rendered page has twelve million pixels.  Cutting the visible part out of it and
        resampling that finely for every movement of the mouse took a fifth of a second a frame -
        the view dragged behind the hand (the user, 2026-12-03).  Now:
          - halved copies of the picture are made once (``_levels``) and a frame is taken from the
            smallest copy that still has the pixels the screen shows;
          - a drag MOVES the picture that is already drawn (a millisecond) and draws anew only
            when the edge of what is drawn comes into view - then quickly, and with room around
            the view (``ROOM``) so that it does not happen again soon;
          - the fine frame is drawn once the mouse rests (``REST``)."""

        REST = 140  # ms without movement before the fine picture is drawn
        ROOM = 0.5  # of the view, on every side: what a quick frame holds beyond the view

        def __init__(self, master, **kw):
            super().__init__(master, background="#3b3b3b", highlightthickness=0, **kw)
            self.img = None
            self.scale = 1.0
            self.ox = self.oy = 0.0  # picture pixel shown at the canvas corner
            self.fit = True
            self.locked = False  # True: a drag does not move the picture (someone else uses the drag)
            self._tk = None
            self._drag = None
            self._look = None  # the part of the picture that was asked for (``look_at``), until the user moves it
            self.drawn = None  # called when the picture was drawn anew: whatever somebody drew over it is gone
            self._levels: list = []  # [(share of the full size, picture, the same as an array or None)], the full one first
            self._levels_of = None
            self._later = None
            self._item = None  # the picture on the canvas ...
            self._have = (0, 0, 0, 0, 0.0)  # ... holds this part of the picture (x0, y0, x1, y1) at this scale
            self._fine = True  # ... finely drawn
            self.bind("<Configure>", lambda e: self.look_at(*self._look) if self._look else self._redraw())
            self.bind("<ButtonPress-1>", self._press)
            self.bind("<B1-Motion>", self._move)
            self.bind("<Double-Button-1>", lambda e: None if self.locked else self.whole())
            self.bind("<ButtonPress-3>", lambda e: self._press(e, True))
            self.bind("<B3-Motion>", lambda e: self._move(e, True))
            self.bind("<MouseWheel>", lambda e: self._zoom(1.25 if e.delta > 0 else 0.8, e.x, e.y))
            self.bind("<Button-4>", lambda e: self._zoom(1.25, e.x, e.y))
            self.bind("<Button-5>", lambda e: self._zoom(0.8, e.x, e.y))

        def show(self, img) -> None:
            self.img = img
            self.whole()

        def put(self, img) -> None:
            """Another picture of the same size in the place of the one that is shown - the same
            picture a moment later (ink is being drawn on it): the view stays where it is."""
            if self.img is None or img is None or img.size != self.img.size:
                self.show(img)
                return
            self.img = img
            self._redraw(fine=False)

        def whole(self) -> None:
            self.fit, self._look = True, None
            self._redraw()

        def look_at(self, x0: float, y0: float, x1: float, y1: float) -> None:
            """Show this part of the picture as large as the view lets it be."""
            self._look = (x0, y0, x1, y1)
            if self.img is None:
                return
            w, h = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
            self.fit = False
            self.scale = float(min(max(min(w / max(x1 - x0, 1.0), h / max(y1 - y0, 1.0)), 0.03), 8.0))
            self.ox, self.oy = (x0 + x1) / 2 - w / 2 / self.scale, (y0 + y1) / 2 - h / 2 / self.scale
            self._redraw()

        def actual(self) -> None:
            if self.img is None:
                return
            w, h = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
            cx, cy = self.ox + w / 2 / self.scale, self.oy + h / 2 / self.scale
            self.fit, self.scale = False, 1.0
            self.ox, self.oy = cx - w / 2, cy - h / 2
            self._redraw()

        def _press(self, e, always: bool = False) -> None:
            self._drag = None if self.locked and not always else (e.x, e.y, self.ox, self.oy)

        def _move(self, e, always: bool = False) -> None:
            if self._drag is None or self.img is None or (self.locked and not always):
                return
            x0, y0, ox, oy = self._drag
            self.fit, self._look = False, None
            self.ox, self.oy = ox - (e.x - x0) / self.scale, oy - (e.y - y0) / self.scale
            w, h = self._bounds()
            iw, ih = self.img.size
            hx0, hy0, hx1, hy1, scale = self._have
            near = 1.01 / self.scale  # (a frame may end a screen pixel short of the edge of the picture)
            if (self._item is not None and scale == self.scale
                    and hx0 - near <= max(0.0, self.ox) and min(iw, self.ox + w / self.scale) <= hx1 + near
                    and hy0 - near <= max(0.0, self.oy) and min(ih, self.oy + h / self.scale) <= hy1 + near):
                # what is drawn holds all that is in view: it is moved, nothing is drawn
                self.coords(self._item, round((hx0 - self.ox) * self.scale), round((hy0 - self.oy) * self.scale))
                if not self._fine:
                    self._rest_later()
            else:
                self._redraw(fine=False, room=self.ROOM)

        def _zoom(self, factor: float, x: int, y: int) -> None:
            if self.img is None:
                return
            px, py = self.ox + x / self.scale, self.oy + y / self.scale
            self.fit, self._look = False, None
            self.scale = float(min(max(self.scale * factor, 0.03), 8.0))
            self.ox, self.oy = px - x / self.scale, py - y / self.scale
            self._redraw(fine=False)

        def _level(self):
            """(share, picture, array): the prepared copy to take a frame from at the present scale -
            the smallest one that still has at least as many pixels as the screen shows."""
            if self._levels_of is not self.img:
                self._levels, self._levels_of = [[1.0, self.img, None]], self.img
                share, pic = 1.0, self.img
                while min(pic.size) >= 800:
                    pic, share = pic.reduce(2), share / 2
                    self._levels.append([share, pic, None])
            best = self._levels[0]
            for level in self._levels:
                if level[0] >= self.scale:
                    best = level
            return best

        def _bounds(self) -> tuple[int, int]:
            """Keep the view in bounds - the whole picture when ``fit``, never altogether out of
            sight - and return the size of the view."""
            w, h = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
            iw, ih = self.img.size
            if self.fit:
                self.scale = min(w / iw, h / ih)
                self.ox, self.oy = (iw - w / self.scale) / 2, (ih - h / self.scale) / 2
            self.ox = min(max(self.ox, -w / self.scale * 0.8), iw - w / self.scale * 0.2)
            self.oy = min(max(self.oy, -h / self.scale * 0.8), ih - h / self.scale * 0.2)
            return w, h

        def _rest_later(self) -> None:
            if self._later is not None:
                self.after_cancel(self._later)
            self._later = self.after(self.REST, self._rest)

        def _rest(self) -> None:
            self._later = None
            if self.winfo_exists():
                self._redraw()

        def _redraw(self, fine: bool = True, room: float = 0.0) -> None:
            """Draw the picture anew: finely, or quickly (while it moves) with ``room`` times the
            view around it on every side.

            A frame is a whole number of screen pixels, and it is taken from exactly the part of
            the picture those pixels show - fractions of a picture pixel included.  So a quick
            frame, a frame that was moved and the fine frame lie on each other to the pixel, and
            nothing twitches when the fine one comes."""
            import math
            if self._later is not None:
                self.after_cancel(self._later)
                self._later = None
            self.delete("all")
            self._item = None
            if self.img is None:
                return
            w, h = self._bounds()
            iw, ih = self.img.size
            mx, my = int(room * w), int(room * h)
            # the frame on the screen (canvas pixels): the picture in view, and the room around it
            sx0, sx1 = max(-mx, math.ceil(-self.ox * self.scale)), min(w + mx, math.floor((iw - self.ox) * self.scale))
            sy0, sy1 = max(-my, math.ceil(-self.oy * self.scale)), min(h + my, math.floor((ih - self.oy) * self.scale))
            if sx1 <= sx0 or sy1 <= sy0:
                return
            size = (sx1 - sx0, sy1 - sy0)
            # ... and the part of the picture it shows
            x0, y0 = self.ox + sx0 / self.scale, self.oy + sy0 / self.scale
            x1, y1 = self.ox + sx1 / self.scale, self.oy + sy1 / self.scale
            level = self._level()
            share, pic = level[0], level[1]
            if fine:
                box = (max(0.0, x0 * share), max(0.0, y0 * share), min(float(pic.width), x1 * share), min(float(pic.height), y1 * share))
                part = pic.resize(size, Image.LANCZOS if self.scale < share else Image.BICUBIC, box=box)
            else:  # (cv2 on an array: a fraction of the time of PIL, and good enough for a picture on the move)
                import cv2
                import numpy as np
                if level[2] is None:
                    level[2] = np.asarray(pic if pic.mode == "RGB" else pic.convert("RGB"))
                step = share / self.scale  # pixels of the copy per screen pixel (between 1 and 2 when the picture is made smaller)
                back = np.float64([[step, 0.0, x0 * share + 0.5 * step - 0.5], [0.0, step, y0 * share + 0.5 * step - 0.5]])
                part = Image.fromarray(cv2.warpAffine(level[2], back, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                      borderMode=cv2.BORDER_REPLICATE))
            self._tk = ImageTk.PhotoImage(part)
            self._item = self.create_image(sx0, sy0, image=self._tk, anchor="nw")
            self._have, self._fine = (x0, y0, x1, y1, self.scale), fine
            if not fine:  # the fine picture, once the mouse rests
                self._rest_later()
            if self.drawn is not None:
                self.drawn()

    class Scrolled(ttk.Frame):
        """A column of controls (``.body``) that is as tall as the place it has while it fits
        there, and scrolls when it does not: a bar appears at its right, the wheel moves it, and
        a control that gets the keyboard is brought into view.

        A window is only as tall as its screen, and the screen a program is given may be 720
        pixels high or less (see ``fit_geometry``).  What is packed one under the other and
        does not fit is simply not there: the last rows of the settings and the button "Render"
        were below the edge of the window, and no way led to them."""

        WHEEL = {"TFrame", "TLabel", "TCheckbutton", "TButton", "TEntry", "Frame", "Label", "Canvas"}  # (not what uses the wheel itself)

        def __init__(self, master, **kw):
            super().__init__(master, **kw)
            self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, height=1,
                                    background=ttk.Style(self).lookup("TFrame", "background") or self.winfo_toplevel().cget("background"))
            self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=self.bar.set)
            self.canvas.pack(side="left", fill="both", expand=True)
            self.body = ttk.Frame(self.canvas)
            self._item = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
            self.scrolls = False  # is there more than can be seen?
            self.canvas.bind("<Configure>", lambda e: self._fit())
            self.body.bind("<Configure>", lambda e: self._fit())

        def _fit(self) -> None:
            need, have = self.body.winfo_reqheight(), self.canvas.winfo_height()
            if (need > have) != self.scrolls:
                self.scrolls = need > have
                if self.scrolls:
                    self.bar.pack(side="right", fill="y")
                else:
                    self.bar.pack_forget()
                    self.canvas.yview_moveto(0.0)
            w = self.canvas.winfo_width()
            self.canvas.itemconfigure(self._item, width=w, height=max(need, have))
            self.canvas.configure(scrollregion=(0, 0, w, max(need, have)))

        def ready(self) -> None:
            """Call when everything is in ``body``: the wheel and the keyboard then move the column."""
            def each(w):
                yield w
                for c in w.winfo_children():
                    yield from each(c)
            for w in each(self.body):
                if w.winfo_class() in self.WHEEL and not isinstance(w, ImageView):
                    w.bind("<MouseWheel>", self._wheel, add="+")
                w.bind("<FocusIn>", lambda e, w=w: self.see(w), add="+")
            self.canvas.bind("<MouseWheel>", self._wheel, add="+")

        def _wheel(self, e) -> None:
            if self.scrolls:
                self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")

        def see(self, w) -> None:
            """Scroll so that the control ``w`` can be seen."""
            if not self.scrolls:
                return
            self.update_idletasks()
            top = w.winfo_rooty() - self.body.winfo_rooty()
            total, have = max(1, self.body.winfo_height()), self.canvas.winfo_height()
            first = self.canvas.yview()[0] * total
            if top < first:
                self.canvas.yview_moveto(max(0.0, (top - 4) / total))
            elif top + w.winfo_height() > first + have:
                self.canvas.yview_moveto(min(1.0, (top + w.winfo_height() + 4 - have) / total))

    class Wrap(ttk.Frame):
        """A row of controls that goes on in a second row when it is too long for the window.

        ``put(control)`` adds one at the left end, ``put(control, right=True)`` one of those
        that stand at the right end; ``before``: pixels of room in front of it.  While all of
        them fit the row looks as a packed row does.  (Packed, the controls that came last were
        simply not there in a narrow window: "Open file" and "Open folder" over a rendered page
        on a screen of 1280 pixels, "Format" over the text.)"""

        def __init__(self, master, **kw):
            super().__init__(master, **kw)
            self._items: list = []  # (control, at the right end?, room before it)
            self._laid = None
            self.bind("<Configure>", lambda e: self._lay(e.width))

        def put(self, w, right: bool = False, before: int = 0):
            self._items.append((w, right, before))
            self._laid = None
            # (it asks for the room of its one row, as a packed row does - it takes less)
            self.configure(width=sum(i.winfo_reqwidth() + (b if k else 0) for k, (i, _, b) in enumerate(self._items)),
                           height=max(i.winfo_reqheight() for i, _, _ in self._items))
            return w

        def _lay(self, width: int) -> None:
            items = [i for i in self._items if not i[1]] + [i for i in self._items if i[1]]
            sizes = tuple((w.winfo_reqwidth(), w.winfo_reqheight()) for w, _, _ in items)
            if self._laid == (width, sizes) or not items:
                return
            self._laid = (width, sizes)
            def flow(some) -> list:
                rows, used = [[]], 0
                for item, rw in some:
                    need = rw + (item[2] if rows[-1] else 0)
                    if rows[-1] and used + need > width:
                        rows.append([])
                        used, need = 0, rw
                    rows[-1].append((item, rw))
                    used += need
                return rows

            def long(row) -> int:
                return sum(rw + (item[2] if k else 0) for k, (item, rw) in enumerate(row))

            sized = [(item, rw) for item, (rw, _) in zip(items, sizes)]
            first, last = [s for s in sized if not s[0][1]], [s for s in sized if s[0][1]]
            rows = flow(first) if first else []
            if last and rows and long(rows[-1] + last) <= width:
                rows[-1] = rows[-1] + last  # (all of the right end beside the last of the left)
            elif last:
                rows += flow(last)  # (... or in a row of their own: they stay together)
            y = 0
            for row in rows:
                high = max(w.winfo_reqheight() for (w, _, _), _ in row)
                total = sum(rw + (before if k else 0) for k, ((_, _, before), rw) in enumerate(row))
                x = 0
                pushed = False
                for k, ((w, right, before), rw) in enumerate(row):
                    if k:
                        x += before
                    if right and not pushed:
                        x += max(0, width - total)  # (the ones of the right end stand at the right end)
                        pushed = True
                    tall = high if w.winfo_class() == "TSeparator" else w.winfo_reqheight()
                    w.place(x=x, y=y + (high - tall) // 2, width=rw, height=tall)
                    x += rw
                y += high + (3 if row is not rows[-1] else 0)
            if int(self.winfo_reqheight()) != y:
                self.configure(height=y)

    class App:
        def __init__(self, root: tk.Tk):
            self.root = root
            self.session = Session()
            self.settings = load_settings()
            self.file: Path | None = None
            self.pages: list[Path] = []
            self.outputs: list[Path] = []
            self.shown = 0
            self.busy = False
            self.jobs: queue.Queue = queue.Queue()
            self.started = 0.0
            root.title("Handwriter")
            screen = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(fit_geometry(self.settings.get("geometry", "1500x900"), *screen))
            root.minsize(*least_size(1000, 600, *screen))
            root.protocol("WM_DELETE_WINDOW", self.close)
            self.ImageView = ImageView  # (the window "Libraries" shows its pictures with the same view)
            self.Scrolled = Scrolled  # (... and its columns of controls scroll the same way)
            self.library_window = None
            self._build()
            self._restore()
            root.after(100, self._poll)

        # ---- layout
        def _build(self) -> None:
            root = self.root
            style = ttk.Style(root)
            if "vista" in style.theme_names():
                style.theme_use("vista")
            style.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)
            panes = ttk.PanedWindow(root, orient="horizontal")
            panes.pack(fill="both", expand=True)

            def divider(e, done=[]):  # noqa: B006  (once, when the window has its size)
                if not done and e.width > 2 * SPLIT_LEAST:
                    done.append(True)
                    panes.after_idle(lambda: panes.sashpos(0, max(SPLIT_LEAST, e.width // 2 - SPLIT_LEFT)))
            panes.bind("<Configure>", divider, add="+")

            # -- left: the solution
            left = ttk.Frame(panes, padding=6)
            panes.add(left, weight=1)
            bar = Wrap(left)
            bar.pack(fill="x")
            for k, (label, cmd) in enumerate((("Open…", self.open_file), ("Save", self.save), ("Save as…", self.save_as))):
                bar.put(ttk.Button(bar, text=label, command=cmd), before=4 if k else 0)
            bar.put(ttk.Separator(bar, orient="vertical"), before=10)
            bar.put(ttk.Button(bar, text="Check  (F5)", command=self.check), before=6)
            bar.put(ttk.Button(bar, text="Format", command=lambda: self._open_doc("FORMAT.md")), right=True, before=8)
            bar.put(ttk.Button(bar, text="Copy converter prompt", command=self.copy_prompt), right=True, before=4)
            self.file_label = ttk.Label(left, text="(new solution)", foreground="#555")
            self.file_label.pack(fill="x", pady=(6, 2))

            split = ttk.PanedWindow(left, orient="vertical")
            split.pack(fill="both", expand=True)
            edit = ttk.Frame(split)
            split.add(edit, weight=4)
            self.gutter = tk.Canvas(edit, width=46, background="#f0f0f0", highlightthickness=0)
            self.gutter.pack(side="left", fill="y")
            scroll = ttk.Scrollbar(edit, orient="vertical")
            scroll.pack(side="right", fill="y")
            self.text = tk.Text(edit, wrap="word", undo=True, font=("Consolas", 11), padx=6, pady=4,
                                yscrollcommand=lambda a, b: (scroll.set(a, b), self._numbers()))
            self.text.pack(side="left", fill="both", expand=True)
            scroll.configure(command=self.text.yview)
            self.text.tag_configure("error", background="#ffd6d6")
            self.text.tag_configure("warning", background="#fff1c2")
            self.text.tag_configure("here", background="#cfe3ff")
            self.text.bind("<<Modified>>", self._modified)
            self.text.bind("<Configure>", lambda e: self._numbers())
            self.text.bind("<KeyRelease>", lambda e: self._numbers())

            below = ttk.Frame(split)
            split.add(below, weight=1)
            self.check_label = ttk.Label(below, text="Not checked yet.")
            self.check_label.pack(fill="x", pady=(4, 2))
            self.rows = ttk.Treeview(below, columns=("line", "kind", "message"), show="headings", height=6)
            for col, title, width, stretch in (("line", "line", 50, False), ("kind", "", 70, False), ("message", "what", 600, True)):
                self.rows.heading(col, text=title)
                self.rows.column(col, width=width, stretch=stretch, anchor="e" if col == "line" else "w")
            self.rows.tag_configure("error", foreground="#b00020")
            self.rows.tag_configure("warning", foreground="#8a6100")
            self.rows.tag_configure("note", foreground="#444")
            rs = ttk.Scrollbar(below, orient="vertical", command=self.rows.yview)
            self.rows.configure(yscrollcommand=rs.set)
            self.detail = ttk.Label(below, text="", foreground="#333", wraplength=600, justify="left")
            self.detail.pack(side="bottom", fill="x", pady=(3, 0))
            below.bind("<Configure>", lambda e: self.detail.configure(wraplength=max(200, e.width - 24)))
            rs.pack(side="right", fill="y")
            self.rows.pack(fill="both", expand=True)
            self.rows.bind("<<TreeviewSelect>>", self._goto)

            # -- right: pages, result, report
            right = ttk.Frame(panes, padding=6)
            panes.add(right, weight=1)
            lib_row = ttk.Frame(right)
            lib_row.pack(fill="x", pady=(0, 6))
            ttk.Label(lib_row, text="Handwriting:").pack(side="left")
            self.library_label = ttk.Label(lib_row, text="", font=("Segoe UI", 10, "bold"))
            self.library_label.pack(side="left", padx=6)
            ttk.Button(lib_row, text="Libraries...", command=self.open_libraries).pack(side="right")
            self.library_hint = ttk.Label(lib_row, text="", foreground="#555")
            self.library_hint.pack(side="right", padx=8)
            self.tabs = ttk.Notebook(right)
            self.tabs.pack(fill="both", expand=True)

            t1 = ttk.Frame(self.tabs, padding=8)
            self.tabs.add(t1, text="  Pages  ")
            # The row with "Render" first, at the foot of the tab: it is there whatever the height
            # of the window.  Everything else lies in a column over it that scrolls when the
            # window is too low for it (a screen with a display scale of 150 % leaves a program
            # 650 pixels of height): the preview gives way first, down to ``PREVIEW_LEAST``.
            go = ttk.Frame(t1)
            go.pack(side="bottom", fill="x", pady=(10, 0))
            self.go = ttk.Button(go, text="Render  (F9)", style="Go.TButton", command=self.render)
            self.go.pack(side="left")
            self.progress = ttk.Progressbar(go, mode="indeterminate", length=180)
            self.progress.pack(side="left", padx=10)
            self.status = ttk.Label(go, text="")
            self.status.pack(side="left", fill="x", expand=True)
            self.page_settings = Scrolled(t1)
            self.page_settings.pack(fill="both", expand=True)
            t1 = self.page_settings.body
            ttk.Label(t1, text="Page photos, in the order they are written on:").pack(anchor="w")
            row = ttk.Frame(t1)
            row.pack(fill="x", pady=4)
            self.page_list = tk.Listbox(row, height=5, activestyle="none", exportselection=False, font=("Segoe UI", 10))
            self.page_list.pack(side="left", fill="x", expand=True)
            self.page_list.bind("<<ListboxSelect>>", lambda e: self._preview())
            col = ttk.Frame(row)
            col.pack(side="left", padx=(6, 0))
            for label, cmd in (("Add…", self.add_pages), ("Remove", self.remove_page), ("Up", lambda: self.move_page(-1)),
                               ("Down", lambda: self.move_page(1))):
                ttk.Button(col, text=label, command=cmd, width=9).pack(pady=1)
            self.preview = ImageView(t1, height=PREVIEW_LEAST)
            self.preview.pack(fill="both", expand=True, pady=6)

            opts = ttk.Frame(t1)
            opts.pack(fill="x")
            opts.columnconfigure(1, weight=1)
            ttk.Label(opts, text="Name").grid(row=0, column=0, sticky="w", pady=2)
            self.name = tk.StringVar()
            ttk.Entry(opts, textvariable=self.name).grid(row=0, column=1, columnspan=2, sticky="ew", padx=6)
            ttk.Label(opts, text="Seed").grid(row=1, column=0, sticky="w", pady=2)
            self.seed = tk.StringVar()
            ttk.Entry(opts, textvariable=self.seed, width=14).grid(row=1, column=1, sticky="w", padx=6)
            ttk.Label(opts, text="empty = a different page every time; the same number = the same page",
                      foreground="#555").grid(row=1, column=1, sticky="w", padx=(120, 0))
            ttk.Button(opts, text="Clear", width=7, command=lambda: self.seed.set("")).grid(row=1, column=2, sticky="e")
            ttk.Label(opts, text="Save to").grid(row=2, column=0, sticky="w", pady=2)
            self.out = tk.StringVar(value=str(ROOT / "out" / "renders"))
            ttk.Entry(opts, textvariable=self.out).grid(row=2, column=1, sticky="ew", padx=6)
            ttk.Button(opts, text="…", width=7, command=self.choose_out).grid(row=2, column=2, sticky="e")
            ttk.Label(opts, text="Slips").grid(row=3, column=0, sticky="w", pady=2)
            self.slips = tk.StringVar(value=slips_choice("off"))
            ttk.Combobox(opts, textvariable=self.slips, values=[c for c, _ in SLIP_CHOICES], state="readonly",
                         width=22).grid(row=3, column=1, sticky="w", padx=6)
            ttk.Label(opts, text="crossed-out words and numbers, letters gone over twice",
                      foreground="#555").grid(row=3, column=1, sticky="w", padx=(200, 0))
            ttk.Label(opts, text="Paper").grid(row=4, column=0, sticky="w", pady=2)
            self.show_through = tk.BooleanVar(value=False)
            ttk.Checkbutton(opts, text="writing shows through from the other side of the leaf",
                            variable=self.show_through).grid(row=4, column=1, sticky="w", padx=6)
            ttk.Label(opts, text="Filter").grid(row=5, column=0, sticky="w", pady=2)
            self.camera_filter = tk.BooleanVar(value=False)
            ttk.Checkbutton(opts, text="camera filter: the ink sharpened and coloured as the phone does it (experimental)",
                            variable=self.camera_filter).grid(row=5, column=1, sticky="w", padx=6)
            ttk.Label(opts, text="Letters").grid(row=6, column=0, sticky="w", pady=2)
            shapes = ttk.Frame(opts)
            shapes.grid(row=6, column=1, sticky="w", padx=6)
            self.deform = tk.BooleanVar(value=False)
            ttk.Checkbutton(shapes, text="no two the same: every letter and word bent a little",
                            variable=self.deform, command=self._deform_shown).pack(side="left")
            self.deform_strength = tk.DoubleVar(value=DEFORM_USUAL)
            self.deform_scale = ttk.Scale(shapes, from_=DEFORM_RANGE[0], to=DEFORM_RANGE[1], orient="horizontal", length=150,
                                          variable=self.deform_strength, command=lambda _v: self._deform_shown())
            self.deform_scale.pack(side="left", padx=(12, 6))
            self.deform_label = ttk.Label(shapes, text="", foreground="#555", width=DEFORM_LABEL)
            self.deform_label.pack(side="left")
            self._deform_shown()
            ttk.Label(opts, text="Spaces").grid(row=7, column=0, sticky="w", pady=2)
            spaces = ttk.Frame(opts)
            spaces.grid(row=7, column=1, sticky="w", padx=6)
            ttk.Label(spaces, text="the room between words").pack(side="left")
            self.word_space = tk.DoubleVar(value=SPACE_USUAL)
            self.space_scale = ttk.Scale(spaces, from_=SPACE_RANGE[0], to=SPACE_RANGE[1], orient="horizontal", length=150,
                                         variable=self.word_space, command=lambda _v: self._space_shown())
            self.space_scale.pack(side="left", padx=(12, 6))
            self.space_label = ttk.Label(spaces, text="", foreground="#555", width=SPACE_LABEL)
            self.space_label.pack(side="left")
            self._space_shown()
            self.page_settings.ready()

            t2 = ttk.Frame(self.tabs, padding=8)
            self.tabs.add(t2, text="  Result  ")
            nav = Wrap(t2)
            nav.pack(fill="x", pady=(0, 6))
            nav.put(ttk.Button(nav, text="◀", width=3, command=lambda: self.show_page(self.shown - 1)))
            self.page_label = nav.put(ttk.Label(nav, text="no pages yet", width=22, anchor="center"))
            nav.put(ttk.Button(nav, text="▶", width=3, command=lambda: self.show_page(self.shown + 1)))
            nav.put(ttk.Button(nav, text="Whole page", command=lambda: self.result.whole()), before=12)
            nav.put(ttk.Button(nav, text="Actual size", command=lambda: self.result.actual()), before=2)
            self.inspect = tk.BooleanVar(value=False)
            nav.put(ttk.Checkbutton(nav, text="Inspect: click a letter to see where it comes from", variable=self.inspect), before=14)
            nav.put(ttk.Button(nav, text="Open file", command=self.open_output), right=True, before=8)
            nav.put(ttk.Button(nav, text="Open folder", command=self.open_folder), right=True, before=4)
            self.result = ImageView(t2)
            self.result.pack(fill="both", expand=True)
            self.result.bind("<ButtonPress-1>", lambda e: setattr(self, "_down", (e.x, e.y)), add="+")
            self.result.bind("<ButtonRelease-1>", self._inspect, add="+")
            self.rendered = None  # the last RenderResult and the photos it was written on (for Inspect)
            self.rendered_on: list[Path] = []
            ttk.Label(t2, text="wheel: zoom    drag: move    double click: whole page", foreground="#555").pack(anchor="w", pady=(4, 0))

            t3 = ttk.Frame(self.tabs, padding=8)
            self.tabs.add(t3, text="  Report  ")
            rep_scroll = ttk.Scrollbar(t3, orient="vertical")
            rep_scroll.pack(side="right", fill="y")
            self.report = tk.Text(t3, wrap="word", font=("Consolas", 10), state="disabled", padx=6, pady=4,
                                  yscrollcommand=rep_scroll.set)
            self.report.pack(fill="both", expand=True)
            rep_scroll.configure(command=self.report.yview)

            root.bind("<F5>", lambda e: self.check())
            root.bind("<F9>", lambda e: self.render())
            root.bind("<Control-o>", lambda e: self.open_file())
            root.bind("<Control-s>", lambda e: self.save())
            root.bind_all("<Control-KeyPress>", self._control_key)
            self.menu = tk.Menu(root, tearoff=False)
            for label, event in (("Cut", "<<Cut>>"), ("Copy", "<<Copy>>"), ("Paste", "<<Paste>>")):
                self.menu.add_command(label=label, command=lambda ev=event: self._menu_do(ev))
            self.menu.add_separator()
            self.menu.add_command(label="Select all", command=lambda: self._select_all(self._menu_for))
            self._menu_for = self.text
            for cls in ("Text", "TEntry", "Entry"):
                root.bind_class(cls, "<Button-3>", self._popup)

        # ---- keys and the right mouse button in the text fields
        def _control_key(self, e):
            """Ctrl+V, C, X, A, Z, Y, S, O by the KEY that is pressed, whatever the keyboard layout.
            Tk knows its shortcuts by the letter the key types: with a Ukrainian layout Ctrl+V types
            «м», no shortcut is found and nothing is pasted.  (Windows gives the key's own code.)"""
            if not sys.platform.startswith("win"):
                return None
            key = KEYS.get(e.keycode)
            if key is None:
                return None
            if e.keysym.lower() == key and key not in ("a",):
                return None  # a Latin layout: Tk's own shortcut does it
            w = e.widget
            if key == "s":
                self.save()
            elif key == "o":
                self.open_file()
            elif key == "a":
                self._select_all(w)
            elif isinstance(w, (tk.Text, tk.Entry, ttk.Entry)):
                w.event_generate({"v": "<<Paste>>", "c": "<<Copy>>", "x": "<<Cut>>", "z": "<<Undo>>", "y": "<<Redo>>"}[key])
            return "break"

        @staticmethod
        def _select_all(w) -> None:
            if isinstance(w, tk.Text):
                w.tag_add("sel", "1.0", "end-1c")
            elif isinstance(w, (tk.Entry, ttk.Entry)):
                w.selection_range(0, "end")

        def _popup(self, e) -> None:
            self._menu_for = e.widget
            e.widget.focus_set()
            self.menu.tk_popup(e.x_root, e.y_root)

        def _menu_do(self, event: str) -> None:
            self._menu_for.event_generate(event)

        # ---- the solution text
        def _title(self) -> None:
            name = self.file.name if self.file else "new solution"
            self.root.title(f"{'*' if self.text.edit_modified() else ''}{name} — Handwriter")
            self.file_label.configure(text=str(self.file) if self.file else "(new solution — not saved)")

        def _modified(self, _e=None) -> None:
            self._title()
            self._numbers()

        def _numbers(self) -> None:
            g = self.gutter
            g.delete("all")
            i = self.text.index("@0,0")
            while True:
                info = self.text.dlineinfo(i)
                if info is None:
                    break
                g.create_text(40, info[1] + 2, anchor="ne", text=i.split(".")[0], fill="#888", font=("Consolas", 10))
                i = self.text.index(f"{i}+1line")
                if int(i.split(".")[0]) > int(self.text.index("end-1c").split(".")[0]) or info[1] > self.text.winfo_height():
                    break

        def content(self) -> str:
            return self.text.get("1.0", "end-1c")

        def set_content(self, text: str) -> None:
            self.text.delete("1.0", "end")
            self.text.insert("1.0", text)
            self.text.edit_reset()
            self.text.edit_modified(False)
            self._clear_marks()
            self._title()
            self._numbers()

        def _may_discard(self) -> bool:
            if not self.text.edit_modified():
                return True
            answer = messagebox.askyesnocancel("Handwriter", "The solution has changes that are not saved. Save them?")
            if answer is None:
                return False
            return self.save() if answer else True

        def open_file(self, path: Path | None = None) -> None:
            if path is None:
                if not self._may_discard():
                    return
                start = self.file.parent if self.file else ROOT / "input" / "solutions"
                chosen = filedialog.askopenfilename(title="Open a solution", initialdir=str(start), filetypes=TEXT_TYPES)
                if not chosen:
                    return
                path = Path(chosen)
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as e:
                messagebox.showerror("Handwriter", f"Cannot read {path}:\n{e}")
                return
            self.file = path
            self.set_content(text)
            if not self.name.get().strip() or self.settings.get("name_from_file", True):
                self.name.set(path.stem)

        def save(self) -> bool:
            if self.file is None:
                return self.save_as()
            try:
                self.file.write_text(self.content() + "\n", encoding="utf-8", newline="\n")
            except OSError as e:
                messagebox.showerror("Handwriter", f"Cannot write {self.file}:\n{e}")
                return False
            self.text.edit_modified(False)
            self._title()
            return True

        def save_as(self) -> bool:
            start = self.file.parent if self.file else ROOT / "input" / "solutions"
            chosen = filedialog.asksaveasfilename(title="Save the solution", initialdir=str(start), defaultextension=".txt",
                                                  filetypes=TEXT_TYPES)
            if not chosen:
                return False
            self.file = Path(chosen)
            if not self.name.get().strip():
                self.name.set(self.file.stem)
            return self.save()

        def copy_prompt(self) -> None:
            try:
                prompt = (ROOT / "CONVERTER_PROMPT.md").read_text(encoding="utf-8")
            except OSError as e:
                messagebox.showerror("Handwriter", str(e))
                return
            self.root.clipboard_clear()
            self.root.clipboard_append(prompt)
            self.status.configure(text="Converter prompt copied: paste it, with your solution, into any AI model.")
            messagebox.showinfo("Handwriter", "The converter prompt is on the clipboard.\n\nPaste it into any AI model "
                                "together with your solution; paste the answer here as the solution text.")

        def _open_doc(self, name: str) -> None:
            try:
                open_path(ROOT / name)
            except OSError as e:
                messagebox.showerror("Handwriter", str(e))

        # ---- checking
        def _clear_marks(self) -> None:
            for tag in ("error", "warning", "here"):
                self.text.tag_remove(tag, "1.0", "end")

        def show_checked(self, res: Checked) -> None:
            self._clear_marks()
            self.rows.delete(*self.rows.get_children())
            self.detail.configure(text="")
            for r in res.rows:
                self.rows.insert("", "end", values=(r.line or "", r.kind, r.message), tags=(r.kind,))
                if r.line and r.kind in ("error", "warning"):
                    self.text.tag_add(r.kind, f"{r.line}.0", f"{r.line}.end+1c")
            self.text.tag_raise("error")
            self.check_label.configure(text=res.summary, foreground="#1b6e1b" if res.ok else "#b00020")

        def check(self) -> None:
            if self.busy:
                return
            text = self.content()
            if not text.strip():
                self.check_label.configure(text="There is no solution text yet.", foreground="#b00020")
                return
            self._work("Checking…", lambda: ("checked", self.session.check(text)))

        def _goto(self, _e=None) -> None:
            sel = self.rows.selection()
            if not sel:
                return
            line, _, message = self.rows.item(sel[0], "values")[:3]
            self.detail.configure(text=message)  # (the whole of it: the list shows one line)
            if not str(line).isdigit():
                return
            self.text.tag_remove("here", "1.0", "end")
            self.text.tag_add("here", f"{line}.0", f"{line}.end+1c")
            self.text.tag_raise("here")
            self.text.see(f"{line}.0")
            self.text.mark_set("insert", f"{line}.0")
            self.text.focus_set()

        # ---- pages
        def _list_pages(self, select: int | None = None) -> None:
            self.page_list.delete(0, "end")
            for i, p in enumerate(self.pages, start=1):
                self.page_list.insert("end", f" {i}.  {p.name}    ({p.parent})")
            if self.pages:
                k = min(max(select if select is not None else 0, 0), len(self.pages) - 1)
                self.page_list.selection_set(k)
            self._preview()

        def _selected(self) -> int | None:
            sel = self.page_list.curselection()
            return int(sel[0]) if sel else None

        def _preview(self) -> None:
            k = self._selected()
            if k is None or not self.pages:
                self.preview.show(None)
                return
            try:
                img = photo_image(self.pages[k])
                img.thumbnail((1400, 1400))
                self.preview.show(img)
            except Exception as e:  # noqa: BLE001  (a file that is no photo)
                self.preview.show(None)
                self.status.configure(text=f"Cannot show {self.pages[k].name}: {e}")

        def add_pages(self) -> None:
            start = self.pages[-1].parent if self.pages else ROOT / "input" / "blank"
            chosen = filedialog.askopenfilenames(title="Photos of the pages to write on", initialdir=str(start), filetypes=PHOTO_TYPES)
            if chosen:
                self.pages.extend(Path(c) for c in chosen)
                self._list_pages(len(self.pages) - 1)

        def remove_page(self) -> None:
            k = self._selected()
            if k is not None:
                del self.pages[k]
                self._list_pages(k)

        def move_page(self, step: int) -> None:
            k = self._selected()
            if k is None or not 0 <= k + step < len(self.pages):
                return
            self.pages[k], self.pages[k + step] = self.pages[k + step], self.pages[k]
            self._list_pages(k + step)

        def choose_out(self) -> None:
            chosen = filedialog.askdirectory(title="Folder for the written pages", initialdir=self.out.get() or str(ROOT))
            if chosen:
                self.out.set(chosen)

        # ---- rendering
        def render(self) -> None:
            if self.busy:
                return
            text = self.content()
            if not text.strip():
                messagebox.showwarning("Handwriter", "There is no solution text yet.")
                return
            if not self.pages:
                messagebox.showwarning("Handwriter", "Add at least one page photo to write on.")
                return
            try:
                seed = parse_seed(self.seed.get())
            except ValueError as e:
                messagebox.showwarning("Handwriter", str(e))
                return
            pages, out, name = list(self.pages), Path(self.out.get().strip() or ROOT / "out" / "renders"), self.name.get().strip()
            self.rendered, self.rendered_on = None, list(pages)
            slips = slips_level(self.slips.get())
            through = bool(self.show_through.get())
            filtered = bool(self.camera_filter.get())
            bent = deform_amount(self.deform.get(), self.deform_strength.get())
            wide = space_percent(self.word_space.get()) / 100.0

            def job():
                checked = self.session.check(text)
                if not checked.ok:
                    return "checked", checked
                return "rendered", (checked, self.session.render(text, pages, out, seed, name, slips, through, filtered,
                                                                 bent, wide))
            self._work("Writing… about a minute per page", job)

        def _work(self, what: str, job) -> None:
            self.busy = True
            self.started = time.time()
            self.what = what
            self.go.state(["disabled"])
            self.progress.start(12)
            self.status.configure(text=what)

            def run():
                try:
                    self.jobs.put(job())
                except Exception as e:  # noqa: BLE001  (shown to the user, with its kind)
                    self.jobs.put(("failed", f"{type(e).__name__}: {e}"))
            threading.Thread(target=run, daemon=True).start()

        def _poll(self) -> None:
            try:
                kind, data = self.jobs.get_nowait()
            except queue.Empty:
                if self.busy:
                    self.status.configure(text=f"{self.what}   {int(time.time() - self.started)} s")
            else:
                took = time.time() - self.started
                self.busy = False
                self.progress.stop()
                self.go.state(["!disabled"])
                if kind == "failed":
                    self.status.configure(text="Failed.")
                    messagebox.showerror("Handwriter", str(data))
                elif kind == "checked":
                    self.show_checked(data)
                    self.status.configure(text="" if data.ok else "The solution has errors: nothing was written.")
                elif kind == "rendered":
                    self.show_checked(data[0])
                    self.show_rendered(data[1], took)
            self.root.after(150, self._poll)

        def _inspect(self, e) -> None:
            """A click (not a drag) on the rendered page while Inspect is ticked: what stands there?"""
            down = getattr(self, "_down", None)
            if not self.inspect.get() or down is None or abs(e.x - down[0]) + abs(e.y - down[1]) > 4:
                return
            res = self.rendered
            if res is None or self.result.img is None or not self.rendered_on or self.shown >= len(res.pages):
                self.status.configure(text="Inspect works on a page rendered in this session: render first.")
                return
            from . import gui_library, review
            from .ink import PPC
            from .pipeline import page_geometry
            x, y = self.result.ox + e.x / self.result.scale, self.result.oy + e.y / self.result.scale
            try:
                geom = page_geometry(self.rendered_on[self.shown % len(self.rendered_on)])
                u, v = (float(t) for t in geom.grid.to_page(x, y))
            except Exception as err:  # noqa: BLE001
                self.status.configure(text=f"Inspect: this place cannot be found on the page ({err}).")
                return
            hits = review.inks_at(res.pages[self.shown], u, v, PPC)
            if not hits:
                self.status.configure(text="Inspect: nothing is written at this place.")
                return
            gui_library.inspect_dialog(self, hits[0])

        def show_rendered(self, res, took: float) -> None:
            self.outputs = list(res.outputs)
            self.rendered = res
            self.seed.set(str(res.seed))  # (the same number writes the same page again)
            text = res.summary() + res.slips_list() + res.pieces()
            self.report.configure(state="normal")
            self.report.delete("1.0", "end")
            self.report.insert("1.0", text)
            self.report.configure(state="disabled")
            bad = list(res.overflow) + [p for p in res.problems if "cannot write" in p]
            self.status.configure(text=f"Done in {int(took)} s: {len(self.outputs)} page(s), seed {res.seed}."
                                  + ("  SOMETHING DID NOT FIT - see Report." if bad else ""))
            if self.outputs:
                self.show_page(0)
                self.tabs.select(1)
            if res.overflow:
                messagebox.showwarning("Handwriter", "Not everything could be written:\n\n" + "\n".join(res.overflow[:8]))
                self.tabs.select(2)
            else:
                notes = after_render_notes(res, len(self.outputs), len(self.pages))
                if notes:
                    messagebox.showinfo("Handwriter", notes)

        def show_page(self, k: int) -> None:
            if not self.outputs:
                return
            self.shown = min(max(k, 0), len(self.outputs) - 1)
            path = self.outputs[self.shown]
            try:
                self.result.show(photo_image(path))
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Handwriter", f"Cannot show {path}:\n{e}")
                return
            self.page_label.configure(text=f"page {self.shown + 1} of {len(self.outputs)}   {path.name}")

        def open_output(self) -> None:
            if self.outputs:
                open_path(self.outputs[self.shown])

        def open_folder(self) -> None:
            folder = self.outputs[0].parent if self.outputs else Path(self.out.get())
            if folder.exists():
                open_path(folder)

        # ---- remembering where things were
        def _restore(self) -> None:
            s = self.settings
            self.pages = [Path(p) for p in s.get("pages", []) if Path(p).exists()]
            if s.get("out"):
                self.out.set(s["out"])
            self.seed.set(s.get("seed", ""))
            self.name.set(s.get("name", ""))
            self.slips.set(slips_choice(s.get("slips", "off")))
            self.show_through.set(s.get("show_through") is True)
            self.camera_filter.set(s.get("filter") is True)
            self.deform.set(s.get("deform") is True)
            self.deform_strength.set(deform_stored(s))
            self._deform_shown()
            self.word_space.set(space_percent(s.get("word_space", SPACE_USUAL)))
            self._space_shown()
            self._library_shown()
            self._list_pages()
            last = s.get("file")
            if last and Path(last).exists():
                self.open_file(Path(last))
                self.name.set(s.get("name") or Path(last).stem)
            else:
                self._title()

        def open_libraries(self) -> None:
            from . import gui_library
            gui_library.open_window(self)

        def library_changed(self) -> None:
            """Another library is the current one, or it was built anew: what is loaded is forgotten."""
            self.session._lib = None
            self._library_shown()

        def _library_shown(self) -> None:
            from . import libraries, places
            place = places.find()
            if place is None:
                self.library_label.configure(text="no library yet")
                self.library_hint.configure(text="make one from your own handwriting:")
            elif not place.built:
                self.library_label.configure(text=place.name)
                self.library_hint.configure(text="not built yet:")
            else:
                info = libraries.summary(place)
                self.library_label.configure(text=place.name)
                self.library_hint.configure(text=f"{info['glyphs']} glyphs")

        def _deform_shown(self) -> None:
            """The slider says what it is set to, and is only alive while the option is on."""
            on = bool(self.deform.get())
            self.deform_scale.state(["!disabled"] if on else ["disabled"])
            self.deform_label.config(text=deform_text(self.deform_strength.get()) if on else "")

        def _space_shown(self) -> None:
            """The slider "Word spacing" says what it is set to."""
            self.space_label.config(text=space_text(self.word_space.get()))

        def close(self) -> None:
            if self.busy and not messagebox.askokcancel("Handwriter", "A page is being written. Close anyway?"):
                return
            if not self._may_discard():
                return
            save_settings({"file": str(self.file) if self.file else "", "pages": [str(p) for p in self.pages],
                           "out": self.out.get(), "seed": self.seed.get(), "name": self.name.get(),
                           "slips": slips_level(self.slips.get()), "show_through": bool(self.show_through.get()),
                           "filter": bool(self.camera_filter.get()),
                           "deform": bool(self.deform.get()), "deform_level": deform_strength(self.deform_strength.get()),
                           "word_space": space_percent(self.word_space.get()),
                           "geometry": self.root.geometry()})
            self.root.destroy()

    # Tk reads some forty small files of its own as it starts.  When something else has one of
    # them open at that instant (a second window starting, a virus scanner) Windows now and then
    # says "no such file", and Tk gives up with "Can't find a usable init.tcl / tk.tcl" - one
    # start in ten when four windows started together.  A moment later the file is there.
    for attempt in range(4):
        try:
            root = tk.Tk()
            break
        except tk.TclError as e:
            if attempt == 3 or "usable" not in str(e):
                raise
            time.sleep(0.2 * (attempt + 1))
    return root, App(root)


def main() -> int:
    root, _ = create()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
