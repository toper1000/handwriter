"""The two review tabs of the window "Libraries" (``handwriter/gui_library.py``):

  RowsTab     the rows of a written page as the program understands them; the user says what a
              row really holds, leaves it out, or moves pieces of ink between its symbols
  GlyphsTab   every glyph of the built library; the user forbids one, edits its ink (draws what
              is missing, erases what does not belong), forbids single letters of a written word

Both only call ``making`` / ``fixing`` / ``review``; what they record is applied when the library
is built again - the cuts of a written word's letters at once (``LettersDialog``).
"""
from __future__ import annotations

import copy
import sys
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from . import fixing, glyphedit, guidetext, making, review
from .symbols import BY_LABEL

LEAVE_OUT, USE_AGAIN = "Leave this row out", "Use this row again"  # what the one button of the tab Rows says
IS_RIGHT, TAKE_BACK = "This row is right", "Take that back"  # ... and the one beside what the program doubts
WRITTEN, TEMPLATE_ROW = "Really written:", "This is template row (number):"  # the field: on a page of words, of symbols
DOUBT, CALM = "#b05a00", "#444"  # the colour of a doubt, and of what is only said
# what is said of cuts of a word's letters that only a build can put into the library
NEEDS_BUILD = "They count after the next Build library (tab Pages), not before."


@dataclass
class Saved:
    """What the editor of a written word's letters (``LettersDialog``) did when it was closed
    with Save or Take my cuts back - for the window that asked for it."""

    origin: str  # the written word
    cuts: list[int] | None = None  # the cuts saved ([-1]: not taken apart any more); None: they are what they were
    applied: bool | None = None  # are they in the built library already (the next render writes with them)?
    #                              False: only Build library puts them there; None: there was nothing to put
    struck: set[int] = field(default_factory=set)  # its letters that are not reused
    back: bool = False  # the user's cuts were taken back
    ticks: bool = False  # the letters that are not reused are others than before


def show_name(label: str) -> str:
    """How a symbol is named in the list: the sign itself where there is one, and its label."""
    s = BY_LABEL.get(label)
    sign = (s.unicode[:1] if s is not None and s.unicode else "") or (label if len(label) == 1 else "")
    return f"{sign}   {label}" if sign and sign != label else label


class RowsTab:
    def __init__(self, win):
        self.win = win
        tk, ttk = win.tk, win.ttk
        self.page: str | None = None
        self.line: int | None = None
        self.picture = None
        self.picked: int | None = None  # entry of the row that is being corrected
        self.blob = 0  # the piece of ink clicked last
        self.report = None
        self.cutting = False  # the mouse draws a cut
        self.dividing = False  # ... and the page is being divided again (a background job)
        self.fresh: set[int] = set()  # pieces cut off on this page since it was opened: shown in red
        self._line: list[tuple[int, int]] = []
        tab = ttk.Frame(win.tabs, padding=6)
        win.tabs.add(tab, text="  Rows  ")
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Label(top, text="Page").pack(side="left")
        self.pages = ttk.Combobox(top, state="readonly", width=8)
        self.pages.pack(side="left", padx=6)
        self.pages.bind("<<ComboboxSelected>>", lambda e: self._page_picked())
        self.only = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="only the rows to look at", variable=self.only, command=self._fill).pack(side="left", padx=10)
        self.count = ttk.Label(top, text="", foreground="#444")
        self.count.pack(side="left")
        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=(6, 0))
        self.rows = ttk.Treeview(body, columns=("text",), height=12, selectmode="browse")
        self.rows.heading("#0", text="Row")
        self.rows.heading("text", text="What is written there")
        self.rows.column("#0", width=64, stretch=False)
        self.rows.column("text", width=300, stretch=False)
        self.rows.tag_configure("doubt", foreground="#b05a00")
        self.rows.tag_configure("out", foreground="#999")
        self.rows.pack(side="left", fill="y")
        self.rows.bind("<<TreeviewSelect>>", lambda e: self._row_picked())
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        # What the program doubts about the row, and beside it the answer to that: "This row is
        # right" (``making.say_right``; the same button takes it back).  The button is packed
        # first: the words take the room it leaves and wrap there.
        head = ttk.Frame(right)
        head.pack(fill="x")
        self.right_button = ttk.Button(head, text=IS_RIGHT, width=max(len(IS_RIGHT), len(TAKE_BACK)) - 1,
                                       command=self.right_or_not, state="disabled")
        self.right_button.pack(side="right", anchor="n", padx=(8, 0))
        self.why = ttk.Label(head, text="", wraplength=760, justify="left", foreground=DOUBT)
        self.why.pack(side="left", anchor="w")
        self._why, self._head = "", head  # (all the words; the label shows what three lines hold)
        head.bind("<Configure>", lambda e: self._lay_why(e.width))
        # (the picture asks for little and takes what is left: in a low window it gives way, and
        # the entry and the buttons under it stay)
        self.view = win.app.ImageView(right, height=80)
        self.view.pack(fill="both", expand=True, pady=4)
        self.view.bind("<ButtonRelease-1>", self._released, add="+")
        self.view.bind("<ButtonPress-1>", self._pressed, add="+")
        self.view.bind("<B1-Motion>", self._dragged, add="+")
        win.top.bind("<Escape>", lambda e: self._escape(), add="+")
        # every letter, word or symbol of the row by name - also one that has no ink (it has no place in the picture)
        from tkinter import font as tkfont
        self._names_font = tkfont.nametofont("TkDefaultFont").copy()
        self._names_font.configure(size=11)
        self.names = tk.Text(right, height=2, wrap="word", cursor="arrow", relief="flat", borderwidth=0, takefocus=0,
                             background="#f4f4f4", font=self._names_font, spacing1=2, spacing3=2, padx=4)
        self.names.pack(fill="x", pady=(0, 4))
        self.names.configure(state="disabled")
        # The field with its two buttons.  The buttons are packed FIRST, from the right, then the
        # field, the label last: in a narrow window it is the label that loses its end.  (Packed
        # from the left in the order they stand, the last one paid: on a page of symbols - the
        # longer label - "Leave this row out" was 11 px wide in a window of 1093 px, the screen
        # of a laptop at 125 %; found 2026-12-18, ``guifit.BUTTONS``.)
        form = ttk.Frame(right)
        form.pack(fill="x")
        # (one button, two things: a row that is in use can be left out, a row that is left out
        # can be used again - the button says which, ``_row_picked``)
        self.out_button = ttk.Button(form, text=LEAVE_OUT, width=max(len(LEAVE_OUT), len(USE_AGAIN)) - 1, command=self.out_or_back)
        self.out_button.pack(side="right", padx=(6, 0))
        ttk.Button(form, text="Analyse again", command=self.again).pack(side="right")
        self.text = tk.StringVar()
        self.entry = ttk.Entry(form, textvariable=self.text, width=6)
        self.entry.pack(side="right", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self.again())
        self.label = ttk.Label(form, text=WRITTEN)
        self.label.pack(side="left")
        tools = ttk.Frame(right)
        tools.pack(fill="x", pady=(4, 0))
        ttk.Button(tools, text="Not writing", command=self.not_writing).pack(side="right")
        self.undo_button = ttk.Button(tools, text="Undo cut", command=self.undo_cut, state="disabled")
        self.undo_button.pack(side="right", padx=(0, 6))
        self.cut_button = ttk.Button(tools, text="Cut ink", command=lambda: self.cut_mode(not self.cutting))
        self.cut_button.pack(side="right", padx=(0, 6))
        self.picked_label = ttk.Label(tools, text="", foreground="#444", wraplength=380, justify="left")
        self.picked_label.pack(side="left", fill="x")
        # (the label has the room the three buttons leave it)
        tools.bind("<Configure>", lambda e: self.picked_label.configure(wraplength=max(200, e.width - 290)))
        frame, t = win._text(right, height=7)
        frame.pack(fill="x", pady=(6, 0))
        from .gui_library import put_text
        put_text(t, guidetext.ROWS_HELP)

    # ---- what is shown ----------------------------------------------------------------------------
    def refresh(self) -> None:
        place = self.win.place
        pages = making.analysed(place) if place else []
        self.pages.configure(values=pages)
        if self.page not in pages:
            self.page = None
            for p in pages:  # the first page with something to look at
                rep = self.win.reports.get((place.name, p))
                if rep is not None and not rep.ok:
                    self.page = p
                    break
            else:
                self.page = pages[0] if pages else None
        self.pages.set(self.page or "")
        self.report = None
        if self.win.tabs.index("current") == 2:
            self.shown()
        else:
            self.rows.delete(*self.rows.get_children())

    def shown(self) -> None:
        place = self.win.place
        if place is None or self.page is None:
            self.rows.delete(*self.rows.get_children())
            self.view.show(None)
            self.count.configure(text="Nothing analysed yet: add photos and analyse them on the tab Pages.")
            return
        if self.report is None:
            self.report = self.win.reports.get((place.name, self.page))
            if self.report is None:
                try:
                    self.report = making.report(place, self.page)
                except Exception as e:  # noqa: BLE001
                    self.count.configure(text=f"{self.page} cannot be shown: {e}")
                    return
                self.win.reports[(place.name, self.page)] = self.report
        self._fill()

    def _page_picked(self) -> None:
        self.page, self.report, self.line = self.pages.get() or None, None, None
        self.fresh = set()
        self.cut_mode(False)
        self.shown()

    def go_to(self, page: str, line: int) -> None:
        """Show row ``line`` of ``page`` (asked for from a glyph)."""
        place = self.win.place
        if place is None or page not in making.analysed(place):
            self.win.say(f"Page {page} is not one of this library's analysed pages.")
            return
        self.win.tabs.select(2)
        if page != self.page:
            self.fresh = set()
        self.page, self.report, self.line = page, None, line
        self.pages.set(page)
        self.only.set(False)
        self.shown()
        if self.rows.exists(str(line)):
            self.rows.selection_set(str(line))
            self.rows.see(str(line))

    def _fill(self) -> None:
        keep = self.line
        self.rows.delete(*self.rows.get_children())
        if self.report is None:
            return
        doubtful = {r.line for r in self.report.doubtful}
        shown = 0
        for r in self.report.rows:
            if self.only.get() and r.line not in doubtful and r.line != keep:
                continue
            tag = ("out",) if r.text == making.SKIP else (("doubt",) if r.line in doubtful else ())
            text = "(left out)" if r.text == making.SKIP else r.text
            self.rows.insert("", "end", iid=str(r.line), text=f"L{r.line}", values=(text,), tags=tag)
            shown += 1
        n = len(doubtful)
        self.count.configure(text=(f"{n} row{'s' if n != 1 else ''} to look at" if n else "every row of this page was understood")
                             + ("" if not self.report.notes else "   |   " + "; ".join(self.report.words[:2])))
        kids = self.rows.get_children()
        pick = str(keep) if keep is not None and str(keep) in kids else (kids[0] if kids else None)
        if pick:
            self.rows.selection_set(pick)
        else:
            self.line = None
            self.view.show(None)
            self._say_why(None)

    def _row(self):
        for r in self.report.rows if self.report else []:
            if r.line == self.line:
                return r
        return None

    def _row_picked(self) -> None:
        sel = self.rows.selection()
        if not sel:
            return
        line = int(sel[0])
        same = line == self.line
        if not same:
            self.picked, self.blob = None, 0
            self.cut_mode(False)
        self.line = line
        r = self._row()
        words = making.template_page(self.page).part == "words"
        self.label.configure(text=WRITTEN if words else TEMPLATE_ROW)
        if words:
            self.text.set("" if r is None or r.text == making.SKIP else r.text)
        else:
            self.text.set(making.said(self.win.place, self.page).get(line, "").replace(making.SKIP, ""))
        self._say_why(r)
        self.out_button.configure(text=USE_AGAIN if self._left_out() else LEAVE_OUT)
        self._draw(keep_view=same)

    def _lay_why(self, width: int | None = None) -> None:
        """The words beside the button in the room there is, and in three lines at most: the
        picture under them gives way to every line (in a window of 1093 x 550 a doubt of six lines
        left it its least, 80 px)."""
        from tkinter import font as tkfont
        width = width or self._head.winfo_width()
        if width <= 1:  # (the window is not laid out yet: all the words, until it is)
            self.why.configure(text=self._why)
            return
        room = max(200, width - self.right_button.winfo_reqwidth() - 16)
        f = tkfont.nametofont("TkDefaultFont")
        text, most = self._why, 2.75 * room  # (a line that is wrapped loses the end of it)
        if f.measure(text) > most:
            lo, hi = 0, len(text)
            while lo < hi:  # the longest beginning that fits, with the sign that there is more
                mid = (lo + hi + 1) // 2
                if f.measure(text[:mid] + " ...") <= most:
                    lo = mid
                else:
                    hi = mid - 1
            text = text[:lo].rstrip(" ;,") + " ..."
        self.why.configure(text=text, wraplength=room)

    def _say_why(self, r) -> None:
        """What the program doubts about the row shown - in words of the page (``RowReport.words``) -
        and what the button beside it does: a doubted row can be said to be right, a row that was
        said to be right can be doubted again; a row without a doubt, or left out, needs neither."""
        colour = DOUBT
        if r is None or r.text == making.SKIP or (r.ok and not r.right):
            self._why = ""
            self.right_button.configure(text=IS_RIGHT, state="disabled")
        elif r.ok:  # (the user said it is right, and nothing but doubts stood against that)
            was = "; ".join(r.hidden_words)
            self._why, colour = "You said this row is right." + (f"  (The program was not sure: {was})" if was else ""), CALM
            self.right_button.configure(text=TAKE_BACK, state="normal")
        else:
            self._why = "The program is not sure: " + "; ".join(r.words)
            self.right_button.configure(text=TAKE_BACK if r.right else IS_RIGHT, state="normal")
        self.why.configure(foreground=colour)
        self._lay_why()

    def right_or_not(self) -> None:
        """The button beside the doubt: the user looked at the row and it is right as it stands -
        or, on a row he said that of, he takes it back.  Only the report of the page changes
        (``making.say_right``): nothing waits for a build."""
        r = self._row()
        if r is None or self.line is None or self.win.busy or self.dividing or r.text == making.SKIP or (r.ok and not r.right):
            return
        place = self.win.place
        making.say_right(place, self.page, self.line, on=not r.right)
        self.report = making.report(place, self.page)
        self.win.reports[(place.name, self.page)] = self.report
        self._fill()  # (the row stays in the list while it is shown: what was said can be taken back at once)
        self.win._fill_pages()

    def _left_out(self) -> bool:
        """Did the user say that the row shown is not to be used?"""
        return self.line is not None and making.said(self.win.place, self.page).get(self.line) == making.SKIP

    def _draw(self, keep_view: bool = False) -> None:
        if self.line is None or self.dividing:  # (while the page is divided again its file is being written)
            return
        self.picture = review.row_picture(self.win.place, self.page, self.line, self.picked, also_loose=self.fresh)
        if self.picked is not None and all(e.index != self.picked for e in self.picture.entries):
            self.picked = None
        if keep_view and self.view.img is not None and self.view.img.size == self.picture.image.size:
            self.view.img = self.picture.image
            self.view._redraw()
        else:
            self.view.show(self.picture.image)
        self._names()
        self._say_picked()
        self.undo_button.configure(state="normal" if fixing.ink_cuts(self.win.place, self.page) else "disabled")

    def _say_picked(self) -> None:
        e = next((e for e in self.picture.entries if e.index == self.picked), None) if self.picture else None
        if self.cutting:
            text = ("Cutting: draw a line through the ink where the two things touch, from white paper to white paper - "
                    "or once around the part that is to come off.  (Esc: not now)")
        elif self.picture is None or not self.picture.entries:
            text = "Nothing of this row is used (it is left out, or the template has no row for it)."
        elif e is None:
            text = "Click a letter or symbol - or its name under the picture - to correct its ink."
        elif not e.ids:
            text = f"{e.what or '?'}  has no ink yet: hold Ctrl and click the piece of ink that is it."
        else:
            text = f"Correcting  {e.what or '?'}  (black): Ctrl+click a piece of ink to add it or take it away."
        self.picked_label.configure(text=text)

    def _names(self) -> None:
        """The strip of names under the picture: every entry of the row in its colour, the one being
        corrected white on black, one without ink on red.  A click picks it."""
        t = self.names
        t.configure(state="normal")
        t.delete("1.0", "end")
        for tag in t.tag_names():
            if tag.startswith("e"):
                t.tag_delete(tag)
        for e in self.picture.entries if self.picture else []:
            tag = f"e{e.index}"
            r, g, b = review.COLOURS[e.index % len(review.COLOURS)]
            if e.index == self.picked:
                t.tag_configure(tag, foreground="white", background="black")
            elif not e.ids:
                t.tag_configure(tag, foreground="#b00000", background="#ffd0d0")
            else:
                t.tag_configure(tag, foreground=f"#{r:02x}{g:02x}{b:02x}")
            t.tag_bind(tag, "<Button-1>", lambda ev, k=e.index: self.pick(k))
            t.insert("end", f" {e.what or '?'} ", tag)
            t.insert("end", " ")
        t.configure(state="disabled")

    def pick(self, index: int | None) -> None:
        """Entry ``index`` of the row is the one being corrected (None: none)."""
        if self.picture is None or self.dividing:
            return
        self.cut_mode(False)
        self.picked = index
        self._draw(keep_view=True)

    # ---- clicks on the row -------------------------------------------------------------------------
    def _pressed(self, e) -> None:
        self._down = (e.x, e.y)
        self._line = [(e.x, e.y)] if self.cutting and not self.dividing else []

    def _dragged(self, e) -> None:
        if not self.cutting or not self._line:
            return
        x, y = self._line[-1]
        if abs(e.x - x) + abs(e.y - y) >= 2:
            # (white under black: seen on ink of any colour, and on paper)
            self.view.create_line(x, y, e.x, e.y, fill="white", width=5, capstyle="round", tags="cutline")
            self.view.create_line(x, y, e.x, e.y, fill="black", width=2, capstyle="round", tags="cutline")
            self._line.append((e.x, e.y))

    def _released(self, e) -> None:
        down = getattr(self, "_down", None)
        if self.picture is None or down is None or self.dividing:
            return
        if self.cutting:
            line, self._line = self._line, []
            self._cut(line)
            return
        if abs(e.x - down[0]) + abs(e.y - down[1]) > 4:
            return  # (a drag moved the picture: no click)
        x, y = self.view.ox + e.x / self.view.scale, self.view.oy + e.y / self.view.scale
        blob = self.picture.blob_at(x, y)
        ctrl = bool(e.state & 0x0004)
        if not blob:
            if not ctrl and (self.picked is not None or self.blob):  # a click on white paper lets go
                self.picked, self.blob = None, 0
                self._draw(keep_view=True)
            return
        self.blob = blob
        if ctrl and self.picked is None:
            self.win.say("Click the letter or symbol first (or its name under the row), then Ctrl+click its ink.")
        if ctrl and self.picked is not None:
            entry = next(en for en in self.picture.entries if en.index == self.picked)
            ids = set(entry.ids) ^ {blob}
            fixing.assign(self.win.place, self.page, self.line, self.picked, ids)
            making.keep_row(self.win.place, self.page, self.line)
            making.keep_junk(self.win.place, self.page, [blob], False)
            self._changed()
        elif blob in self.picture.owner:
            self.picked = self.picture.owner[blob]
        self._draw(keep_view=True)

    def not_writing(self) -> None:
        if self.picture is None or not self.blob:
            self.win.say("Click the piece of ink first.")
            return
        fixing.junk(self.win.place, self.page, [self.blob], True)
        making.keep_junk(self.win.place, self.page, [self.blob], True)
        making.keep_row(self.win.place, self.page, self.line)
        self._changed()
        self._draw(keep_view=True)

    # ---- one piece of ink that is two things --------------------------------------------------------
    def _escape(self) -> None:
        if self.cutting:
            self.cut_mode(False)
        elif self.picture is not None and self.picked is not None and not self.dividing:
            self.pick(None)

    def cut_mode(self, on: bool) -> None:
        """While it is on, the mouse draws a cut on the row instead of moving the picture."""
        on = bool(on) and self.picture is not None and not self.dividing
        if on == self.cutting:
            return
        self.cutting = self.view.locked = on
        self._line = []
        self.view.delete("cutline")
        self.view.configure(cursor="crosshair" if on else "")
        self.cut_button.configure(text="Not now" if on else "Cut ink")
        self._say_picked()

    def _cut(self, line: list[tuple[int, int]]) -> None:
        length = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(line, line[1:]))
        if len(line) < 2 or length < 6:
            self.view.delete("cutline")
            return
        v = self.view
        points = [self.picture.cells(v.ox + x / v.scale, v.oy + y / v.scale) for x, y in line]
        self._divide("Cutting the ink: the page is divided into its pieces again, a quarter of a minute",
                     lambda place, page: fixing.cut_ink(place, page, points), "cut")

    def undo_cut(self) -> None:
        if self.page is None or self.win.busy or not fixing.ink_cuts(self.win.place, self.page):
            return
        self._divide("Taking the last cut back: the page is divided into its pieces again, a quarter of a minute",
                     lambda place, page: fixing.undo_cut(place, page), "undone")

    def _divide(self, what: str, how, kind: str) -> None:
        if self.win.busy:
            self.view.delete("cutline")
            self.win.say("Wait until the work in progress is done.")
            return
        place, page = self.win.place, self.page

        def job(log):
            try:
                return "cut", (page, how(place, page), kind)
            except Exception as e:  # noqa: BLE001  (said in the status line; nothing was changed)
                return "cut", (page, str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}", kind)
        self.dividing = True
        self.win.work(what, job)

    def cut_done(self, page: str, result, kind: str) -> None:
        """The background job of a cut (or of taking one back) is over: ``result`` is what it did
        (``fixing.Cut``) or, as a text, why nothing was done."""
        self.dividing = False
        self.cut_mode(False)
        self.view.delete("cutline")
        if isinstance(result, str):
            self.win.say(result)
            return
        if page != self.page:  # (the user went on to another page meanwhile)
            self.win.reports.pop((self.win.place.name, page), None)
            self.win.changed()
            return
        if kind == "undone":
            self.fresh -= set(result.dropped) | set(result.renamed)
            self.win.say("The last cut was taken back.")
        else:
            self.fresh |= set(result.new)
            self.win.say("Cut: the part cut off is a piece of its own now, red because it belongs to nothing yet. "
                         "Click the letter it belongs to (or its name), then Ctrl+click it.")
        self._changed()
        self._draw(keep_view=True)

    def _changed(self) -> None:
        """The alignment of the page was corrected by hand: its report is made anew, the library is stale."""
        place = self.win.place
        try:
            self.report = making.report(place, self.page)
            self.win.reports[(place.name, self.page)] = self.report
        except Exception:  # noqa: BLE001
            pass
        self.win.changed()

    # ---- what the user says about the row ----------------------------------------------------------
    def again(self) -> None:
        if self.line is None or self.win.busy:
            return
        text = self.text.get().strip()
        words = making.template_page(self.page).part == "words"
        if not words and text and not (text.isdigit() or text == making.SKIP):
            self.win.say("On a page of symbols: the number of the template row this is, or leave the field empty.")
            return
        place, page, line = self.win.place, self.page, self.line
        if text:
            making.set_row(place, page, line, text)
        self._analyse(place, page)

    def leave_out(self) -> None:
        if self.line is None or self.win.busy:
            return
        making.set_row(self.win.place, self.page, self.line, making.SKIP)
        self._analyse(self.win.place, self.page)

    def use_again(self) -> None:
        """A row that was left out is a row of the page again: what the user said about it is
        taken back, and the page is analysed again."""
        if self.line is None or self.win.busy:
            return
        if making.unset_row(self.win.place, self.page, self.line):
            self._analyse(self.win.place, self.page)

    def out_or_back(self) -> None:
        if self._left_out():
            self.use_again()
        else:
            self.leave_out()

    def _analyse(self, place, page) -> None:
        self.win.changed()
        self.report = None
        self.win.work(f"Analysing page {page} again", lambda log: ("analysed", ([making.analyse(place, page)], [])))


class GlyphsTab:
    """Every glyph of the built library, and the editor of a glyph's ink.

    The picture of the glyph that is picked can be zoomed and moved like the other pictures of
    the program (``gui.ImageView``).  With the tool *Draw ink* the left button draws ink that is
    the glyph's own (``glyphedit``), with *Erase ink* it rubs ink out; the picture changes under
    the mouse.  Every stroke of the mouse is a step: *Undo* / *Redo* (Ctrl+Z, Ctrl+Y).  *Save*
    records the edit and puts it into the built library at once (``fixing.put_ink``); *As
    written* brings the glyph back as its page gave it."""

    PER_PAGE = 60
    TOOLS = (("look", "Move"), ("draw", "Draw ink"), ("erase", "Erase ink"))
    HINTS = {"look": "Wheel: zoom.   Drag: move.   Double click: all of it.",
             "draw": "Left button: draw.   Wheel: zoom.   Right button: move.",
             "erase": "Left button: rub out.   Wheel: zoom.   Right button: move."}
    PEN = (0.5, 2.0)  # a drawn stroke against the glyph's own strokes: thinnest, thickest
    RUBBER = (4.0, 64.0)  # px across the eraser: smallest, largest

    def __init__(self, win):
        self.win = win
        tk, ttk = win.tk, win.ttk
        self.kind = tk.StringVar(value="symbols")
        self.glyphs: list = []  # the instances shown
        self.thumbs: list = []
        self.keys: list = []
        self.glyph = None
        self.edit: glyphedit.Sheet | None = None  # the picture of the glyph that is picked, while its ink is edited
        self.base: fixing.InkEdit | None = None  # what was made of its ink before (None: it is as it was written)
        self.old_mask = False  # ink was erased from it with an older version of the program (a mask: next build)
        self.tool = tk.StringVar(value="look")
        self.sizes = {"draw": 1.0, "erase": 18.0}
        self._filled = None  # the library the list of names was filled for
        self._home = None  # ... and the folder it is the library of
        self._inked = False  # is the ink to draw with made for this glyph?
        self._pointer = None  # where the mouse is over the picture (an event), or None
        tab = ttk.Frame(win.tabs, padding=6)
        win.tabs.add(tab, text="  Glyphs  ")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Radiobutton(row, text="letters, symbols", value="symbols", variable=self.kind, command=self._kind_picked).pack(side="left")
        ttk.Radiobutton(row, text="words", value="words", variable=self.kind, command=self._kind_picked).pack(side="left", padx=6)
        box = ttk.Frame(left)
        box.pack(fill="y", expand=True, pady=(4, 0))
        self.names = tk.Listbox(box, exportselection=False, width=24, activestyle="none")
        sb = ttk.Scrollbar(box, command=self.names.yview)
        self.names.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.names.pack(side="left", fill="y", expand=True)
        self.names.bind("<<ListboxSelect>>", lambda e: self._name_asked())
        mid = ttk.Frame(tab)
        self.head = ttk.Label(mid, text="", foreground="#444")
        self.head.pack(anchor="w")
        wrap = ttk.Frame(mid)
        wrap.pack(fill="both", expand=True)
        self.sheet = tk.Canvas(wrap, background="white", highlightthickness=1, highlightbackground="#bbb")
        vs = ttk.Scrollbar(wrap, command=self.sheet.yview)
        self.sheet.configure(yscrollcommand=vs.set)
        vs.pack(side="right", fill="y")
        self.sheet.pack(side="left", fill="both", expand=True)
        self.sheet.bind("<Button-1>", self._sheet_click)
        self.sheet.bind("<Configure>", lambda e: self._lay_out())
        self.sheet.bind("<MouseWheel>", lambda e: self.sheet.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        # (The column of the glyph that is picked is given its room first, the sheet of all
        # instances between the two takes what is left: in a narrow window it is the sheet that
        # becomes narrow - it wraps and scrolls -, not the tools.  Until 2026-12-13 it was the
        # other way round: at 1000 px the column was 133 px wide.)
        right = ttk.Frame(tab, width=400)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        mid.pack(side="left", fill="both", expand=True, padx=8)
        self.info = ttk.Label(right, text="", wraplength=390, justify="left")
        self.info.pack(anchor="w")
        # From the foot of the column upwards - what has to be reachable in a low window comes
        # first, and the picture takes whatever is left (``gui``: a window fits its screen).
        frame, t = win._text(right, height=4)
        frame.pack(side="bottom", fill="x", pady=(4, 0))
        from .gui_library import put_text
        put_text(t, guidetext.GLYPHS_HELP)
        row = ttk.Frame(right)
        row.pack(side="bottom", fill="x")
        ttk.Button(row, text="Build library", command=win.build).pack(side="right")
        self.wait = ttk.Label(row, text="", foreground="#b05a00")
        self.wait.pack(side="left")
        ttk.Separator(right, orient="horizontal").pack(side="bottom", fill="x", pady=5)
        row = ttk.Frame(right)
        row.pack(side="bottom", fill="x")
        ttk.Label(row, text="This glyph:").pack(side="left")
        self.use_button = ttk.Button(row, text="Do not use", width=11, command=self.toggle_use)
        self.use_button.pack(side="left", padx=(6, 0))
        self.letters_button = ttk.Button(row, text="Letters...", width=9, command=self.letters)
        self.letters_button.pack(side="left", padx=(4, 0))
        self.row_button = ttk.Button(row, text="Show its row", width=12, command=self.show_row)
        self.row_button.pack(side="left", padx=(4, 0))
        ttk.Separator(right, orient="horizontal").pack(side="bottom", fill="x", pady=5)
        row = ttk.Frame(right)
        row.pack(side="bottom", fill="x")
        self.size_label = ttk.Label(row, text="", width=17)
        self.size_label.pack(side="left")
        self.size_scale = ttk.Scale(row, from_=0.0, to=1.0, length=90, command=lambda v: self._size_moved())
        self.size_scale.pack(side="left")
        self.written_button = ttk.Button(row, text="As written", width=10, command=self.as_written)
        self.written_button.pack(side="right")
        self.save_button = ttk.Button(row, text="Save", width=7, command=self.save_ink)
        self.save_button.pack(side="right", padx=(0, 4))
        row = ttk.Frame(right)
        row.pack(side="bottom", fill="x", pady=(0, 4))
        ttk.Label(row, text="Ink:").pack(side="left")
        for value, text in self.TOOLS:
            # (three buttons of which one stays down: plain to see which tool the mouse has)
            tk.Radiobutton(row, text=text, value=value, variable=self.tool, indicatoron=False, command=self._tool_picked,
                           padx=7, pady=2, borderwidth=1, relief="raised", overrelief="groove", selectcolor="#cfe2ff",
                           background="#f6f6f6", activebackground="#e8f0ff", takefocus=0).pack(side="left", padx=(5 if value == "look" else 2, 0))
        self.redo_button = ttk.Button(row, text="Redo \u21b7", width=8, command=self.redo)
        self.redo_button.pack(side="right")
        self.undo_button = ttk.Button(row, text="\u21b6 Undo", width=8, command=self.undo)
        self.undo_button.pack(side="right", padx=(0, 2))
        self.hint = ttk.Label(right, text="", foreground="#666", wraplength=390, justify="left")
        self.hint.pack(side="bottom", anchor="w")
        self.big = win.app.ImageView(right, height=80)
        self.big.pack(fill="both", expand=True, pady=4)
        self.big.bind("<ButtonPress-1>", self._pressed, add="+")
        self.big.bind("<B1-Motion>", self._dragged, add="+")
        self.big.bind("<ButtonRelease-1>", self._released, add="+")
        self.big.bind("<Motion>", self._ring, add="+")
        self.big.bind("<Leave>", lambda e: self._ring(None), add="+")
        self.big.drawn = lambda: self._ring(self._pointer)  # (the ring around the pointer stays when the picture is drawn anew)
        self._tool_picked()

    # ---- the library --------------------------------------------------------------------------------
    def refresh(self) -> None:
        """The window shows its library anew.  The same library as before (a page was analysed, a
        row corrected): the glyph that is picked stays, with ink that is not saved yet.  Another
        one - it was built again, another library was picked: everything is shown anew."""
        if self._filled is not None and self._filled is self.win.lib:
            if self.win.tabs.index("current") == 3:
                self._lay_out()
                self._state()
            return
        g, s, place = self.glyph, self.edit, self.win.place
        if g is not None and s is not None and s.changed and place is not None and place.root == self._home:
            # (ink drawn while the library was being built: recorded, the build after this one applies it)
            ink, dx, dy = s.result()
            was = self.base.was if self.base is not None else s.own
            at = ((self.base.at[0] if self.base is not None else 0) + dx, (self.base.at[1] if self.base is not None else 0) + dy)
            if (ink > 0.25).any():
                fixing.save_ink(place, g.origin, ink, was, at)
                self.win.pending += 1
        self.glyph, self.edit, self.base, self._filled = None, None, None, None
        self._show_glyph()
        if self.win.tabs.index("current") == 3:
            self.shown()

    def shown(self) -> None:
        place = self.win.place
        if place is None or not place.built:
            self.names.delete(0, "end")
            self.sheet.delete("all")
            self.head.configure(text="No built library yet: build it on the tab Pages.")
            return
        if self.win.lib is None:
            from .library import Library
            self.win.say("Loading the glyphs ...")
            self.win.top.update_idletasks()
            self.win.lib = Library.load(place.library)
            self.win.say("")
        # (The list is filled for a library once.  The notebook says "this tab is shown" a moment
        # AFTER ``go_to`` picked the glyph asked for from a rendered page, and every time the
        # user comes back from another tab: the glyph that is picked stays picked, and ink that
        # was drawn on it and not saved yet stays drawn.)
        if self._filled is not self.win.lib or not self.keys:
            self._fill_list()

    def go_to(self, g) -> None:
        """Show the glyph of the library that has the name of ``g`` (asked for from a rendered page)."""
        self.win.tabs.select(3)
        self.shown()
        lib = self.win.lib
        if lib is None or not self.leave():
            return
        self.kind.set("words" if g.label == "word" else "symbols")
        self._fill_list()
        self._find(g)

    def _find(self, g) -> None:
        """Pick the glyph of the list that has the name of ``g``, if it is there."""
        key = g.text if g.label == "word" else g.label
        if key in self.keys:
            i = self.keys.index(key)
            self.names.selection_clear(0, "end")
            self.names.selection_set(i)
            self.names.see(i)
            self._name_picked()
            for k, other in enumerate(self.glyphs):
                if other.origin == g.origin:
                    self._pick(k)
                    break

    def _kind_picked(self) -> None:
        """Letters and symbols, or words: asked for by the user."""
        if self.leave():
            self._fill_list()
        else:
            self.kind.set("words" if self.glyph is not None and self.glyph.label == "word" else "symbols")

    def _name_asked(self) -> None:
        """Another name of the list: asked for by the user."""
        if self.leave():
            self._name_picked()
        elif self.glyph is not None:  # (he stays with the glyph whose ink is not saved: the list says so again)
            key = self.glyph.text if self.glyph.label == "word" else self.glyph.label
            self.names.selection_clear(0, "end")
            if key in self.keys:
                self.names.selection_set(self.keys.index(key))

    def _fill_list(self) -> None:
        lib = self.win.lib
        self.names.delete(0, "end")
        self.keys = []
        self._filled = lib
        self._home = self.win.place.root if self.win.place is not None else None
        if lib is None:
            return
        if self.kind.get() == "words":
            for w in sorted(lib.words, key=str.lower):
                if lib.words[w]:
                    self.keys.append(w)
                    self.names.insert("end", f"{w}   ({len(lib.words[w])})")
        else:
            counts: dict[str, int] = {}
            for (label, _level), gs in lib.by_label.items():
                if gs and label != "word":
                    counts[label] = counts.get(label, 0) + len(gs)
            for label in sorted(counts, key=lambda k: (len(k) > 1, k.lower())):
                self.keys.append(label)
                self.names.insert("end", f"{show_name(label)}   ({counts[label]})")
        if self.keys:
            self.names.selection_set(0)
            self._name_picked()

    def _name_picked(self) -> None:
        sel = self.names.curselection()
        lib = self.win.lib
        if not sel or lib is None:
            return
        key = self.keys[sel[0]]
        if self.kind.get() == "words":
            self.glyphs = list(lib.words.get(key, []))
        else:
            self.glyphs = [g for (label, _lv), gs in sorted(lib.by_label.items(), key=lambda kv: kv[0][1]) if label == key for g in gs]
        more = len(self.glyphs) - self.PER_PAGE
        self.glyphs = self.glyphs[:self.PER_PAGE]
        self.head.configure(text=f"{len(self.glyphs)} of them" + (f" (and {more} more)" if more > 0 else "")
                            + "  -  click one. Crossed out = not used from the next build on.")
        self.glyph = None
        self._lay_out()
        if self.glyphs:
            self._pick(0)

    def _lay_out(self) -> None:
        from PIL import ImageTk
        self.sheet.delete("all")
        self.thumbs, self.boxes = [], []
        if not self.glyphs:
            return
        out = fixing.excluded(self.win.place)
        width = max(self.sheet.winfo_width(), 200)
        x = y = 8
        row_h = 0
        for i, g in enumerate(self.glyphs):
            h = g.a.shape[0]
            img = review.glyph_picture(g, min(1.0, 110 / max(h, 1)), pad=4)
            if x + img.width + 8 > width and x > 8:
                x, y, row_h = 8, y + row_h + 10, 0
            tkimg = ImageTk.PhotoImage(img)
            self.thumbs.append(tkimg)
            self.sheet.create_image(x, y, image=tkimg, anchor="nw")
            box = (x, y, x + img.width, y + img.height)
            self.boxes.append(box)
            if g.origin in out:
                self.sheet.create_line(box[0], box[1], box[2], box[3], fill="#d00", width=2)
                self.sheet.create_line(box[0], box[3], box[2], box[1], fill="#d00", width=2)
            if g is self.glyph:
                self.sheet.create_rectangle(box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2, outline="#1a6fd0", width=2)
            x += img.width + 10
            row_h = max(row_h, img.height)
        self.sheet.configure(scrollregion=(0, 0, width, y + row_h + 10))

    def _sheet_click(self, e) -> None:
        x, y = self.sheet.canvasx(e.x), self.sheet.canvasy(e.y)
        for i, (x0, y0, x1, y1) in enumerate(getattr(self, "boxes", [])):
            if x0 <= x <= x1 and y0 <= y <= y1:
                if self.glyphs[i] is not self.glyph and self.leave():
                    self._pick(i)
                return

    # ---- one glyph ----------------------------------------------------------------------------------
    def _pick(self, i: int) -> None:
        g = self.glyph = self.glyphs[i]
        place = self.win.place
        self.base = fixing.ink_edit(place, g.origin)
        self.old_mask = fixing.erased(place, g.origin) is not None
        s = self.edit = glyphedit.Sheet(g.a, seed=zlib.crc32((g.origin or "").encode("utf-8")))
        self._line = int(g.oy) + glyphedit.ROOM  # the row of the picture on which the glyph stands
        self._inked = False
        # the glyph as it was written, in the picture that is edited (the same picture, unless its ink was edited before)
        self._written = s.first
        if self.base is not None:
            self._written = np.zeros_like(s.first)
            x0, y0 = glyphedit.ROOM + self.base.at[0], glyphedit.ROOM + self.base.at[1]
            h, w = self.base.was.shape
            if x0 >= 0 and y0 >= 0 and y0 + h <= s.first.shape[0] and x0 + w <= s.first.shape[1]:
                self._written[y0:y0 + h, x0:x0 + w] = self.base.was
        self._lay_out()
        self._show_glyph()

    def _picture(self):
        """The glyph as it is being edited, with the paper around it on which ink may be drawn."""
        return review.glyph_picture(SimpleNamespace(a=self.edit.a, oy=self._line, meta={}), 1.0, pad=0)

    def _show_glyph(self) -> None:
        """The glyph that is picked, shown anew: its picture large enough to work on."""
        g = self.glyph
        self.big.delete("tip")
        if g is None or self.edit is None:
            self.big.show(None)
        else:
            self.big.show(self._picture())
            h, w = self.edit.own.shape
            room, rim = glyphedit.ROOM, 14
            self.big.look_at(room - rim, room - rim, room + w + rim, room + h + rim)
        self._state()

    def _show_ink(self) -> None:
        """The same glyph a moment later: its ink has changed, the view stays."""
        if self.edit is not None:
            self.big.put(self._picture())

    def _state(self) -> None:
        """What is said about the glyph, and which buttons can be pressed now."""
        g, s = self.glyph, self.edit
        on = lambda yes: ["!disabled"] if yes else ["disabled"]
        if g is None or s is None:
            self.info.configure(text="")
            for b in (self.undo_button, self.redo_button, self.save_button, self.written_button, self.use_button,
                      self.letters_button, self.row_button):
                b.state(["disabled"])
            return
        out = g.origin in fixing.excluded(self.win.place)
        text = g.text if g.label == "word" else show_name(g.label)
        page = (g.origin or "").split("/")[0]
        notes = []
        if out:
            notes.append("NOT USED from the next build on")
        if s.changed:
            notes.append("ink changed - not saved yet")
        elif self.base is not None or "as_written" in (g.meta or {}):
            notes.append("its ink was edited")
        elif self.old_mask:
            notes.append("ink was erased from it")
        self.info.configure(text=f"{text}      from page {page}  ({g.origin})\n" + ("   -   ".join(notes) if notes else " "))
        self.use_button.configure(text="Use it again" if out else "Do not use")
        self.use_button.state(["!disabled"])
        self.row_button.state(["!disabled"])
        self.letters_button.state(on(g.label == "word" and len(g.text) > 1))
        self.undo_button.state(on(bool(s.past)))
        self.redo_button.state(on(bool(s.ahead)))
        self.save_button.state(on(s.changed))
        self.written_button.state(on(self.old_mask or not np.array_equal(s.a, self._written)))
        self.waiting()

    def waiting(self) -> None:
        """Beside "Build library": is anything waiting for it?  (Ink does not: it is in the library
        when it is saved.  A glyph that is left out, a row that was corrected do.)"""
        n = self.win.pending
        self.wait.configure(text=f"{n} change{'s wait' if n != 1 else ' waits'} for Build library  \u2192" if n else "")

    # ---- the tools ----------------------------------------------------------------------------------
    def _tool_picked(self) -> None:
        tool = self.tool.get()
        self.big.locked = tool != "look"
        self.big.configure(cursor="" if tool == "look" else "crosshair")
        self.big.delete("tip")
        self.hint.configure(text=self.HINTS[tool])
        if tool == "look":
            self.size_scale.state(["disabled"])
            self.size_label.configure(text="")
        else:
            lo, hi = self.PEN if tool == "draw" else self.RUBBER
            self.size_scale.state(["!disabled"])
            self.size_scale.set(float(np.log(self.sizes[tool] / lo) / np.log(hi / lo)))
            self._size_moved()
            if tool == "draw":
                self._ink_ready()

    def _size_moved(self) -> None:
        tool = self.tool.get()
        if tool == "look":
            return
        lo, hi = self.PEN if tool == "draw" else self.RUBBER
        size = float(lo * (hi / lo) ** float(self.size_scale.get()))
        if tool == "draw":
            size = 1.0 if abs(size - 1.0) < 0.06 else round(size, 2)  # (the middle of the slider: as he wrote)
            self.size_label.configure(text="Pen: as written" if size == 1.0 else f"Pen: {size:.0%} as thick")
        else:
            size = round(size)
            self.size_label.configure(text=f"Eraser: {size:.0f} px")
        self.sizes[tool] = size

    def _ink_ready(self) -> None:
        """The ink to draw with on this glyph: its own strokes and, if they are too few, those of
        the glyphs written next to it on its page, then the long strokes of the library
        (``glyphedit.Ribbons.for_glyph``).  Made once a glyph, when it is first needed."""
        g, lib = self.glyph, self.win.lib
        if self._inked or g is None or self.edit is None or lib is None:
            return
        self._inked = True
        page = (g.origin or "").split("/")[0]

        def row(origin: str) -> int:
            parts = (origin or "").split("/")
            return int(parts[1][1:]) if len(parts) > 1 and parts[1][1:].isdigit() else 0
        near = [h for h in lib.glyphs if h is not g and h.source != "synth" and h.a is not None and h.level == g.level
                and (h.origin or "").split("/")[0] == page]
        near.sort(key=lambda h: abs(row(h.origin) - row(g.origin)))
        self.edit.ribbons = glyphedit.Ribbons.for_glyph(self.edit.own, [h.a for h in near[:30]], lib, self.edit.like)

    def _xy(self, e) -> tuple[float, float]:
        """The place of the picture under the mouse."""
        v = self.big
        return v.ox + e.x / v.scale, v.oy + e.y / v.scale

    def _ring(self, e) -> None:
        """Around the pointer: how large the tip of the tool is on the picture."""
        v, tool = self.big, self.tool.get()
        v.delete("tip")
        self._pointer = e
        if e is None or tool == "look" or self.edit is None or self.glyph is None:
            return
        r = 0.5 * (self.edit.pen_width(self.sizes["draw"]) if tool == "draw" else self.sizes["erase"]) * v.scale
        v.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline="#ffffff", width=3, tags="tip")
        v.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline="#d0402a", width=1, tags="tip")

    def _pressed(self, e) -> None:
        tool = self.tool.get()
        if tool == "look" or self.edit is None or self.glyph is None:
            return
        if tool == "draw":
            self._ink_ready()
        self.edit.press(tool, *self._xy(e), size=self.sizes[tool])
        self._show_ink()
        self._ring(e)

    def _dragged(self, e) -> None:
        if self.edit is None or not self.edit.busy:
            return
        self.edit.move(*self._xy(e))
        self._show_ink()
        self._ring(e)

    def _released(self, e) -> None:
        if self.edit is None or not self.edit.busy:
            return
        self.edit.release()
        self._state()

    def undo(self) -> None:
        if self.edit is not None and self.edit.undo():
            self._show_ink()
            self._state()

    def redo(self) -> None:
        if self.edit is not None and self.edit.redo():
            self._show_ink()
            self._state()

    def as_written(self) -> None:
        """The glyph as its page gave it, before anything was done to its ink - as one more step
        (Undo brings back what was there); Save keeps it so."""
        g, s = self.glyph, self.edit
        if g is None or s is None or s.busy:
            return
        if self.base is not None:
            s.start_over(self.base.was, self.base.at)
        else:
            s.start_over()
        self._written = s.a.copy() if self.base is not None else s.first
        if self.old_mask:  # (erased with an older version of the program: the ink under the mask is not in the library)
            fixing.erase(self.win.place, g.origin, None)
            self.old_mask = False
            self.win.changed()
            self.win.say("The ink that was erased from this glyph earlier comes back with the next Build library.")
        else:
            self.win.say("The glyph as it was written." + (" Save keeps it so; Undo brings back what was there." if s.changed else ""))
        self._show_ink()
        self._state()

    def save_ink(self) -> bool:
        """The ink as it is now: recorded with the library and put into it at once.  False: it was
        not saved (there is nothing to save, or nothing would be left of the glyph)."""
        g, s, place = self.glyph, self.edit, self.win.place
        if g is None or s is None or s.busy or not s.changed:
            return False
        ink, dx, dy = s.result()
        if not (ink > 0.25).any():
            self.win.messagebox.showinfo("Glyphs", "Nothing would be left of this glyph.\n\nTo have it left out of the library, "
                                         "press \"Do not use\".", parent=self.win.top)
            return False
        was = self.base.was if self.base is not None else s.own
        at = ((self.base.at[0] if self.base is not None else 0) + dx, (self.base.at[1] if self.base is not None else 0) + dy)
        plain = np.array_equal(s.a, self._written)  # as it was written: there is no edit any more
        got = None
        try:
            if self.win.busy:  # (a build is running: it read the edits before this one and writes the library after)
                fixing.save_ink(place, g.origin, None if plain else ink, was, at)
            elif plain:
                got = fixing.take_ink_back(place, g.origin)
            else:
                got = fixing.put_ink(place, g.origin, ink, was, at)
        except OSError as e:
            self.win.messagebox.showwarning("Glyphs", f"The ink could not be saved:\n\n{e}", parent=self.win.top)
            return False
        s.saved()
        if got is not None:
            g.a, g.was = got.a, got.was
            g.ox, g.oy, g.w, g.asc, g.desc = (int(got.entry[k]) for k in ("ox", "oy", "w", "asc", "desc"))
            g.meta = copy.deepcopy(got.entry.get("meta") or {})
            self.win.applied()
            self.win.say("Saved: the glyph is as it was written again." if plain else
                         "Saved. The next render writes this glyph with its ink as it is now: no Build library is needed.")
        elif plain and not self.win.busy:
            self.win.say("Saved: the glyph is as it was written.")
        else:
            self.win.changed()
            self.win.say("Saved. It counts after the next Build library.")
        self._lay_out()
        self._state()
        return True

    def leave(self) -> bool:
        """The glyph that is picked is about to be left: ink that was changed and not saved is
        saved or dropped, as the user says.  False: he stays."""
        s = self.edit
        if s is None or self.glyph is None or not s.changed:
            return True
        if s.busy:
            s.release()
        g = self.glyph
        answer = self.win.messagebox.askyesnocancel(
            "Glyphs", f"The ink of \"{g.text if g.label == 'word' else show_name(g.label)}\" was changed and is not saved.\n\nSave it?",
            parent=self.win.top)
        if answer is None:
            return False
        if answer:
            return self.save_ink()
        s.a = s.start.copy()  # (dropped)
        s.past.clear()
        s.ahead.clear()
        self._show_ink()
        self._state()
        return True

    def key(self, e):
        """Ctrl+Z, Ctrl+Y (Ctrl+Shift+Z), Ctrl+S while the tab is shown - by the place of the key,
        so that they work with a Cyrillic keyboard layout as well."""
        if sys.platform == "win32":
            name = {90: "z", 89: "y", 83: "s"}.get(e.keycode)
        else:
            name = str(e.keysym).lower()
        if name == "z":
            (self.redo if e.state & 0x1 else self.undo)()
        elif name == "y":
            self.redo()
        elif name == "s":
            self.save_ink()
        else:
            return None
        return "break"

    def show_row(self) -> None:
        """The row of the written page this glyph was cut from: a glyph that is another symbol
        altogether usually means that its whole row was misread - that is corrected there."""
        if self.glyph is None or not self.glyph.origin:
            return
        parts = self.glyph.origin.split("/")
        if len(parts) >= 2 and parts[1][:1] == "L" and parts[1][1:].isdigit():
            self.win.rows_tab.go_to(parts[0], int(parts[1][1:]))

    def toggle_use(self) -> None:
        if self.glyph is None:
            return
        place, origin = self.win.place, self.glyph.origin
        if origin in fixing.excluded(place):
            fixing.include(place, origin)
        else:
            fixing.exclude(place, origin, "the user does not want this one")
        self.win.changed()
        self._lay_out()
        self._state()


    def letters(self, after=None) -> None:
        """The letters of the written word that is shown: where it is cut, which are not reused.
        ``after``: called with what was saved (``Saved``) when the editor is closed that way."""
        g = self.glyph
        if g is None or g.label != "word":
            return
        self.letters_dialog = LettersDialog(self.win, g, after=after)


class LettersDialog:
    """The letters of a written word.

    A word the user wrote is reused letter by letter in other words; where each letter ends was
    found by the program when the library was built.  Here the word is shown with every letter's
    ink in its own colour - the ink the renderer takes for that letter - and the places where it
    is cut as lines that lean like the writing.  A line is dragged with the mouse; the colours
    follow when it is let go.  Under every letter a tick keeps it from being reused at all.

    Saved cuts go into the library's ``harvest/wordcuts.txt`` (``fixing.set_cuts``, exact) and
    into the built library at once (``fixing.apply_cuts``: the next render writes with them, and
    the word goes on being chosen for other words as it was chosen before) - where that cannot
    be done (a word that had no cuts in the library, a build running) they count from the next
    build, and the window says so.  Ticks go into ``badletters.txt`` and count at once."""

    WIDEST, TALLEST = 1000, 430  # the picture of the word, at most (pixels of the screen)
    GRIP = 9  # this near to a line the mouse takes hold of it

    def __init__(self, win, g, after=None):
        from PIL import ImageTk
        self.win, self.g, self.place = win, g, win.place
        self.after = after  # called with a ``Saved`` when the editor is closed with Save / Take my cuts back
        self.ImageTk = ImageTk
        tk, ttk = win.tk, win.ttk
        place = self.place
        first = review.letters_picture(g, [], 1.0)  # (only for its size and its letters)
        self.chars = first.chars
        n = len(self.chars)
        by_hand = fixing.cuts_by_hand(place).get(g.origin)
        self.mine = fixing.cuts_by_user(place, g.origin)
        built = list(g.cuts) if len(g.cuts) == n - 1 else None
        if self.mine and by_hand is not None and by_hand != [-1] and len(by_hand) == n - 1:
            start = list(by_hand)  # what he saved before, built into the library or not yet
        else:
            start = built if built is not None else review.proposed_cuts(g)
        whole = by_hand == [-1] if self.mine else g.meta.get("cuts") == "bad"
        # as it stands: (written whole only, cuts) - None for a word the library has no cuts for
        self.before = (whole, list(start) if (built is not None or self.mine) and not whole else None)
        # can Save put the cuts into the built library at once?  Only for a word the library has
        # cuts of (or knows what it was like before the user's): ``fixing.apply_cuts``
        self.at_once = bool(g.meta.get("seen")) or (built is not None and n > 1 and g.meta.get("cuts") != "bad")
        self.cuts = list(start)
        self.struck = fixing.struck(place, g.origin)
        # (no larger than the screen leaves room for: the buttons stand under the picture)
        widest = max(300, min(self.WIDEST, win.top.winfo_screenwidth() - 60))
        tallest = max(120, min(self.TALLEST, win.top.winfo_screenheight() - 330))
        self.scale = max(0.5, min(1.6, widest / first.image.width, tallest / first.image.height))
        self.drag: int | None = None
        self._tk = None
        top = self.top = tk.Toplevel(win.top)
        top.title(f"Letters of \"{g.text}\"")
        top.transient(win.top)
        ttk.Label(top, justify="left", padding=(10, 10, 10, 4), text=(
            "Every letter of this written word has its own colour: that is the ink taken when the letter is used in another word.\n"
            "  -  Drag a line to move the place where two letters are parted. The colours follow when you let go.\n"
            "  -  Tick a letter under the word to keep it out of other words (a badly formed letter, half a letter).\n"
            "The word itself is always written whole as you wrote it.")).pack(anchor="w")
        self.pic = review.letters_picture(g, self.cuts, self.scale)
        w, h = self.pic.image.size
        self.canvas = tk.Canvas(top, width=w, height=h + 44, background="white", highlightthickness=1, highlightbackground="#bbb")
        self.canvas.pack(padx=10)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Motion>", self._hover)
        self.boxes = []
        self.box_items = []
        from tkinter import font as tkfont
        self._font = tkfont.nametofont("TkDefaultFont").copy()
        self._font.configure(size=13, weight="bold")
        for k, ch in enumerate(self.chars):
            v = tk.BooleanVar(value=k in self.struck)
            r, gr, b = review.COLOURS[k % len(review.COLOURS)]
            box = tk.Checkbutton(self.canvas, text=ch, variable=v, background="white", activebackground="white",
                                 foreground=f"#{r:02x}{gr:02x}{b:02x}", activeforeground=f"#{r:02x}{gr:02x}{b:02x}",
                                 selectcolor="white", font=self._font, borderwidth=0, highlightthickness=0,
                                 command=self._say)
            self.boxes.append(v)
            self.box_items.append(self.canvas.create_window(0, h + 22, window=box))
        self.whole = tk.BooleanVar(value=whole)
        ttk.Checkbutton(top, text="Do not take this word apart: none of its letters goes into other words",
                        variable=self.whole, command=self._draw).pack(anchor="w", padx=10, pady=(6, 0))
        self.note = ttk.Label(top, text="", foreground="#b05a00", wraplength=max(w, 520), justify="left", padding=(10, 4))
        self.note.pack(anchor="w")
        bar = ttk.Frame(top, padding=10)
        bar.pack(fill="x")
        self.back_button = ttk.Button(bar, text="Take my cuts back", command=self.take_back)
        self.back_button.pack(side="left")
        if not self.mine:
            self.back_button.state(["disabled"])
        ttk.Button(bar, text="Save", command=self.save).pack(side="right")
        ttk.Button(bar, text="Cancel", command=top.destroy).pack(side="right", padx=6)
        top.bind("<Escape>", lambda e: top.destroy())
        self._draw()

    # ---- what is shown --------------------------------------------------------------------------------
    def _draw(self) -> None:
        """The word with the cuts as they are now: the colours are worked out anew."""
        self.pic = review.letters_picture(self.g, self.cuts, self.scale)
        self._tk = self.ImageTk.PhotoImage(self.pic.image)
        c = self.canvas
        c.delete("pic")
        c.create_image(0, 0, image=self._tk, anchor="nw", tags="pic")
        self._lines()
        for k, item in enumerate(self.box_items):
            c.coords(item, self.pic.centre(k), self.pic.image.height + 22)
        self._say()

    def _lines(self) -> None:
        c = self.canvas
        c.delete("cut")
        off = self.whole.get()
        for k, cut in enumerate(self.cuts):
            x0, y0, x1, y1 = self.pic.line(cut)
            tied = k in self.pic.tied
            c.create_line(x0, y0, x1, y1, fill="white", width=5, tags=("cut", f"halo{k}"))
            c.create_line(x0, y0, x1, y1, fill="#b0b0b0" if off else ("#d00000" if k == self.drag else "black"), width=2,
                          dash=(4, 3) if off or tied else None, tags=("cut", f"cut{k}"))
            c.create_polygon(x0 - 6, y0 - 9, x0 + 6, y0 - 9, x0, y0, fill="#b0b0b0" if off else "black", tags=("cut", f"knob{k}"))

    def _say(self) -> None:
        """Under the picture: what the program itself holds against a letter, what is still to be saved."""
        words = []
        if self.whole.get():
            words.append("This word is only written as a whole.")
        else:
            if not self.pic.ok and len(self.chars) > 1:
                words.append("The word cannot be taken apart at these places: move the lines.")
            for k in self.pic.starved:
                words.append(f"The {self._nth(k)} letter ({self.chars[k]}) holds too little ink of its own here: the program "
                             "will not reuse it. Move the lines beside it, or leave it.")
            if self.pic.tied:
                words.append("A broken line: there two letters share their ink (loops that run into each other), and the "
                             "word is never taken apart between them.")
        if self._cuts_to_save() is not None:
            words.append("Moved cuts count from the next render on." if self.at_once and not self.win.busy else
                         "Moved cuts count after the next Build library"
                         + (" (the library has no cuts of this word yet)." if not self.at_once else "."))
        self.note.configure(text="\n".join(words))

    @staticmethod
    def _nth(k: int) -> str:
        return {0: "1st", 1: "2nd", 2: "3rd"}.get(k, f"{k + 1}th")

    # ---- dragging a cut ---------------------------------------------------------------------------------
    def _near(self, x: float, y: float) -> int | None:
        best = None
        for k, cut in enumerate(self.cuts):
            d = abs(self.pic.x_of(cut, y) - x)
            if d <= self.GRIP and (best is None or d < best[0]):
                best = (d, k)
        return None if best is None else best[1]

    def _hover(self, e) -> None:
        on = not self.whole.get() and self._near(e.x, e.y) is not None
        self.canvas.configure(cursor="sb_h_double_arrow" if on else "")

    def _press(self, e) -> None:
        self.drag = None if self.whole.get() else self._near(e.x, e.y)
        if self.drag is not None:
            self._held = e.x - self.pic.x_of(self.cuts[self.drag], e.y)
            self._lines()

    def _move(self, e) -> None:
        k = self.drag
        if k is None:
            return
        lo, hi = self.pic.limits(k, self.cuts)
        self.cuts[k] = int(min(max(self.pic.cut_at(e.x - self._held, e.y), lo), hi))
        x0, y0, x1, y1 = self.pic.line(self.cuts[k])
        for tag in (f"halo{k}", f"cut{k}"):
            self.canvas.coords(tag, x0, y0, x1, y1)
        self.canvas.coords(f"knob{k}", x0 - 6, y0 - 9, x0 + 6, y0 - 9, x0, y0)

    def _release(self, e) -> None:
        if self.drag is not None:
            self.drag = None
            self._draw()

    # ---- saving -----------------------------------------------------------------------------------------
    def _cuts_to_save(self) -> list[int] | None:
        """The cuts that differ from what stands (``[-1]``: written whole only), or None."""
        whole0, cuts0 = self.before
        if self.whole.get():
            return None if whole0 else [-1]
        if len(self.chars) < 2:
            return [] if whole0 else None
        return None if (not whole0 and cuts0 == self.cuts) else list(self.cuts)

    def save(self) -> None:
        place, g = self.place, self.g
        want = {k for k, v in enumerate(self.boxes) if v.get()}
        if want - self.struck:
            fixing.strike(place, g.origin, want - self.struck, "the user does not want these letters reused")
        if self.struck - want:
            fixing.unstrike(place, g.origin, self.struck - want)
        cuts = self._cuts_to_save()
        applied = None
        if cuts is not None:
            fixing.set_cuts(place, g.origin, cuts, g.text, exact=True)
            applied = self._apply()
        self.top.destroy()
        if cuts is None:
            self.win.say("Saved. It counts from the next render on.")
        elif applied:
            self.win.say("Saved. The next render writes with these cuts: no Build library is needed.")
        else:
            self.win.say("Saved - ticked letters count at once, the cuts do not yet. " + NEEDS_BUILD)
        if self.after is not None:
            self.after(Saved(g.origin, cuts, applied, want, ticks=want != self.struck))

    def take_back(self) -> None:
        """The cuts the user gave this word before are dropped: what stood in their place stands again."""
        applied = self._apply() if fixing.restore_cuts(self.place, self.g.origin) else None
        self.top.destroy()
        self.win.say("Your cuts of this word were taken back. " + ("The next render writes it as it was before them."
                                                                 if applied else "It counts after the next Build library."))
        if self.after is not None:
            self.after(Saved(self.g.origin, None, applied, set(self.struck), back=True))

    def _apply(self) -> bool:
        """What wordcuts.txt says of this word now, put into the built library at once
        (``fixing.apply_cuts``) and into the glyph that is loaded here.  False: only a build can
        do it - one more correction that waits for Build library."""
        d = None
        if not self.win.busy:  # (a build that is running read the file before this and will write the library after)
            try:
                d = fixing.apply_cuts(self.place, self.g.origin)
            except (OSError, ValueError):
                d = None
        if d is None:
            self.win.changed()
            return False
        self.g.cuts = [int(c) for c in d.get("cuts") or []]
        self.g.meta = copy.deepcopy(d.get("meta") or {})
        self.win.applied()
        return True
