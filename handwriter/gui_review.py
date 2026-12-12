"""The two review tabs of the window "Libraries" (``handwriter/gui_library.py``):

  RowsTab     the rows of a written page as the program understands them; the user says what a
              row really holds, leaves it out, or moves pieces of ink between its symbols
  GlyphsTab   every glyph of the built library; the user forbids one, erases stray ink from one,
              forbids single letters of a written word

Both only call ``making`` / ``fixing`` / ``review``; what they record is applied when the library
is built again - the cuts of a written word's letters at once (``LettersDialog``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import fixing, guidetext, making, review
from .symbols import BY_LABEL

LEAVE_OUT, USE_AGAIN = "Leave this row out", "Use this row again"  # what the one button of the tab Rows says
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
        self.why = ttk.Label(right, text="", wraplength=760, justify="left", foreground="#b05a00")
        self.why.pack(anchor="w")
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
        form = ttk.Frame(right)
        form.pack(fill="x")
        self.label = ttk.Label(form, text="Really written:")
        self.label.pack(side="left")
        self.text = tk.StringVar()
        self.entry = ttk.Entry(form, textvariable=self.text)
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self.again())
        ttk.Button(form, text="Analyse again", command=self.again).pack(side="left")
        # (one button, two things: a row that is in use can be left out, a row that is left out
        # can be used again - the button says which, ``_row_picked``)
        self.out_button = ttk.Button(form, text=LEAVE_OUT, width=max(len(LEAVE_OUT), len(USE_AGAIN)) - 1, command=self.out_or_back)
        self.out_button.pack(side="left", padx=(6, 0))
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
                             + ("" if not self.report.notes else "   |   " + "; ".join(self.report.notes[:2])))
        kids = self.rows.get_children()
        pick = str(keep) if keep is not None and str(keep) in kids else (kids[0] if kids else None)
        if pick:
            self.rows.selection_set(pick)
        else:
            self.line = None
            self.view.show(None)
            self.why.configure(text="")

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
        self.label.configure(text="Really written:" if words else "This is row (number in the template):")
        if words:
            self.text.set("" if r is None or r.text == making.SKIP else r.text)
        else:
            self.text.set(making.said(self.win.place, self.page).get(line, "").replace(making.SKIP, ""))
        self.why.configure(text="" if r is None or r.ok else "The program is not sure: " + "; ".join(r.notes)[:400])
        self.out_button.configure(text=USE_AGAIN if self._left_out() else LEAVE_OUT)
        self._draw(keep_view=same)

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
    PER_PAGE = 60

    def __init__(self, win):
        self.win = win
        tk, ttk = win.tk, win.ttk
        self.kind = tk.StringVar(value="symbols")
        self.glyphs: list = []  # the instances shown
        self.thumbs: list = []
        self.glyph = None
        self.mask: np.ndarray | None = None
        self.erasing = False
        tab = ttk.Frame(win.tabs, padding=6)
        win.tabs.add(tab, text="  Glyphs  ")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Radiobutton(row, text="letters, symbols", value="symbols", variable=self.kind, command=self._fill_list).pack(side="left")
        ttk.Radiobutton(row, text="words", value="words", variable=self.kind, command=self._fill_list).pack(side="left", padx=6)
        box = ttk.Frame(left)
        box.pack(fill="y", expand=True, pady=(4, 0))
        self.names = tk.Listbox(box, exportselection=False, width=24, activestyle="none")
        sb = ttk.Scrollbar(box, command=self.names.yview)
        self.names.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.names.pack(side="left", fill="y", expand=True)
        self.names.bind("<<ListboxSelect>>", lambda e: self._name_picked())
        mid = ttk.Frame(tab)
        mid.pack(side="left", fill="both", expand=True, padx=8)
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
        right = ttk.Frame(tab, width=380)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)
        self.info = ttk.Label(right, text="", wraplength=370, justify="left")
        self.info.pack(anchor="w")
        self.big = tk.Canvas(right, background="white", height=330, highlightthickness=1, highlightbackground="#bbb")
        self.big.pack(fill="x", pady=4)
        self.big.bind("<B1-Motion>", self._paint)
        self.big.bind("<Button-1>", self._paint)
        b = ttk.Frame(right)
        b.pack(fill="x")
        self.use_button = ttk.Button(b, text="Do not use", command=self.toggle_use)
        self.use_button.grid(row=0, column=0, sticky="ew")
        self.erase_button = ttk.Button(b, text="Erase ink", command=self.toggle_erase)
        self.erase_button.grid(row=0, column=1, sticky="ew", padx=4)
        self.save_button = ttk.Button(b, text="Save", command=self.save_erase)
        self.save_button.grid(row=0, column=2, sticky="ew")
        self.letters_button = ttk.Button(b, text="Letters...", command=self.letters)
        self.letters_button.grid(row=1, column=0, sticky="ew", pady=4)
        self.row_button = ttk.Button(b, text="Show its row", command=self.show_row)
        self.row_button.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(b, text="Build library", command=win.build).grid(row=1, column=2, sticky="ew", pady=4)
        for c in range(3):
            b.columnconfigure(c, weight=1)
        frame, t = win._text(right, height=12)
        frame.pack(fill="both", expand=True, pady=(4, 0))
        from .gui_library import put_text
        put_text(t, guidetext.GLYPHS_HELP)

    # ---- the library --------------------------------------------------------------------------------
    def refresh(self) -> None:
        self.glyph, self.mask, self.erasing = None, None, False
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
        # (the glyph that is picked stays picked: the notebook says "this tab is shown" a moment
        # AFTER ``go_to`` picked the glyph asked for from a rendered page)
        was = self.glyph
        self._fill_list()
        if was is not None:
            self._find(was)

    def go_to(self, g) -> None:
        """Show the glyph of the library that has the name of ``g`` (asked for from a rendered page)."""
        self.win.tabs.select(3)
        self.shown()
        lib = self.win.lib
        if lib is None:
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

    def _fill_list(self) -> None:
        lib = self.win.lib
        self.names.delete(0, "end")
        self.keys: list = []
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
                self._pick(i)
                return

    # ---- one glyph ----------------------------------------------------------------------------------
    def _pick(self, i: int) -> None:
        self.glyph = self.glyphs[i]
        self.mask = fixing.erased(self.win.place, self.glyph.origin)
        if self.mask is not None and self.mask.shape != self.glyph.a.shape:
            self.mask = None
        self.erasing = False
        self._lay_out()
        self._show_glyph()

    def _show_glyph(self) -> None:
        from PIL import ImageTk
        g = self.glyph
        self.big.delete("all")
        if g is None:
            self.info.configure(text="")
            return
        h, w = g.a.shape
        self.zoom = max(1.0, min(4.0, 360 / max(w + 20, 1), 320 / max(h + 20, 1)))
        if w + 20 > 360 or h + 20 > 320:
            self.zoom = min(360 / (w + 20), 320 / (h + 20))
        img = review.glyph_picture(g, self.zoom, mark=self.mask)
        self._big = ImageTk.PhotoImage(img)
        self.big.create_image(4, 4, image=self._big, anchor="nw")
        out = g.origin in fixing.excluded(self.win.place)
        text = g.text if g.label == "word" else show_name(g.label)
        page = (g.origin or "").split("/")[0]
        self.info.configure(text=f"{text}\nfrom page {page}  ({g.origin})" + ("\nNOT USED from the next build on" if out else "")
                            + ("\nErasing: paint over the ink that does not belong, then Save." if self.erasing else ""))
        self.use_button.configure(text="Use it again" if out else "Do not use")
        self.erase_button.configure(text="Stop erasing" if self.erasing else "Erase ink")
        self.letters_button.state(["!disabled"] if g.label == "word" and len(g.text) > 1 else ["disabled"])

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
        self._show_glyph()

    def toggle_erase(self) -> None:
        if self.glyph is None:
            return
        self.erasing = not self.erasing
        if self.erasing and self.mask is None:
            self.mask = np.zeros(self.glyph.a.shape, bool)
        self._show_glyph()

    def _paint(self, e) -> None:
        if not self.erasing or self.glyph is None or self.mask is None:
            return
        pad = 10
        x, y = (e.x - 4) / self.zoom - pad, (e.y - 4) / self.zoom - pad
        h, w = self.mask.shape
        r = max(2.0, 5.0 / self.zoom * 2)
        yy, xx = np.ogrid[:h, :w]
        self.mask |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        self._show_glyph()

    def save_erase(self) -> None:
        if self.glyph is None or self.mask is None:
            return
        only_ink = self.mask & (np.asarray(self.glyph.a) > 0.02)
        fixing.erase(self.win.place, self.glyph.origin, only_ink if only_ink.any() else None)
        self.erasing = False
        self.win.changed()
        self.win.say("Saved. The ink goes when the library is built again." if only_ink.any() else "Nothing is erased from this glyph.")
        self._show_glyph()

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
