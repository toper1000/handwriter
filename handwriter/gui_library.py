"""The window "Libraries": make a library of one's own handwriting from photos of the written
template pages, choose between libraries, look at what the program made of the pages and correct
it.  Everything it does is done by ``libraries`` / ``making`` / ``fixing`` / ``review``; this
module is only the window.

    open_window(app)      app: the ``App`` of ``handwriter.gui`` (its root, its ImageView class)

Tabs: *How to* (what a library is, how to write and photograph), *Pages* (what to write on each
template page, its photo, analysis, building), *Rows* (the rows the program is not sure of),
*Glyphs* (every glyph of the built library).
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from pathlib import Path

from . import fixing, guidetext, libraries, making, places, review

GUIDE = Path(__file__).resolve().parent / "guide"


def guide_index() -> dict[str, dict]:
    """Page -> what ``tools/guide_pages.py`` says about its picture (file, rows)."""
    f = GUIDE / "index.json"
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    pages = data.get("pages", data) if isinstance(data, dict) else data
    if isinstance(pages, dict):
        return {k: v for k, v in pages.items() if isinstance(v, dict)}
    return {p["id"]: p for p in pages if isinstance(p, dict) and "id" in p}


def page_for_file(name: str, pages: list[str]) -> str | None:
    """Which template page a photo is, if its file name says so: ``W2.jpg``, ``a3_2.png``, ``F1 (2).jpg``."""
    stem = Path(name).stem.upper()
    for p in sorted(pages, key=len, reverse=True):
        if stem == p or re.match(rf"{re.escape(p)}(?![0-9A-Z])", stem):
            return p
    return None


def put_text(widget, text: str) -> None:
    """Show text with the little markup of ``guidetext`` in a tk.Text."""
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    # (*the name of a button* is shown like **bold**)
    text = re.sub("(?<![*])[*]([^*" + chr(10) + "]+)[*](?![*])", lambda m: "**" + m.group(1) + "**", text)
    for raw in text.splitlines():
        if raw.startswith("# "):
            widget.insert("end", raw[2:] + "\n", "h")
            continue
        tag = ("bullet",) if raw.startswith("- ") else ()
        line = ("•  " + raw[2:]) if tag else raw
        for k, part in enumerate(line.split("**")):
            widget.insert("end", part, tag + (("b",) if k % 2 else ()))
        widget.insert("end", "\n", tag)
    widget.configure(state="disabled")


def open_window(app):
    """Show the window (one per main window)."""
    win = getattr(app, "library_window", None)
    if win is not None and win.alive():
        win.top.lift()
        win.top.focus_force()
        return win
    app.library_window = LibraryWindow(app)
    return app.library_window


class LibraryWindow:
    def __init__(self, app):
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog, ttk
        self.tk, self.ttk, self.filedialog, self.messagebox, self.simpledialog = tk, ttk, filedialog, messagebox, simpledialog
        self.app = app
        self.top = tk.Toplevel(app.root)
        self.top.title("Libraries")
        from .gui import fit_geometry, least_size
        screen = self.top.winfo_screenwidth(), self.top.winfo_screenheight()
        self.top.geometry(fit_geometry("1320x860", *screen))  # (no larger than the screen: see ``gui.fit_geometry``)
        self.top.minsize(*least_size(1000, 640, *screen))
        self.jobs: queue.Queue = queue.Queue()
        self.busy = False
        self.place = places.find()
        self.reports: dict[tuple[str, str], making.PageReport] = {}  # (library, page) -> what the analysis said
        self.pending = 0  # corrections made since the library was built
        self.lib = None  # the built library that the Glyphs tab shows
        self._build()
        self.refresh()
        self.top.after(150, self._poll)

    def alive(self) -> bool:
        try:
            return bool(self.top.winfo_exists())
        except Exception:  # noqa: BLE001
            return False

    # ---- layout ----------------------------------------------------------------------------------
    def _build(self) -> None:
        tk, ttk = self.tk, self.ttk
        outer = ttk.Frame(self.top, padding=8)
        outer.pack(fill="both", expand=True)
        left = ttk.Frame(outer, width=240)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ttk.Label(left, text="Libraries", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.names = tk.Listbox(left, exportselection=False, height=10, activestyle="none")
        self.names.pack(fill="x", pady=(4, 6))
        self.names.bind("<<ListboxSelect>>", lambda e: self._picked())
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Button(row, text="New...", command=self.new).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Rename...", command=self.rename).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(row, text="Delete...", command=self.delete).pack(side="left", expand=True, fill="x")
        self.use_button = ttk.Button(left, text="Write with this library", command=self.use)
        self.use_button.pack(fill="x", pady=(8, 4))
        self.about = ttk.Label(left, text="", wraplength=228, justify="left", foreground="#444")
        self.about.pack(anchor="w", pady=(6, 0))
        right = ttk.Frame(outer)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        foot = ttk.Frame(right)
        foot.pack(side="bottom", fill="x", pady=(6, 0))
        self.progress = ttk.Progressbar(foot, mode="indeterminate", length=160)
        self.progress.pack(side="right")
        self.status = ttk.Label(foot, text="", anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        self._tab_howto()
        self._tab_pages()
        from . import gui_review
        self.rows_tab = gui_review.RowsTab(self)
        self.glyphs_tab = gui_review.GlyphsTab(self)
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self._tab_changed())
        self.top.bind("<Control-KeyPress>", self._ctrl_key)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def _text(self, master, height: int = 10):
        tk, ttk = self.tk, self.ttk
        frame = ttk.Frame(master)
        t = tk.Text(frame, wrap="word", height=height, padx=10, pady=8, font=("Segoe UI", 10), relief="flat",
                    background="#fbfbfb", spacing1=2, spacing3=3)
        sb = ttk.Scrollbar(frame, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)
        t.tag_configure("h", font=("Segoe UI", 12, "bold"), spacing1=12, spacing3=4)
        t.tag_configure("b", font=("Segoe UI", 10, "bold"))
        t.tag_configure("bullet", lmargin1=12, lmargin2=30)
        return frame, t

    def _tab_howto(self) -> None:
        frame, t = self._text(self.tabs)
        put_text(t, guidetext.OVERVIEW)
        self.tabs.add(frame, text="  How to  ")

    def _tab_pages(self) -> None:
        tk, ttk = self.tk, self.ttk
        tab = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tab, text="  Pages  ")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        self.pages = ttk.Treeview(left, columns=("what", "photo", "state"), height=16, selectmode="browse")
        self.pages.heading("#0", text="Page")
        self.pages.heading("what", text="What is on it")
        self.pages.heading("photo", text="Photo")
        self.pages.heading("state", text="Analysis")
        self.pages.column("#0", width=52, stretch=False)
        self.pages.column("what", width=210, stretch=False)
        self.pages.column("photo", width=50, stretch=False, anchor="center")
        self.pages.column("state", width=150, stretch=False)
        # (the buttons first, at the foot: in a window too low for the whole list the list gives
        # way - it scrolls -, not "Build library")
        b = ttk.Frame(left)
        b.pack(side="bottom", fill="x", pady=(6, 0))
        self.pages.pack(fill="y", expand=True)
        self.pages.tag_configure("doubt", foreground="#b05a00")
        self.pages.tag_configure("good", foreground="#1a7a1a")
        self.pages.bind("<<TreeviewSelect>>", lambda e: self._page_picked())
        ttk.Button(b, text="Add photo...", command=self.add_photo).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(b, text="Add several...", command=self.add_photos).grid(row=0, column=1, sticky="ew")
        self.analyse_one = ttk.Button(b, text="Analyse this page", command=lambda: self.analyse([self._page()]))
        self.analyse_one.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.analyse_all = ttk.Button(b, text="Analyse all new", command=lambda: self.analyse(None))
        self.analyse_all.grid(row=1, column=1, sticky="ew", pady=4)
        self.build_button = ttk.Button(b, text="Build library", command=self.build)
        self.build_button.grid(row=2, column=0, columnspan=2, sticky="ew")
        b.columnconfigure(0, weight=1)
        b.columnconfigure(1, weight=1)
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        top = ttk.Frame(right)
        top.pack(fill="x")
        self.show_what = tk.StringVar(value="write")
        ttk.Radiobutton(top, text="your photo", value="photo", variable=self.show_what,
                        command=self._page_picked).pack(side="right")
        ttk.Radiobutton(top, text="what to write", value="write", variable=self.show_what,
                        command=self._page_picked).pack(side="right", padx=8)
        # (the title after the two choices: in a narrow window it is the title that is cut short)
        self.page_title = ttk.Label(top, text="", font=("Segoe UI", 10, "bold"))
        self.page_title.pack(side="left")
        self.page_view = self.app.ImageView(right)
        self.page_view.pack(fill="both", expand=True, pady=(4, 0))
        self.page_note = ttk.Label(right, text="", wraplength=760, justify="left", foreground="#444")
        self.page_note.pack(anchor="w", pady=(4, 0))

    # ---- libraries -------------------------------------------------------------------------------
    def refresh(self, keep_page: bool = True) -> None:
        """Everything on the window from the files (after any change)."""
        all_places = places.everything()
        current = places.find()
        self.names.delete(0, "end")
        for p in all_places:
            self.names.insert("end", ("● " if current and p.root == current.root else "    ") + p.name)
        if self.place is not None and not any(p.root == self.place.root for p in all_places):
            self.place = None
        if self.place is None:
            self.place = current if current and any(p.root == current.root for p in all_places) else (all_places[0] if all_places else None)
        for i, p in enumerate(all_places):
            if self.place and p.root == self.place.root:
                self.names.selection_set(i)
        self._about()
        self._fill_pages(keep_page)
        self.rows_tab.refresh()
        self.glyphs_tab.refresh()

    def _about(self) -> None:
        if self.place is None:
            self.about.configure(text="No library yet.\n\nPress New... and give it a name (yours, for instance), then follow "
                                      "the tab How to.")
            self.use_button.state(["disabled"])
            return
        s = libraries.summary(self.place)
        current = places.find()
        mine = current is not None and current.root == self.place.root
        lines = [self.place.name + ("  (in use)" if mine else "")]
        if s["built"]:
            lines.append(f"{s['glyphs']} glyphs, {s['words']} of them written words")
            lines.append(f"from {len(s['pages'])} pages; built {s['when']}")
        else:
            lines.append("not built yet")
        if self.pending:
            lines.append(f"\n{self.pending} correction{'s' if self.pending > 1 else ''} since it was built: "
                         "press Build library (tab Pages) to apply.")
        self.about.configure(text="\n".join(lines))
        self.use_button.state(["!disabled"] if s["built"] and not mine else ["disabled"])
        if getattr(self, "glyphs_tab", None) is not None:
            self.glyphs_tab.waiting()

    def _picked(self) -> None:
        sel = self.names.curselection()
        all_places = places.everything()
        if sel and sel[0] < len(all_places) and not self.busy:
            if self.place is None or all_places[sel[0]].root != self.place.root:
                if not self.glyphs_tab.leave():  # (ink of a glyph of this library that is not saved: he stays)
                    self.refresh()
                    return
                self.place = all_places[sel[0]]
                self.pending = 0
                self.lib = None
                self.refresh(keep_page=False)
        elif self.busy:
            self.refresh()

    def new(self) -> None:
        name = self.simpledialog.askstring("New library", "A name for the library (yours, for instance):", parent=self.top)
        if not name:
            return
        try:
            self.place = libraries.create(name)
        except ValueError as e:
            self.messagebox.showwarning("New library", str(e), parent=self.top)
            return
        self.pending, self.lib = 0, None
        self.refresh(keep_page=False)
        self.tabs.select(1)
        self.say("Now write the pages (pick one to see what goes on it), photograph them, and add the photos.")

    def rename(self) -> None:
        if self.place is None or self.busy:
            return
        name = self.simpledialog.askstring("Rename library", "New name:", initialvalue=self.place.name, parent=self.top)
        if not name or name == self.place.name:
            return
        try:
            self.place = libraries.rename(self.place, name)
        except (ValueError, OSError) as e:
            self.messagebox.showwarning("Rename library", str(e), parent=self.top)
            return
        self.app.library_changed()
        self.refresh()

    def delete(self) -> None:
        if self.place is None or self.busy:
            return
        if not self.messagebox.askokcancel("Delete library", f"Put the library \"{self.place.name}\" away?\n\nIt is not erased: "
                                           "it is moved to the folder libraries/.trash and can be moved back by hand.",
                                           parent=self.top):
            return
        try:
            libraries.put_away(self.place)
        except OSError as e:
            self.messagebox.showwarning("Delete library", str(e), parent=self.top)
            return
        self.place, self.lib, self.pending = None, None, 0
        self.app.library_changed()
        self.refresh(keep_page=False)

    def use(self) -> None:
        if self.place is None or not self.place.built:
            return
        places.use(self.place, remember=True)
        self.app.library_changed()
        self.refresh()
        self.say(f"The main window now writes with \"{self.place.name}\".")

    # ---- pages -----------------------------------------------------------------------------------
    def _page(self) -> str | None:
        sel = self.pages.selection()
        return sel[0] if sel else None

    def _fill_pages(self, keep: bool = True) -> None:
        before = self._page() if keep else None
        self.pages.delete(*self.pages.get_children())
        table = making.photos(self.place) if self.place else {}
        done = set(making.analysed(self.place)) if self.place else set()
        for p in making.template_pages():
            state, tag = "", ()
            rep = self.reports.get((self.place.name, p.id)) if self.place else None
            if p.id in done:
                if rep is None:
                    state, tag = "analysed", ("good",)
                elif rep.ok:
                    state, tag = "understood", ("good",)
                else:
                    n = len(rep.doubtful) + len(rep.notes)
                    state, tag = f"{n} row{'s' if n > 1 else ''} to look at", ("doubt",)
            elif p.id in table:
                state = "not analysed yet"
            self.pages.insert("", "end", iid=p.id, text=p.id, values=(p.title, "yes" if p.id in table else "-", state), tags=tag)
        first = before if before and self.pages.exists(before) else (self.pages.get_children() or [None])[0]
        if first:
            self.pages.selection_set(first)
        enabled = ["!disabled"] if self.place is not None and not self.busy else ["disabled"]
        for w in (self.analyse_one, self.analyse_all, self.build_button):
            w.state(enabled)

    def _page_picked(self) -> None:
        from PIL import Image
        page = self._page()
        if page is None:
            return
        tpage = making.template_page(page)
        self.page_title.configure(text=f"Page {page} - {tpage.title}")
        table = making.photos(self.place) if self.place else {}
        img, note = None, ""
        if self.show_what.get() == "photo" and page in table:
            try:
                from .gui import photo_image
                img = photo_image(self.place.root / "photos" / table[page])
            except Exception as e:  # noqa: BLE001
                note = f"The photo cannot be shown: {e}"
        else:
            if self.show_what.get() == "photo":
                note = "No photo of this page yet: press Add photo... - until then, this is what to write.  "
            info = guide_index().get(page)
            f = GUIDE / (info.get("file", f"{page}.png") if info else f"{page}.png")
            if f.exists():
                img = Image.open(f).convert("RGB")
            else:
                note += "(The picture of this page is missing: run  python -m tools.guide_pages .)"
        self.page_view.show(img)
        rep = self.reports.get((self.place.name, page)) if self.place else None
        if rep is not None and not rep.ok:
            note += "  ".join(rep.words[:2]) + ("  " if rep.notes else "") + \
                f"{len(rep.doubtful)} row(s) to look at: open the tab Rows."
        self.page_note.configure(text=note or "Wheel = zoom, drag = move, double click = the whole page.")

    def add_photo(self) -> None:
        page = self._page()
        if self.place is None:
            self.messagebox.showinfo("Add photo", "Make a library first: press New...", parent=self.top)
            return
        if page is None or self.busy:
            return
        f = self.filedialog.askopenfilename(parent=self.top, title=f"The photo of page {page}",
                                            filetypes=[("Photos", "*.jpg *.jpeg *.png"), ("All files", "*.*")])
        if f:
            self._take({page: Path(f)})

    def add_photos(self) -> None:
        if self.place is None:
            self.messagebox.showinfo("Add photos", "Make a library first: press New...", parent=self.top)
            return
        if self.busy:
            return
        files = self.filedialog.askopenfilenames(parent=self.top, title="Photos named after their pages (W1.jpg, A3.jpg ...)",
                                                 filetypes=[("Photos", "*.jpg *.jpeg *.png"), ("All files", "*.*")])
        ids = [p.id for p in making.template_pages()]
        take, unknown = {}, []
        for f in files:
            page = page_for_file(Path(f).name, ids)
            if page is None or page in take:
                unknown.append(Path(f).name)
            else:
                take[page] = Path(f)
        if unknown:
            self.messagebox.showinfo("Add photos", "These files do not say which page they are (their name must begin with the "
                                     "page code, like W2.jpg or A3_2.jpg), or a page was named twice:\n\n" + "\n".join(unknown[:12])
                                     + "\n\nAdd them one by one: pick the page, then Add photo...", parent=self.top)
        if take:
            self._take(take)

    def _take(self, photos: dict[str, Path]) -> None:
        table = making.photos(self.place)
        again = [p for p in photos if p in table]
        if again and not self.messagebox.askokcancel(
                "Add photo", f"Page{'s' if len(again) > 1 else ''} {', '.join(again)} ha{'ve' if len(again) > 1 else 's'} a photo "
                "already. Replace it? Its analysis is made again (what you said about its rows is kept).", parent=self.top):
            photos = {p: f for p, f in photos.items() if p not in again}
        for page, f in photos.items():
            try:
                making.set_photo(self.place, page, f)
                self.reports.pop((self.place.name, page), None)
            except (OSError, ValueError, KeyError) as e:
                self.messagebox.showwarning("Add photo", f"{page}: {e}", parent=self.top)
        self.refresh()
        if photos:
            self.say(f"{len(photos)} photo{'s' if len(photos) > 1 else ''} added. Press Analyse all new.")

    # ---- work in the background ------------------------------------------------------------------
    def say(self, text: str) -> None:
        self.status.configure(text=text)

    def work(self, what: str, job) -> None:
        """Run ``job(log)`` in a thread; it returns (kind, data) for ``_done``."""
        if self.busy:
            return
        self.busy, self.started, self.what = True, time.time(), what
        self.progress.start(12)
        self.say(what)
        self._fill_pages()

        def run():
            try:
                self.jobs.put(job(lambda s: self.jobs.put(("log", s))))
            except Exception as e:  # noqa: BLE001  (shown to the user, with its kind)
                self.jobs.put(("failed", f"{type(e).__name__}: {e}"))
        threading.Thread(target=run, daemon=True).start()

    def _poll(self) -> None:
        if not self.alive():
            return
        try:
            while True:
                kind, data = self.jobs.get_nowait()
                if kind == "log":
                    self.what = str(data)
                    continue
                self.busy = False
                self.progress.stop()
                self._done(kind, data)
        except queue.Empty:
            if self.busy:
                self.say(f"{self.what}   {int(time.time() - self.started)} s")
        self.top.after(150, self._poll)

    def _done(self, kind: str, data) -> None:
        if kind == "failed":
            self.say("Failed.")
            self.messagebox.showerror("Libraries", str(data), parent=self.top)
        elif kind == "analysed":
            reports, failed = data
            for rep in reports:
                self.reports[(self.place.name, rep.page)] = rep
            doubt = sum(len(r.doubtful) + len(r.notes) for r in reports)
            self.say(f"{len(reports)} page{'s' if len(reports) != 1 else ''} analysed; "
                     + (f"{doubt} row{'s' if doubt != 1 else ''} to look at (tab Rows)." if doubt else "everything understood.")
                     + (f"  Failed: {'; '.join(failed)}" if failed else ""))
            if failed:
                self.messagebox.showwarning("Analysis", "These pages could not be analysed:\n\n" + "\n".join(failed) +
                                            "\n\nIs the whole page in the photo, sharp and evenly lit? (tab How to)", parent=self.top)
        elif kind == "cut":  # (a piece of ink divided on the tab Rows: only that tab changes, and keeps its view)
            self.rows_tab.cut_done(*data)
            self._fill_pages()
            return
        elif kind == "built":
            self.pending, self.lib = 0, None
            self.say(f"Library built: {data['glyphs']} glyphs of {data['symbols']} symbols, {data['words']} written words.")
            if places.find() is not None and places.find().root == self.place.root:
                self.app.library_changed()
        self.refresh()

    def analyse(self, pages: list[str | None] | None) -> None:
        if self.place is None or self.busy:
            return
        table = making.photos(self.place)
        done = set(making.analysed(self.place))
        todo = [p for p in pages if p] if pages is not None else [p for p in sorted(table) if p not in done]
        todo = [p for p in todo if p in table]
        if not todo:
            self.say("Nothing to analyse: add the photo of a page first." if pages is None or not table
                     else "This page has no photo yet: press Add photo...")
            return
        place = self.place

        def job(log):
            reports, failed = [], []
            for i, page in enumerate(todo, 1):
                log(f"Analysing page {page} ({i} of {len(todo)}): about a minute each")
                try:
                    reports.append(making.analyse(place, page))
                except Exception as e:  # noqa: BLE001
                    failed.append(f"{page}: {type(e).__name__}: {e}")
            return "analysed", (reports, failed)
        self.work(f"Analysing {len(todo)} page{'s' if len(todo) > 1 else ''}", job)

    def build(self) -> None:
        if self.place is None or self.busy or not self.glyphs_tab.leave():
            return
        if not making.analysed(self.place):
            self.say("Nothing to build from yet: add photos and analyse them first.")
            return
        place = self.place
        self.work("Building the library: a minute or two", lambda log: ("built", making.build(place, log)))

    def changed(self, n: int = 1) -> None:
        """A correction was recorded: the library has to be built again for it to count."""
        self.pending += n
        self._about()

    def _ctrl_key(self, e):
        """Ctrl and a key: Undo, Redo and Save of the ink of a glyph (tab Glyphs) - not while
        something is typed into a field."""
        w = self.top.focus_get()
        if self.tabs.index("current") != 3 or (w is not None and w.winfo_class() in ("Entry", "TEntry", "Text", "TCombobox")):
            return None
        return self.glyphs_tab.key(e)

    def close(self) -> None:
        """The window is closed: ink that was drawn on a glyph and not saved is asked about."""
        if self.busy or self.glyphs_tab.leave():
            self.top.destroy()

    def applied(self) -> None:
        """A correction was put into the built library itself (``fixing.apply_cuts``): the main
        window, if it writes with this library, loads it anew for its next render."""
        current = places.find()
        if current is not None and self.place is not None and current.root == self.place.root:
            self.app.library_changed()

    def _tab_changed(self) -> None:
        tab = self.tabs.index("current")
        if tab == 2:
            self.rows_tab.shown()
        elif tab == 3:
            self.glyphs_tab.shown()


def inspect_dialog(app, hit) -> None:
    """What stands at a clicked place of a rendered page: where its ink comes from, and the ways
    to keep it from being written like that again."""
    import tkinter as tk
    from tkinter import ttk

    from PIL import ImageTk
    place = places.find()
    g = hit.glyph
    o = review.origin_of(g)
    top = tk.Toplevel(app.root)
    top.title("Where this comes from")
    top.transient(app.root)
    body = ttk.Frame(top, padding=12)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=o.title[:1].upper() + o.title[1:], font=("Segoe UI", 11, "bold")).pack(anchor="w")
    ttk.Label(body, text=(o.note + ("  " if o.note else "") + f"(line {hit.src_line} of the solution)").strip(),
              foreground="#444").pack(anchor="w")
    # (on a low screen the picture is smaller: the rows of buttons under it must be on the screen,
    # and the three lines that may be said under them after a cut was saved)
    tall = max(80, min(260, top.winfo_screenheight() - 510))
    scale = min(2.0, 700 / max(g.a.shape[1] + 20, 1), tall / max(g.a.shape[0] + 20, 1))
    top._img = ImageTk.PhotoImage(review.glyph_picture(g, scale))
    shown = ttk.Label(body, image=top._img, relief="solid", borderwidth=1)
    shown.pack(anchor="w", pady=8)
    said = ttk.Label(body, text="", foreground="#1a7a1a", wraplength=700, justify="left")

    def tell(text: str) -> None:
        said.configure(text=text)

    saved: dict[str, list[int]] = {}  # written word -> the cuts saved for it while this window is open
    waiting: set[str] = set()  # ... those of them that only Build library puts into the library

    def after_letters(s) -> None:
        """The letters of a piece's word were saved in their editor: the word is shown as the next
        render writes it (same seed) - at once, nobody has to render the page for one word."""
        if not top.winfo_exists():
            return
        win = getattr(app, "library_window", None)
        lib = win.lib if win is not None and win.alive() and win.place is not None and win.place.root == place.root else None
        if s.back:
            saved.pop(s.origin, None)
        elif s.cuts is not None:
            saved[s.origin] = list(s.cuts)
        if s.applied is False:
            waiting.add(s.origin)
        elif s.applied:
            waiting.discard(s.origin)
        build = "Libraries... > Build library (a minute or two), then render again."
        if lib is None or (s.back and not s.applied):
            # (cuts taken back that only a build can take back: how the program then cuts the word, the build says)
            tell(("Your cuts were taken back. " if s.back else "Saved. ")
                 + ("It counts after the library is built again: " + build if s.origin in waiting else "Render again to see the word."))
            return
        struck = {origin: fixing.struck(place, origin) for _, _, origin, _, _ in o.pieces}
        tell("One moment ...")
        top.update_idletasks()
        res = review.word_again(lib, g, saved, struck)
        when = "  The new cuts are not in the library yet: " + build if waiting else ""
        if res.glyph is None:
            tell(res.note[:1].upper() + res.note[1:] + when)
            return
        top._img = ImageTk.PhotoImage(review.glyph_picture(res.glyph, scale))
        shown.configure(image=top._img)
        if s.ticks:
            # (a letter that is - or is no longer - kept out of other words: other pieces are there
            # to choose from, for this word and for the words before it on the page)
            tell("Saved. Letters you keep out of other words (or let back in) can change which pieces the words of "
                 "the page are written from: render again to see." + when)
            return
        tell(("Above: the word as the next render writes it, with the same seed." if not when else
              "Above: the word as it will be written with the new cuts.") + when)

    if place is None:
        ttk.Label(body, text="There is no library to correct.").pack(anchor="w")
    elif o.kind == "assembled":
        ttk.Label(body, text="It was put together from these pieces. If one of them looks wrong - a letter that is not really that\n"
                             "letter, a stroke of a neighbour hanging on - forbid its letters: they are no longer taken for other\n"
                             "words (the written word itself is still used whole). Or open the word the piece comes from (Its\n"
                             "letters...) and move the place where it is cut: after Save the word is shown here as it will be written.",
                  justify="left").pack(anchor="w")
        grid = ttk.Frame(body)
        grid.pack(anchor="w", pady=6)
        for r, (letters, word, origin, k0, k1) in enumerate(o.pieces):
            ttk.Label(grid, text=f"\u00ab{letters}\u00bb", font=("Segoe UI", 11, "bold")).grid(row=r, column=0, sticky="w", padx=(0, 10))
            ttk.Label(grid, text=f"from your \u00ab{word}\u00bb  ({origin})").grid(row=r, column=1, sticky="w", padx=(0, 14))

            def forbid(origin=origin, k0=k0, k1=k1, letters=letters, word=word) -> None:
                fixing.strike(place, origin, range(k0, k1), "the user saw it wrong on a rendered page")
                tell(f"Done: \u00ab{letters}\u00bb of \u00ab{word}\u00bb is not reused any more. Render again to see the word written "
                     "from other pieces.")
            ttk.Button(grid, text="Do not reuse these letters", command=forbid).grid(row=r, column=2, sticky="e", pady=1)

            def letters(origin=origin, word=word) -> None:
                # the written word the piece comes from, in the editor of its letters (where it is cut)
                from types import SimpleNamespace
                win = open_window(app)
                if win.place is None or win.place.root != place.root:
                    # (the page was written with ``place``: a word of the same name in another library is another word)
                    tell(f"The window Libraries shows another library: pick \"{place.name}\" there, then press this again.")
                    return
                tab = win.glyphs_tab
                tab.go_to(SimpleNamespace(label="word", text=word, origin=origin))
                if tab.glyph is not None and tab.glyph.origin == origin:
                    tab.letters(after=after_letters)
            ttk.Button(grid, text="Its letters...", command=letters).grid(row=r, column=3, sticky="e", padx=(6, 0), pady=1)
    elif o.kind in ("written", "symbol"):
        page = o.origin.split("/")[0]
        ttk.Label(body, text=f"It is one of your own glyphs: {o.origin}  (page {page} of your template).", justify="left").pack(anchor="w")
        bar = ttk.Frame(body)
        bar.pack(anchor="w", pady=6)

        def forbid() -> None:
            fixing.exclude(place, o.origin, "the user saw it wrong on a rendered page")
            win = getattr(app, "library_window", None)
            if win is not None and win.alive():
                win.changed()
            tell("Noted. It is left out when the library is built again: Libraries... > Build library "
                 "(a minute or two), then render again.")

        def show() -> None:
            win = open_window(app)
            win.glyphs_tab.go_to(g)
        ttk.Button(bar, text="Do not use this glyph", command=forbid).pack(side="left")
        ttk.Button(bar, text="Show it among the glyphs", command=show).pack(side="left", padx=8)
    else:
        ttk.Label(body, text="There is nothing of yours to correct here.").pack(anchor="w")
    said.pack(anchor="w", pady=(6, 0))
    ttk.Button(body, text="Close", command=top.destroy).pack(anchor="e", pady=(8, 0))
