"""Can every control of a window be reached?  For the tests of the windows on a small screen.

A window is laid out only when it is on the screen, so the tests put it there unseen: clear as
glass and far outside the screen (``unseen``).  ``cut_off`` then names the controls that cannot be
seen whole - outside the window or one of the frames they lie in, given less height than they ask
for, or not shown at all.  What lies in a canvas is not counted: it is drawn, or it scrolls."""
from __future__ import annotations

CONTROLS = {"TButton", "TCheckbutton", "TEntry", "TCombobox", "TScale", "TRadiobutton", "Button", "Checkbutton", "Entry",
            "Listbox", "TSpinbox", "TMenubutton", "TProgressbar"}
BUTTONS = {"TButton", "Button", "TCheckbutton", "Checkbutton", "TRadiobutton"}  # what cannot be read when it is narrower than its words
ROWS = {"TFrame", "Frame", "TLabelframe"}


def unseen(top, size: str, least: tuple[int, int] | None = (300, 300)) -> None:
    """Lay the window out at ``size`` ("1280x650") without showing it.  ``least``: the smallest
    size it lets itself be given, as on a screen that small (None: as the program set it)."""
    top.attributes("-alpha", 0.0)
    if least is not None:
        top.minsize(*least)
    top.geometry(size + "+-20000+-20000")
    top.deiconify()
    for _ in range(3):
        top.update()


def _name(w) -> str:
    text = str(w.cget("text")) if "text" in w.keys() else ""
    return f"«{text[:28]}»" if text else w.winfo_class()


def cut_off(top) -> list[str]:
    out: list[str] = []

    def rect(w):
        return w.winfo_rootx(), w.winfo_rooty(), w.winfo_rootx() + w.winfo_width(), w.winfo_rooty() + w.winfo_height()

    def walk(w, clip):
        for c in w.winfo_children():
            cls = c.winfo_class()
            if cls == "Toplevel":
                continue
            if not c.winfo_viewable():
                if c.winfo_manager() and w.winfo_viewable():
                    if cls in CONTROLS:
                        out.append(f"{_name(c)} is not shown")
                    elif cls in ROWS and any(x.winfo_class() in CONTROLS for x in c.winfo_children()):
                        out.append(f"a row of controls is not shown ({_name(next(x for x in c.winfo_children() if x.winfo_class() in CONTROLS))} ...)")
                continue
            r = rect(c)
            if cls in CONTROLS:
                if r[3] > clip[3] + 1 or r[1] < clip[1] - 1:
                    out.append(f"{_name(c)} is {max(r[3] - clip[3], clip[1] - r[1])} px outside (up/down)")
                elif r[2] > clip[2] + 1 or r[0] < clip[0] - 1:
                    out.append(f"{_name(c)} is {max(r[2] - clip[2], clip[0] - r[0])} px outside (left/right)")
                elif c.winfo_height() < c.winfo_reqheight() - 1:
                    out.append(f"{_name(c)} is squeezed to {c.winfo_height()} of {c.winfo_reqheight()} px")
                elif cls in BUTTONS and c.winfo_width() < c.winfo_reqwidth() - 1:
                    # (a button that came last in a packed row: 11 px of "Leave this row out" on a
                    # page of symbols, whose field has the longer label - found 2026-12-18)
                    out.append(f"{_name(c)} is squeezed to {c.winfo_width()} of {c.winfo_reqwidth()} px wide")
            if cls == "Canvas":
                continue
            walk(c, (max(clip[0], r[0]), max(clip[1], r[1]), min(clip[2], r[2]), min(clip[3], r[3])))

    walk(top, rect(top))
    return out


def every_tab(top, tabs) -> dict[str, list[str]]:
    """``cut_off`` for every tab of a window: {tab: what cannot be reached} - only tabs with something."""
    bad: dict[str, list[str]] = {}
    for i in range(tabs.index("end")):
        tabs.select(i)
        for _ in range(3):
            top.update()
        found = cut_off(top)
        if found:
            bad[tabs.tab(i, "text").strip()] = found
    tabs.select(0)
    top.update()
    return bad
