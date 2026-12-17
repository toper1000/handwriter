"""The window "Libraries" (``handwriter/gui_library.py``, ``gui_review.py``): it opens on no
library and on a new one, shows the template pages with their pictures, takes photos, and its
review tabs record what the user does.  (Analysis and building themselves are tested without the
window; a photo is not analysed here.)"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from handwriter import fixing, gui, gui_library, libraries, making, places
import inkpage


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITER_LIBRARIES", str(tmp_path / "libraries"))
    monkeypatch.delenv("HANDWRITER_LIBRARY", raising=False)
    monkeypatch.setattr(places, "_current", None)
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    root.withdraw()
    yield app
    places.use(None)
    try:
        root.destroy()
    except Exception:  # noqa: BLE001
        pass


def test_the_guide_has_a_picture_of_every_template_page():
    index = gui_library.guide_index()
    for p in making.template_pages(extras=True):
        assert p.id in index, p.id
        f = gui_library.GUIDE / index[p.id].get("file", f"{p.id}.png")
        assert f.exists() and f.stat().st_size > 5000, f
        assert index[p.id]["n_rows"] == len(p.rows) - 1  # (the pictures are those of the template as it is now)


def test_the_window_opens_without_a_library_and_makes_one(app, tmp_path, monkeypatch):
    assert "no library yet" in app.library_label.cget("text")
    win = gui_library.open_window(app)
    win.top.withdraw()
    assert win.place is None and "No library yet" in win.about.cget("text")
    assert win.names.size() == 0 and len(win.pages.get_children()) == 15
    for t in range(4):  # every tab can be looked at with nothing there
        win.tabs.select(t)
        win.top.update()
    # New...
    monkeypatch.setattr(win.simpledialog, "askstring", lambda *a, **k: "Anna")
    win.new()
    assert win.place is not None and win.place.name == "Anna" and [p.name for p in places.everything()] == ["Anna"]
    assert win.names.get(0).endswith("Anna") and "not built yet" in win.about.cget("text")
    # a photo for the page that is picked, and several named after their pages
    shot = tmp_path / "IMG_7.jpg"
    shot.write_bytes(b"not really a photo")
    monkeypatch.setattr(win.messagebox, "askokcancel", lambda *a, **k: True)
    monkeypatch.setattr(win.messagebox, "showinfo", lambda *a, **k: None)
    win.pages.selection_set("W3")
    monkeypatch.setattr(win.filedialog, "askopenfilename", lambda **k: str(shot))
    win.add_photo()
    named = []
    for name in ("W1.jpg", "a2_1.jpg", "holiday.jpg"):
        f = tmp_path / name
        f.write_bytes(b"x")
        named.append(str(f))
    monkeypatch.setattr(win.filedialog, "askopenfilenames", lambda **k: named)
    win.add_photos()
    assert making.photos(win.place) == {"W3": "W3.jpg", "W1": "W1.jpg", "A2": "A2.jpg"}
    assert win.pages.item("W3", "values")[1] == "yes" and win.pages.item("W2", "values")[1] == "-"
    assert win.pages.item("A2", "values")[2] == "not analysed yet"
    # the page shows what to write (its picture); nothing is built, so the main window has nothing to write with
    win.pages.selection_set("A7")
    win.top.update()
    assert win.page_view.img is not None and "A7" in win.page_title.cget("text")
    assert win.use_button.instate(["disabled"])
    # rename, put away
    monkeypatch.setattr(win.simpledialog, "askstring", lambda *a, **k: "Anna K")
    win.rename()
    assert [p.name for p in places.everything()] == ["Anna K"]
    win.delete()
    assert places.everything() == [] and win.place is None and (tmp_path / "libraries" / libraries.TRASH).is_dir()
    assert gui_library.open_window(app) is win  # one window per main window


def mouse_at(tab, x: float, y: float) -> SimpleNamespace:
    """The mouse over the place (x, y) of the picture of the glyph that is picked on the tab Glyphs
    (pixels of the glyph's own picture)."""
    from handwriter.glyphedit import ROOM
    v = tab.big
    return SimpleNamespace(x=(x + ROOM - v.ox) * v.scale, y=(y + ROOM - v.oy) * v.scale)


def test_the_review_tabs_record_what_the_user_does(app, monkeypatch):
    place = libraries.create("Anna")
    # a built library of two glyphs, as the Glyphs tab finds it
    from handwriter.library import Glyph, Library
    lib = Library()
    a = np.zeros((60, 50), np.float32)
    a[10:50, 20:28] = 1.5
    lib.add(Glyph(0, "1", 0, "template", "A1/L1/3", 20, 50, 8, 40, 0, a=a.copy()))
    word = np.zeros((80, 200), np.float32)
    word[20:70, 10:190] = 1.2
    lib.add(Glyph(0, "word", 0, "template", "W3/L2/1", 0, 70, 180, 50, 0, text="так", a=word))
    lib.save(place.library)
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(3)
    win.top.update()
    tab = win.glyphs_tab
    assert tab.keys == ["1"] and len(tab.glyphs) == 1 and tab.glyph.origin == "A1/L1/3"
    tab.toggle_use()
    assert fixing.excluded(place) == {"A1/L1/3"} and win.pending == 1 and "correction" in win.about.cget("text")
    tab.toggle_use()
    assert fixing.excluded(place) == set()
    # its ink: a corner of the stroke rubbed out under the mouse, saved (the editor itself: see below)
    tab.tool.set("erase")
    tab._tool_picked()
    there = mouse_at(tab, 22, 12)
    tab._pressed(there)
    tab._released(there)
    assert tab.edit.changed and tab.save_ink() and not tab.edit.changed
    edit = fixing.ink_edit(place, "A1/L1/3")
    assert edit is not None and edit.ink[12, 22] == 0 and edit.ink[45, 22] > 1.4 and edit.ink[12, 5] == 0  # only where it was rubbed
    assert np.allclose(edit.was, a, atol=2e-4) and edit.at == (0, 0)
    # words: the letters of one
    tab.kind.set("words")
    tab._fill_list()
    assert tab.keys == ["так"] and tab.glyph.label == "word" and tab.letters_button.instate(["!disabled"])
    fixing.strike(place, "W3/L2/1", [1])
    assert fixing.struck(place, "W3/L2/1") == {1}
    # the Rows tab with nothing analysed says so and does not fall over
    win.tabs.select(2)
    win.top.update()
    assert "Nothing analysed yet" in win.rows_tab.count.cget("text")
    win.rows_tab.go_to("A1", 3)  # (asked for from a glyph of a page that is not analysed here)
    assert "not one of this library" in win.status.cget("text")


def test_every_control_of_the_window_libraries_can_be_reached_on_a_small_screen(app):
    """The window "Libraries" with an analysed page and a built library, as small as a screen of
    1093 x 614 leaves it (a laptop of 1366 x 768 at a display scale of 125 %): every button of
    every tab is there - "Build library" under the list of pages, the buttons under the picture
    of a row."""
    import guifit
    from handwriter.library import Glyph, Library
    place = libraries.create("Anna")
    inkpage.make(place)
    lib = Library()
    a = np.zeros((60, 50), np.float32)
    a[10:50, 20:28] = 1.5
    lib.add(Glyph(0, "1", 0, "template", "A1/L1/3", 20, 50, 8, 40, 0, a=a.copy()))
    word = np.zeros((80, 200), np.float32)
    word[20:70, 10:190] = 1.2
    lib.add(Glyph(0, "word", 0, "template", "W3/L2/1", 0, 70, 180, 50, 0, text="так", a=word))
    lib.save(place.library)
    guifit.unseen(app.root, "1280x650")
    win = gui_library.open_window(app)
    from handwriter import gui_review
    for size in ("1320x860", "1093x550", "1000x520"):
        guifit.unseen(win.top, size)
        assert guifit.every_tab(win.top, win.tabs) == {}, size
        # ... and the tab Rows on a page of SYMBOLS: its field has the longer label ("Leave this
        # row out", packed last, was 11 px wide at 1093 px - and no test had looked at its width)
        win.tabs.select(2)
        win.rows_tab.label.configure(text=gui_review.TEMPLATE_ROW)
        for _ in range(3):
            win.top.update()
        assert guifit.cut_off(win.top) == [], size
        win.rows_tab.label.configure(text=gui_review.WRITTEN)
        win.tabs.select(0)


def test_a_click_on_a_rendered_page_opens_what_stands_there(app, monkeypatch):
    place = libraries.create("Anna")
    places.use(place)
    opened = []
    monkeypatch.setattr(gui_library, "inspect_dialog", lambda a, hit: opened.append(hit))
    g = SimpleNamespace(label="word", a=np.ones((128, 384), np.float32), ox=0, oy=118, text="так", origin="W3/L2/1",
                        source="template", meta={})
    ink = SimpleNamespace(g=g, x=0.0, y=0.0, sx=1.0, sy=1.0, fixed=False)
    layout = SimpleNamespace(lines=[SimpleNamespace(u=2.0, v=5.0, slope=0.0, src_line=3, box=SimpleNamespace(inks=[ink]))])
    app.rendered = SimpleNamespace(pages=[layout])
    app.rendered_on = ["page.jpg"]
    app.shown = 0
    from PIL import Image

    from handwriter import pipeline
    app.result.img = Image.new("RGB", (1000, 1400), "white")
    app.result.scale, app.result.ox, app.result.oy = 1.0, 0.0, 0.0
    grid = SimpleNamespace(to_page=lambda x, y: (x / 100.0, y / 100.0))  # 100 px per cell
    monkeypatch.setattr(pipeline, "page_geometry", lambda p, ph=None: SimpleNamespace(grid=grid))
    click = SimpleNamespace(x=300, y=470)  # u = 3.0, v = 4.7: inside the word
    app._down = (300, 470)
    app._inspect(click)
    assert opened == []  # Inspect is not ticked: a click is a click
    app.inspect.set(True)
    app._inspect(click)
    assert len(opened) == 1 and opened[0].glyph is g and opened[0].src_line == 3
    app._down = (100, 470)  # the mouse moved: the page was dragged, nothing was asked
    app._inspect(click)
    app._down = (900, 900)
    app._inspect(SimpleNamespace(x=900, y=900))  # nothing written there
    assert len(opened) == 1 and "nothing is written" in app.status.cget("text")


def test_the_rows_tab_picks_what_has_no_ink_lets_go_and_cuts(app):
    """What the user could not do on 2026-12-03: give ink to a symbol that has none (it has no
    place in the picture to click), let go of what is picked, divide one piece of ink in two."""
    import time
    place = libraries.create("Anna")
    inkpage.make(place)
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(2)
    win.top.update()
    tab = win.rows_tab
    tab.only.set(False)
    tab.go_to("W2", 1)
    win.top.update()
    pic = tab.picture
    assert tab.line == 1 and [e.what for e in pic.entries] == list("АБВГҐД")
    # every symbol of the row stands in the strip of names, the two without ink on red
    assert tab.names.get("1.0", "end").split() == list("АБВГҐД")
    assert tab.names.tag_cget("e2", "background") == "#ffd0d0" == tab.names.tag_cget("e4", "background")
    assert tab.names.tag_cget("e1", "background") == ""

    def click(spot, ctrl=False):
        x, y = inkpage.SPOTS[spot]
        px, py = (x - tab.picture.box[0]) * tab.picture.view, (y - tab.picture.box[1]) * tab.picture.view
        ex, ey = (px - tab.view.ox) * tab.view.scale, (py - tab.view.oy) * tab.view.scale
        tab._pressed(SimpleNamespace(x=ex, y=ey))
        tab._released(SimpleNamespace(x=ex, y=ey, state=0x0004 if ctrl else 0))
    click("А")
    assert tab.picked == 0 and "Correcting" in tab.picked_label.cget("text")
    click("paper")  # a click on white paper lets go
    assert tab.picked is None and tab.names.tag_cget("e0", "background") == ""
    # the «Ґ» has no ink: picked by its name, then given the piece of the «Д» with Ctrl+click, and back
    tab.pick(4)
    assert tab.picked == 4 and "no ink yet" in tab.picked_label.cget("text")
    assert tab.names.tag_cget("e4", "background") == "black"
    d = inkpage.piece_at(place, "W2", "Д")
    click("Д", ctrl=True)
    assert [e.ids for e in fixing.entries(place, "W2", 1)][4:] == [[d], []] and 1 in making.kept_rows(place, "W2")
    click("Д", ctrl=True)
    tab.pick(5)
    click("Д", ctrl=True)
    assert [e.ids for e in fixing.entries(place, "W2", 1)][4:] == [[], [d]]
    tab._escape()
    assert tab.picked is None
    # Cut ink: the mouse draws a line through the bridge between «Б» and the letter that ran into it
    assert tab.undo_button.instate(["disabled"])
    tab.view.fit, tab.view.scale, tab.view.ox, tab.view.oy = False, 1.0, 0.0, 0.0  # (the window is not on the screen)
    tab.cut_mode(True)
    assert tab.cutting and tab.view.locked and "Cutting" in tab.picked_label.cget("text")
    x, y = inkpage.SPOTS["bridge"]
    px, py = (x - pic.box[0]) * pic.view, (y - pic.box[1]) * pic.view
    ex, ey = (px - tab.view.ox) * tab.view.scale, (py - tab.view.oy) * tab.view.scale
    reach = 22 * tab.view.scale
    tab._pressed(SimpleNamespace(x=ex, y=ey - reach))
    for k in range(1, 9):
        tab._dragged(SimpleNamespace(x=ex, y=ey - reach + 2 * reach * k / 8))
    tab._released(SimpleNamespace(x=ex, y=ey + reach, state=0))
    assert win.busy and tab.dividing
    end = time.time() + 60
    while win.busy and time.time() < end:
        win.top.update()
        time.sleep(0.02)
    win.top.update()
    assert not win.busy and not tab.dividing and not tab.cutting and not tab.view.locked
    b, v = inkpage.piece_at(place, "W2", "Б"), inkpage.piece_at(place, "W2", "В")
    assert b != v and tab.fresh == {v} and "Cut" in win.status.cget("text")
    assert tab.picture.blob_at(*[(c - o) * tab.picture.view for c, o in zip(inkpage.SPOTS["В"], tab.picture.box[:2])]) == v
    assert tab.undo_button.instate(["!disabled"]) and len(fixing.ink_cuts(place, "W2")) == 1
    # the part cut off is given to the «В», which had no ink
    tab.pick(2)
    click("В", ctrl=True)
    assert [e.ids for e in fixing.entries(place, "W2", 1)][1:3] == [[b], [v]]
    # a line that divides nothing is said in the status line, and nothing changes
    tab.cut_mode(True)
    x, y = inkpage.SPOTS["paper"]
    px, py = (x - pic.box[0]) * pic.view, (y - pic.box[1]) * pic.view
    ex, ey = (px - tab.view.ox) * tab.view.scale, (py - tab.view.oy) * tab.view.scale
    tab._pressed(SimpleNamespace(x=ex, y=ey))
    tab._dragged(SimpleNamespace(x=ex + 20, y=ey))
    tab._released(SimpleNamespace(x=ex + 20, y=ey, state=0))
    end = time.time() + 60
    while win.busy and time.time() < end:
        win.top.update()
        time.sleep(0.02)
    win.top.update()
    assert "touches no ink" in win.status.cget("text") and len(fixing.ink_cuts(place, "W2")) == 1 and not tab.dividing


def test_a_function_name_is_one_name_of_its_row_and_a_click_shows_all_of_it(app):
    """"sin" is shown as three separate letters: s, i, n. When I click s, nothing is highlighted in
    the row, as if no ink is assigned to it. Same with i. But when I click n, the whole "sin" is
    highlighted" (user, 2026-12-17).  A name written in one go is ONE thing of its row."""
    place = libraries.create("Anna")
    inkpage.make(place)
    a, b, g, d = (inkpage.piece_at(place, "W2", spot) for spot in ("А", "Б", "Г", "Д"))
    bs = chr(92)
    name = lambda ids: bs + "fn{" + " ".join(f"{ch}@{'+'.join(map(str, sorted(ids)))}" for ch in "sin") + "}"
    f = place.harvest / "W2.txt"
    lines = f.read_text(encoding="utf-8").splitlines()
    lines[1] = f"L1: ${name([a, b])}$ Г@{g} Д@-"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(2)
    win.top.update()
    tab = win.rows_tab
    tab.only.set(False)
    tab.go_to("W2", 1)
    win.top.update()
    assert [e.what for e in tab.picture.entries] == ["sin", "Г", "Д"]
    assert tab.names.get("1.0", "end").split() == ["sin", "Г", "Д"]  # one name in the strip, not s, i, n
    assert tab.picture.owner[a] == tab.picture.owner[b] == 0  # ... and all its ink is its own

    def click(spot, ctrl=False):
        x, y = inkpage.SPOTS[spot]
        px, py = (x - tab.picture.box[0]) * tab.picture.view, (y - tab.picture.box[1]) * tab.picture.view
        ex, ey = (px - tab.view.ox) * tab.view.scale, (py - tab.view.oy) * tab.view.scale
        tab._pressed(SimpleNamespace(x=ex, y=ey))
        tab._released(SimpleNamespace(x=ex, y=ey, state=0x0004 if ctrl else 0))
    for spot in ("А", "Б"):  # a click on any of its ink picks the name
        tab._escape()
        click(spot)
        assert tab.picked == 0 and "Correcting  sin" in tab.picked_label.cget("text")
        assert tab.names.tag_cget("e0", "background") == "black"
    tab._escape()
    tab.pick(0)  # ... and so does a click on the name
    assert tab.picked == 0
    click("Д", ctrl=True)  # a piece given to the name is given to every letter of it
    assert name([a, b, d]) in f.read_text(encoding="utf-8")
    assert [(e.what, sorted(e.ids)) for e in fixing.entries(place, "W2", 1)] == [("sin", sorted([a, b, d])), ("Г", [g]), ("Д", [])]
    click("Б", ctrl=True)  # ... and taken from every letter
    assert name([a, d]) in f.read_text(encoding="utf-8")


def test_a_doubted_row_is_said_to_be_right_with_a_button_and_that_is_taken_back_with_it(app):
    """"When a row is flagged ... and I look at it and everything is actually correct, how do I tell
    the program the row is fine so the flag goes away?" (user, 2026-12-18).  The button beside the
    doubt; the same button takes it back; nothing waits for a build; a row without a doubt has
    nothing to say it of."""
    from handwriter import gui_review
    place = libraries.create("Anna")
    inkpage.make(place)
    fixing.assign(place, "W2", 1, 0, [])  # (a piece of row 1 belongs to nothing: the row is doubted)
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(2)
    win.top.update()
    tab = win.rows_tab
    assert tab.only.get() and tab.rows.get_children() == ("1",)  # only the rows to look at: this one
    assert tab.line == 1 and tab.why.cget("text").startswith("The program is not sure: 1 piece of ink in this row belongs to nothing")
    assert tab.right_button.cget("text") == gui_review.IS_RIGHT and str(tab.right_button.cget("state")) == "normal"
    assert "doubt" in tab.rows.item("1", "tags") and tab.count.cget("text").startswith("1 row to look at")
    waiting = win.pending
    tab.right_button.invoke()
    win.top.update()
    assert making.right_rows(place, "W2") == {1} and win.pending == waiting  # (nothing to build)
    assert tab.rows.exists("1") and tab.line == 1  # the row stays shown: what was said can be taken back at once
    assert "doubt" not in tab.rows.item("1", "tags") and tab.count.cget("text").startswith("every row of this page was understood")
    said = tab.why.cget("text")
    assert said.startswith("You said this row is right.") and "1 piece of ink in this row belongs to nothing" in said
    assert tab.right_button.cget("text") == gui_review.TAKE_BACK and str(tab.right_button.cget("state")) == "normal"
    assert win.pages.item("W2", "values")[2] == "understood"  # ... and the tab Pages knows
    tab.only.set(False)
    tab._fill()
    tab.rows.selection_set("2")  # a row the program understood: nothing to say of it
    win.top.update()
    assert tab.line == 2 and tab.why.cget("text") == ""
    assert tab.right_button.cget("text") == gui_review.IS_RIGHT and str(tab.right_button.cget("state")) == "disabled"
    tab.right_button.invoke()
    tab.right_or_not()
    assert making.right_rows(place, "W2") == {1}
    tab.rows.selection_set("1")
    win.top.update()
    assert tab.right_button.cget("text") == gui_review.TAKE_BACK
    tab.right_button.invoke()  # taken back
    win.top.update()
    assert making.right_rows(place, "W2") == set() and not making._right_file(place, "W2").exists()
    assert "doubt" in tab.rows.item("1", "tags") and tab.why.cget("text").startswith("The program is not sure:")
    assert tab.right_button.cget("text") == gui_review.IS_RIGHT and win.pages.item("W2", "values")[2] == "1 row to look at"
    # a long doubt takes three lines of the room there is, no more: the picture under it needs the height
    import guifit
    guifit.unseen(win.top, "1093x550")
    long = "The program is not sure: " + "; ".join(f"«{k}» is in 2 pieces of ink (usually 1)" for k in range(12))
    tab._why = long
    tab._lay_why()
    win.top.update()
    shown = tab.why.cget("text")
    assert shown.endswith(" ...") and long.startswith(shown[:-4]) and 60 < len(shown) < len(long)
    assert tab.why.winfo_height() <= 3 * 17 + 4 and tab.view.winfo_height() >= 80
    guifit.unseen(win.top, "1920x1009")
    tab._lay_why()
    assert tab.why.cget("text") == long  # (where there is room: all of it)
    win.top.withdraw()
    # a row that is left out: neither doubted nor right
    making.set_row(place, "W2", 1, making.SKIP)
    tab.report = None
    win.reports.clear()
    tab.shown()
    tab.rows.selection_set("1")
    win.top.update()
    assert str(tab.right_button.cget("state")) == "disabled" and tab.why.cget("text") == ""


def test_a_row_that_was_left_out_is_used_again_with_the_same_button(app):
    """The button that leaves a row out says "Use this row again" on a row that is left out, and
    takes the user's word back (a stranger found no way to get such a row back)."""
    import time
    from handwriter import gui_review
    place = libraries.create("Anna")
    inkpage.make(place)
    making.analyse(place, "W2")
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(2)
    win.top.update()
    tab = win.rows_tab
    tab.only.set(False)
    tab.go_to("W2", 2)
    win.top.update()

    def done():
        end = time.time() + 60
        while win.busy and time.time() < end:
            win.top.update()
            time.sleep(0.02)
        win.top.update()
        assert not win.busy
    assert tab.line == 2 and tab.out_button.cget("text") == gui_review.LEAVE_OUT
    wanted = tab.rows.item("2", "values")[0]
    tab.out_or_back()
    done()
    assert making.said(place, "W2")[2] == making.SKIP and tab.rows.item("2", "values")[0] == "(left out)"
    assert tab.line == 2 and tab.out_button.cget("text") == gui_review.USE_AGAIN
    tab.rows.selection_set("1")  # (another row: it can be left out)
    win.top.update()
    assert tab.out_button.cget("text") == gui_review.LEAVE_OUT
    tab.rows.selection_set("2")
    win.top.update()
    assert tab.out_button.cget("text") == gui_review.USE_AGAIN
    tab.out_or_back()
    done()
    assert making.said(place, "W2").get(2) != making.SKIP and tab.rows.item("2", "values")[0] == wanted
    assert tab.out_button.cget("text") == gui_review.LEAVE_OUT


def test_the_letter_editor_moves_a_cut_and_remembers_it(app):
    """"An editor for letter cuts inside words" (user, 2026-12-03): the word large, its letters in
    colours, a line dragged with the mouse; what is saved stands in the library's wordcuts.txt,
    exactly where it was put, and can be taken back."""
    import inkwords
    from handwriter.wordcut import cut_words
    place = libraries.create("Anna")
    places.use(place)
    lib = inkwords.library()
    cut_words(lib)
    lib.save(place.library)
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(3)
    win.top.update()
    tab = win.glyphs_tab
    tab.go_to(SimpleNamespace(label="word", text="олош", origin="W3/L2/0"))
    assert tab.glyph.origin == "W3/L2/0" and tab.letters_button.instate(["!disabled"])
    tab.letters()
    d = tab.letters_dialog
    d.top.withdraw()
    was = list(tab.glyph.cuts)
    assert d.cuts == was and d.chars == list("олош") and len(d.boxes) == 4 and not d.whole.get()
    assert d.back_button.instate(["disabled"]) and d._cuts_to_save() is None
    # the mouse takes hold of the second line and drags it 30 pixels to the right
    x0, y0, x1, y1 = d.pic.line(d.cuts[1])
    ym = (y0 + y1) / 2
    xm = d.pic.x_of(d.cuts[1], ym)
    assert d._near(xm + 3, ym) == 1 and d._near(xm + 40, ym) is None
    d._press(SimpleNamespace(x=xm + 3, y=ym))
    for step in (10, 20, 30):
        d._move(SimpleNamespace(x=xm + 3 + step, y=ym))
    d._release(SimpleNamespace(x=xm + 33, y=ym))
    want = [was[0], was[1] + round(30 / d.scale), was[2]]
    assert d.cuts == want and d.pic.cuts == want and d._cuts_to_save() == want
    assert "count from the next render on" in d.note.cget("text")  # (no "Build library" for it: see below)
    # a line cannot be dragged past its neighbour
    d._press(SimpleNamespace(x=d.pic.x_of(d.cuts[0], ym), y=ym))
    d._move(SimpleNamespace(x=d.pic.x_of(d.cuts[2], ym) + 50, y=ym))
    d._release(SimpleNamespace(x=0, y=ym))
    assert d.cuts[0] == d.cuts[1] - review_min() and d.cuts[1:] == want[1:]
    d.cuts[0] = want[0]
    d.boxes[3].set(True)  # ... and the last letter is not to be reused
    index = place.library / "index.json"
    start = index.read_bytes()
    app.session._lib = "the library the main window had loaded"
    d.save()
    text = (place.harvest / "wordcuts.txt").read_text(encoding="utf-8")
    assert f"W3/L2/0: exact {' '.join(map(str, want))}   # by the user олош" in text and "#was#" not in text
    assert f"#seen# W3/L2/0: {' '.join(map(str, was))}" in text  # (the cuts it had: by those it goes on being chosen)
    assert fixing.struck(place, "W3/L2/0") == {3}
    # SAVE PUTS THE CUTS INTO THE BUILT LIBRARY AT ONCE (a user rendered again, saw the old cut and
    # took the editor for broken): nothing waits for "Build library", the main window loads anew
    assert win.pending == 0 and "no Build library is needed" in win.status.cget("text")
    assert fixing.built_word(place, "W3/L2/0")["cuts"] == want and tab.glyph.cuts == want and tab.glyph.meta["seen"]["cuts"] == was
    assert app.session._lib is None
    # opened again: it shows what was saved, and it can be taken back
    tab.letters()
    d = tab.letters_dialog
    d.top.withdraw()
    assert d.cuts == want and d.boxes[3].get() and d.back_button.instate(["!disabled"]) and d._cuts_to_save() is None
    d.whole.set(True)  # "do not take this word apart"
    d._draw()
    assert d._cuts_to_save() == [-1] and "only written as a whole" in d.note.cget("text")
    d._press(SimpleNamespace(x=d.pic.x_of(d.cuts[1], ym), y=ym))
    assert d.drag is None  # (no line is dragged then)
    d.save()
    assert fixing.cuts_by_hand(place)["W3/L2/0"] == [-1] and "W3/L2/0" in fixing.cuts_exact(place)
    assert tab.glyph.meta["cuts"] == "bad" and tab.glyph.cuts == [] and win.pending == 0
    tab.letters()
    d = tab.letters_dialog
    d.top.withdraw()
    assert d.whole.get() and d._cuts_to_save() is None
    d.take_back()
    assert "W3/L2/0" not in fixing.cuts_by_hand(place) and "taken back" in win.status.cget("text")
    assert "as it was before" in win.status.cget("text") and win.pending == 0
    assert tab.glyph.cuts == was and "seen" not in tab.glyph.meta and index.read_bytes() == start  # the library of the beginning


def test_cuts_that_only_a_build_can_put_into_the_library_wait_for_it_and_the_window_says_so(app):
    """A word the library holds no cuts of (it was only written whole): nothing says how its
    letters would have been chosen, so the cuts the user gives it count from the next build."""
    import inkwords
    from handwriter import gui_review
    from handwriter.wordcut import cut_words
    place = libraries.create("Anna")
    places.use(place)
    (place.harvest / "wordcuts.txt").write_text("W3/L2/0: -1  # only as a whole\n", encoding="utf-8")
    lib = inkwords.library()
    cut_words(lib)
    lib.save(place.library)
    start = (place.library / "index.json").read_bytes()
    win = gui_library.open_window(app)
    win.top.withdraw()
    tab = win.glyphs_tab
    tab.go_to(SimpleNamespace(label="word", text="олош", origin="W3/L2/0"))
    told = []
    tab.letters(after=told.append)
    d = tab.letters_dialog
    d.top.withdraw()
    assert d.whole.get() and not d.at_once
    d.whole.set(False)
    d._draw()
    cuts = d._cuts_to_save()
    assert cuts is not None and len(cuts) == 3 and "after the next Build library" in d.note.cget("text")
    d.save()
    assert win.pending == 1 and gui_review.NEEDS_BUILD in win.status.cget("text")
    assert (place.library / "index.json").read_bytes() == start and tab.glyph.cuts == []
    assert len(told) == 1 and told[0].origin == "W3/L2/0" and told[0].cuts == cuts and told[0].applied is False
    # ... and while a build is running nothing is written into the library beside it
    tab.go_to(SimpleNamespace(label="word", text="оло", origin="W3/L1/0"))
    tab.letters()
    d = tab.letters_dialog
    d.top.withdraw()
    assert d.at_once
    d.cuts[0] += 12
    win.busy = True
    try:
        d._draw()
        assert "after the next Build library" in d.note.cget("text")
        d.save()
    finally:
        win.busy = False
    assert win.pending == 2 and (place.library / "index.json").read_bytes() == start


def review_min() -> int:
    from handwriter import review
    return review.LETTER_MIN


def test_inspect_leads_to_the_letters_of_the_word_a_piece_comes_from(app):
    """A word on a rendered page that was put together wrongly: Inspect names its pieces, and
    "Its letters..." opens the written word a piece was taken from, where its cuts can be moved."""
    import inkwords
    from handwriter import review
    from handwriter.wordcut import cut_words
    place = libraries.create("Anna")
    places.use(place)
    lib = inkwords.library()
    cut_words(lib)
    lib.save(place.library)
    made = SimpleNamespace(label="word", text="лош", origin="", source="template", ox=0, oy=60, a=np.ones((80, 240), np.float32),
                           meta={"assembled": True, "units": [("шло", "W3/L1/1", 1, 2), ("олош", "W3/L2/0", 2, 4)]})
    gui_library.inspect_dialog(app, review.Hit(made, (2.0, 5.0, 4.0, 6.0), 3))
    app.root.update()

    def widgets(w):
        yield w
        for c in w.winfo_children():
            yield from widgets(c)
    top = next(w for w in app.root.winfo_children() if w.winfo_class() == "Toplevel" and w.title() == "Where this comes from")
    top.withdraw()
    buttons = [w for w in widgets(top) if w.winfo_class() == "TButton" and w.cget("text") == "Its letters..."]
    assert len(buttons) == 2  # one for every piece
    buttons[1].invoke()
    win = app.library_window
    win.top.withdraw()
    d = win.glyphs_tab.letters_dialog
    d.top.withdraw()
    assert d.g.origin == "W3/L2/0" and d.chars == list("олош") and win.tabs.index("current") == 3
    assert win.glyphs_tab.kind.get() == "words" and win.glyphs_tab.glyph.origin == "W3/L2/0"
    d.top.destroy()
    top.destroy()


def test_the_word_of_a_rendered_page_is_shown_anew_right_after_its_piece_was_cut_elsewhere(app, monkeypatch):
    """"When you edit a chunk and press Save in the edit window, the word in the popup ... should
    update right away and show how the word looks with the edited chunk. That way you don't have
    to re-render the whole page just to check one word" (user, 2026-12-12).  What it shows is
    what the next render with the same seed writes."""
    import inkwords
    from handwriter import review
    from handwriter.build import words_into_letters
    from handwriter.library import Library
    from handwriter.wordsynth import WordSynth
    place = libraries.create("Anna")
    places.use(place)
    lib = inkwords.library()
    words_into_letters(lib, [])
    lib.save(place.library)

    def written() -> object:  # the word as a render with this seed writes it
        return WordSynth(Library.load(place.library), np.random.default_rng(3)).make("шоло")[0]
    made = written()
    assert [tuple(u[1:]) for u in made.meta["units"]] == [("W3/L3/1", 0, 2), ("W3/L1/0", 1, 3)]
    shown = []  # every assembled word a picture is made of (the tab Glyphs makes pictures of the written ones)
    picture = review.glyph_picture

    def watched(g, *a, **k):
        if (g.meta or {}).get("assembled"):
            shown.append(g)
        return picture(g, *a, **k)
    monkeypatch.setattr(review, "glyph_picture", watched)
    gui_library.inspect_dialog(app, review.Hit(made, (2.0, 5.0, 4.0, 6.0), 3))
    app.root.update()

    def widgets(w):
        yield w
        for c in w.winfo_children():
            yield from widgets(c)
    top = next(w for w in app.root.winfo_children() if w.winfo_class() == "Toplevel" and w.title() == "Where this comes from")
    top.withdraw()

    def said() -> str:
        return " | ".join(str(w.cget("text")) for w in widgets(top) if w.winfo_class() == "TLabel")
    assert len(shown) == 1 and shown[0] is made and "after Save the word is shown here" in said().replace("\n", " ")
    buttons = [w for w in widgets(top) if w.winfo_class() == "TButton" and w.cget("text") == "Its letters..."]
    buttons[0].invoke()  # «шо» comes from «шолол»
    win = app.library_window
    win.top.withdraw()
    d = win.glyphs_tab.letters_dialog
    d.top.withdraw()
    assert d.g.origin == "W3/L3/1"
    d.cuts[1] += 14  # the cut behind the «о» of the piece
    d._draw()
    d.save()
    app.root.update()
    again = written()  # (the library on disk has the cut already)
    assert [u[1:] for u in again.meta["units"]] == [u[1:] for u in made.meta["units"]]  # the same pieces
    assert len(shown) == 2 and np.array_equal(shown[1].a, again.a) and not np.array_equal(again.a, made.a)
    assert "as the next render writes it" in said() and "Build library" not in said().split(" | ")[-1]
    assert win.pending == 0
    # (the tab Glyphs still shows the word that was asked for: the notebook's "tab changed", which
    # arrives after the glyph was picked, once put the first word of the list there)
    assert win.glyphs_tab.glyph.origin == "W3/L3/1"
    # the cuts taken back: the word is the one of the page again
    buttons[0].invoke()
    d = win.glyphs_tab.letters_dialog
    d.top.withdraw()
    assert d.g.origin == "W3/L3/1" and d.back_button.instate(["!disabled"])
    d.take_back()
    app.root.update()
    assert len(shown) == 3, said()
    assert np.array_equal(shown[2].a, made.a) and np.array_equal(written().a, made.a)
    # a letter of the other piece is not to be reused any more: no picture can say what the
    # render will write then - the window says it in words and leaves the picture
    buttons[1].invoke()  # «ло» comes from «оло»
    d = win.glyphs_tab.letters_dialog
    d.top.withdraw()
    assert d.g.origin == "W3/L1/0"
    d.boxes[2].set(True)
    d.save()
    app.root.update()
    assert len(shown) == 3 and "not reused any more" in said() and "other pieces" in said()
    top.destroy()



def test_the_ink_of_a_glyph_is_drawn_and_erased_under_the_mouse_and_saved_into_the_library(app, monkeypatch):
    """The editor of a glyph's ink on the tab Glyphs (user, 2026-12-13): "draw missing ink onto a
    glyph ... I want it to actually disappear while I erase, like in Paint. Drawing should be the
    same: the ink appears as I draw ... Back and forward buttons, plus Ctrl+Z and Ctrl+Y ... Zoom
    and drag in the glyph view ... I'd like the edit to apply as soon as I press Save, without
    Build library"."""
    import inkwords
    from handwriter import glyphedit, gui_review
    from handwriter.build import words_into_letters
    from handwriter.library import EDITED, Library
    place = libraries.create("Anna")
    places.use(place)
    lib = inkwords.library()
    words_into_letters(lib, [])
    lib.save(place.library)
    index = place.library / "index.json"
    start = index.read_bytes()
    win = gui_library.open_window(app)
    win.top.withdraw()
    win.tabs.select(3)
    win.top.update()
    tab = win.glyphs_tab
    tab.go_to(SimpleNamespace(label="word", text="шолош", origin="W3/L2/2"))
    g = tab.glyph
    was = g.a.copy()
    assert g.origin == "W3/L2/2" and tab.edit is not None and not tab.edit.changed
    off = lambda b: b.instate(["disabled"])
    assert off(tab.undo_button) and off(tab.redo_button) and off(tab.save_button) and off(tab.written_button)
    # the tool "Move": the mouse moves the picture, as on every other picture of the program
    v = tab.big
    assert tab.tool.get() == "look" and not v.locked and "Drag: move" in tab.hint.cget("text") and off(tab.size_scale)
    v._zoom(1.25, 10, 10)
    scale = v.scale
    tab._pressed(mouse_at(tab, 40, 40))  # (no ink is touched by it)
    assert not tab.edit.busy
    # "Draw ink": a stroke under the word, the ink there after every movement of the mouse
    tab.tool.set("draw")
    tab._tool_picked()
    assert v.locked and "draw" in tab.hint.cget("text") and tab.size_label.cget("text") == "Pen: as written"
    assert tab.edit.ribbons.real and tab.edit.ribbons.own > 0  # (the ink to draw with: the word's own strokes)
    y = g.oy + 24
    tab._pressed(mouse_at(tab, 40, y))
    sums, pictures = [], []
    for x in range(52, 181, 16):
        tab._dragged(mouse_at(tab, x, y + (x % 3)))
        sums.append(float(tab.edit.a.sum()))
        pictures.append(v.img)
    assert all(b > a for a, b in zip(sums, sums[1:])) and len({id(p) for p in pictures}) == len(pictures)  # live
    assert v.scale == scale and not v.fit  # (the view stays where the user put it)
    tab._released(mouse_at(tab, 180, y))
    assert tab.edit.changed and not off(tab.undo_button) and off(tab.redo_button) and not off(tab.save_button)
    assert "not saved" in tab.info.cget("text")
    drawn = tab.edit.a.copy()
    # Ctrl+Z, Ctrl+Y - by the place of the key (a Cyrillic layout has no "z") - and the two buttons
    ctrl = lambda code, shift=False: win._ctrl_key(SimpleNamespace(keycode=code, state=0x4 | (0x1 if shift else 0), keysym="?"))
    monkeypatch.setattr(gui_review.sys, "platform", "win32")
    assert ctrl(90) == "break" and not tab.edit.changed and off(tab.undo_button) and not off(tab.redo_button)
    assert ctrl(89) == "break" and np.array_equal(tab.edit.a, drawn)
    tab.undo_button.invoke()
    assert not tab.edit.changed
    assert ctrl(90, shift=True) == "break" and np.array_equal(tab.edit.a, drawn)
    assert ctrl(65) is None  # (another key: not ours)
    # "Erase ink": a piece of the first letter goes, under the mouse
    tab.tool.set("erase")
    tab._tool_picked()
    assert tab.size_label.cget("text").startswith("Eraser:")
    ys, xs = np.nonzero(was > 1.0)
    tab._pressed(mouse_at(tab, xs[0], ys[0]))
    gone = float(tab.edit.a.sum())
    tab._released(mouse_at(tab, xs[0], ys[0]))
    assert gone < drawn.sum() and len(tab.edit.past) == 2
    # Save: in the library at once - nothing waits for "Build library", the main window loads anew
    app.session._lib = "the library the main window had loaded"
    assert ctrl(83) == "break" and not tab.edit.changed and off(tab.save_button)
    assert win.pending == 0 and "no Build library is needed" in win.status.cget("text") and app.session._lib is None
    edit = fixing.ink_edit(place, g.origin)
    ink, dx, dy = tab.edit.result()
    assert edit is not None and np.allclose(edit.ink, ink, atol=2e-4) and np.allclose(edit.was, was, atol=2e-4)
    on_disk = next(h for h in Library.load(place.library).glyphs if h.origin == g.origin)
    assert np.array_equal(on_disk.a, g.a) and np.allclose(g.a, ink, atol=2e-4) and g.desc > 10 and on_disk.desc == g.desc
    assert np.allclose(g.was, was, atol=2e-4) and (place.library / EDITED).exists() and "its ink was edited" in tab.info.cget("text")
    # a step can still be taken back after Save
    tab.undo()
    assert tab.edit.changed and np.array_equal(tab.edit.a, drawn) and not off(tab.save_button)
    assert tab.save_ink() and next(h for h in Library.load(place.library).glyphs if h.origin == g.origin).a.sum() > was.sum()
    # another glyph is picked with ink that is not saved: the user is asked
    tab.redo()
    asked = []
    monkeypatch.setattr(win.messagebox, "askyesnocancel", lambda *a, **k: (asked.append(a[1]), None)[1])
    tab._kind_picked()
    tab.go_to(SimpleNamespace(label="word", text="оло", origin="W3/L1/0"))
    assert len(asked) == 2 and "not saved" in asked[0] and tab.glyph is g and tab.edit.changed  # "Cancel": he stays
    monkeypatch.setattr(win.messagebox, "askyesnocancel", lambda *a, **k: False)  # "No": dropped
    tab.go_to(SimpleNamespace(label="word", text="оло", origin="W3/L1/0"))
    assert tab.glyph.origin == "W3/L1/0" and not tab.edit.changed
    tab.go_to(SimpleNamespace(label="word", text="шолош", origin="W3/L2/2"))
    assert tab.glyph is g and np.allclose(tab.edit.own, drawn[glyphedit.ROOM:, glyphedit.ROOM:][:g.a.shape[0], :g.a.shape[1]], atol=2e-4)
    # "As written": the glyph as its page gave it; saved, the library is the library of the beginning
    assert not off(tab.written_button)
    tab.written_button.invoke()
    assert tab.edit.changed and np.allclose(tab.edit.result()[0][:was.shape[0], :was.shape[1]], was, atol=2e-4)
    assert tab.save_ink() and fixing.ink_edit(place, g.origin) is None and index.read_bytes() == start
    assert not (place.library / EDITED).exists() and np.allclose(g.a, was, atol=2e-4) and g.was is None and "as_written" not in g.meta
    assert "as it was written" in win.status.cget("text") and off(tab.written_button)
    # nothing left of a glyph is not saved: that is what "Do not use" is for
    told = []
    monkeypatch.setattr(win.messagebox, "showinfo", lambda *a, **k: told.append(a[1]))
    tab.edit.a[:] = 0.0
    assert not tab.save_ink() and "Do not use" in told[0] and fixing.ink_edit(place, g.origin) is None
