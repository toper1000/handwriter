"""The window's part that works without a window, and a smoke test of the window itself."""
from pathlib import Path

import pytest

from handwriter import gui

ROOT = Path(__file__).resolve().parents[1]


def test_seed_field():
    assert gui.parse_seed("") is None and gui.parse_seed("  ") is None
    assert gui.parse_seed(" 21 ") == 21
    with pytest.raises(ValueError):
        gui.parse_seed("abc")


def test_settings_survive_and_a_broken_file_is_no_error(tmp_path):
    f = tmp_path / "deep" / "gui.json"
    gui.save_settings({"file": "розв'язок.txt", "pages": ["a.jpg"], "seed": "7"}, f)
    assert gui.load_settings(f) == {"file": "розв'язок.txt", "pages": ["a.jpg"], "seed": "7"}
    f.write_text("{not json", encoding="utf-8")
    assert gui.load_settings(f) == {}
    assert gui.load_settings(tmp_path / "none.json") == {}


def test_check_reports_problems_with_their_lines():
    import reflib
    s = gui.Session(reflib.folder())
    good = s.check("# Задача\n\nНехай $x = \frac{1}{2}$.\n")
    assert good.ok and good.summary.startswith("OK")
    bad = s.check("# Задача\n\nНехай $x = \frac{1}{$.\n")
    assert not bad.ok and bad.summary.startswith("NOT OK")
    errors = [r for r in bad.rows if r.kind == "error"]
    assert errors and errors[0].line == 3
    with pytest.raises(ValueError):
        s.render("Нехай $x = \frac{1}{$.\n", [], ROOT / "out" / "gui_test", 1, "x")  # never rendered with errors


def test_the_window_opens_and_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001  (no display on this machine)
        pytest.skip(f"no display: {e}")
    try:
        root.withdraw()
        app.set_content("# Задача\n\nНехай так.\n")
        root.update()
        assert app.content().startswith("# Задача")
        app.pages = [ROOT / "a.jpg", ROOT / "b.jpg"]
        app._list_pages(0)
        app.move_page(1)
        assert [p.name for p in app.pages] == ["b.jpg", "a.jpg"]
        app.remove_page()
        assert [p.name for p in app.pages] == ["b.jpg"]
    finally:
        root.destroy()


def test_paste_works_with_a_ukrainian_keyboard_layout(tmp_path, monkeypatch):
    """Tk finds Ctrl+V by the letter the key types; with a Cyrillic layout that is «м» and nothing
    was pasted.  The window goes by the key itself."""
    import sys
    if not sys.platform.startswith("win"):
        pytest.skip("key codes of Windows")
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    try:
        root.clipboard_clear()
        root.clipboard_append("Нехай $x = 1$.")
        app.set_content("")
        app.text.focus_force()
        root.update()
        from types import SimpleNamespace as Key
        # (the key V with the Ukrainian layout: key code 86, the letter «м»)
        assert app._control_key(Key(keycode=86, keysym="Cyrillic_em", widget=app.text)) == "break"
        root.update()
        assert app.content() == "Нехай $x = 1$."
        assert app._control_key(Key(keycode=65, keysym="Cyrillic_ef", widget=app.text)) == "break"  # Ctrl+A
        root.update()
        assert app.text.get("sel.first", "sel.last") == "Нехай $x = 1$."
        # with a Latin layout Tk's own shortcut does it: the window keeps out
        assert app._control_key(Key(keycode=86, keysym="v", widget=app.text)) is None
    finally:
        root.destroy()


def test_the_window_keeps_its_settings_where_it_is_told_to(tmp_path, monkeypatch):
    """The tests of the window must not read (or write) the user's own settings: the file is
    looked up when the settings are loaded, not when the module is."""
    f = tmp_path / "elsewhere.json"
    gui.save_settings({"slips": "more", "filter": True}, f)
    monkeypatch.setattr(gui, "SETTINGS", f)
    assert gui.load_settings() == {"slips": "more", "filter": True}
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "none.json")
    assert gui.load_settings() == {}
    gui.save_settings({"seed": "3"})
    assert (tmp_path / "none.json").exists() and gui.load_settings() == {"seed": "3"}


def test_slips_are_none_unless_chosen(tmp_path, monkeypatch):
    """The window's three settings and the renderer's three levels; a stored or typed value that
    is none of them is "off" - a page never gets slips by accident."""
    assert [gui.slips_level(c) for c, _ in gui.SLIP_CHOICES] == ["off", "few", "more"]
    assert gui.slips_level("") == "off" and gui.slips_level("lots") == "off" and gui.slips_level("few") == "few"
    assert gui.slips_level(gui.slips_choice("more")) == "more" and gui.slips_choice("?") == gui.SLIP_CHOICES[0][0]
    import inspect
    assert inspect.signature(gui.Session.render).parameters["slips"].default == "off"
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    try:
        root.withdraw()
        assert gui.slips_level(app.slips.get()) == "off"  # a new window: none
        assert app.show_through.get() is False  # ... and nothing showing through the paper
        assert app.camera_filter.get() is False  # ... and no filter
    finally:
        root.destroy()


def test_letters_are_bent_only_when_ticked_and_the_slider_is_kept(tmp_path, monkeypatch):
    """"No two the same": off in a new window (a render is then asked for exactly as before), the
    slider alive only while it is on, and both remembered."""
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    try:
        root.withdraw()
        assert app.deform.get() is False and gui.deform_amount(app.deform.get(), app.deform_strength.get()) == 0.0
        assert app.deform_scale.instate(["disabled"]) and app.deform_label.cget("text") == ""
        app.deform.set(True)
        app.deform_strength.set(1.6)
        app._deform_shown()
        assert app.deform_scale.instate(["!disabled"]) and "1.60" in app.deform_label.cget("text")
        assert gui.deform_amount(app.deform.get(), app.deform_strength.get()) == 1.6
        app.close()
    except Exception:
        root.destroy()
        raise
    kept = gui.load_settings()
    assert kept["deform"] is True and kept["deform_level"] == 1.6 and "deform_strength" not in kept
    root, app = gui.create()
    try:
        root.withdraw()
        assert app.deform.get() is True and abs(app.deform_strength.get() - 1.6) < 1e-9
    finally:
        root.destroy()


def test_a_big_picture_is_moved_not_drawn_anew(tmp_path, monkeypatch):
    """The rendered page dragged behind the mouse (user, 2026-12-03): every movement cut the page
    anew and resampled it finely.  Now a drag moves what is drawn; it is drawn anew - quickly, with
    room around the view - only when its edge comes into view, and finely when the mouse rests;
    and the quick and the fine frame lie on each other."""
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageTk
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no display: {e}")
    try:
        root.withdraw()
        v = app.result
        v.winfo_width, v.winfo_height = (lambda: 400), (lambda: 300)  # (the window is not on the screen)
        ramp = ((np.arange(1600) % 64) * 4).astype(np.uint8)  # a sawtooth: a frame one pixel off shows
        v.show(Image.fromarray(np.repeat(np.tile(ramp, (2400, 1))[..., None], 3, 2)))
        assert v.fit and abs(v.scale - 0.125) < 1e-9 and v._fine and v._later is None and len(v._levels) == 3
        whole, item = v._tk, v._item
        # the whole picture is in view: a drag only moves it
        at = v.coords(item)
        v._press(SimpleNamespace(x=100, y=100))
        v._move(SimpleNamespace(x=130, y=120))
        assert v._tk is whole and v._item == item and v.coords(item) == [at[0] + 30, at[1] + 20]
        # zoomed in: a quick frame, and the fine one is on its way
        v._zoom(1.25 ** 8, 200, 150)
        assert not v._fine and v._later is not None and v._tk is not whole
        under = v.ox + 210 / v.scale
        v._press(SimpleNamespace(x=210, y=140))
        v._move(SimpleNamespace(x=205, y=138))  # the first movement draws a frame with room around the view ...
        quick, at = v._tk, v.coords(v._item)
        assert quick.width() > 400 and quick.height() > 300 and not v._fine
        for k in range(1, 30):  # ... and the next ones move it
            v._move(SimpleNamespace(x=205 - 4 * k, y=138 - 2 * k))
        assert v._tk is quick and v.coords(v._item) == [at[0] - 4 * 29, at[1] - 2 * 29]
        assert abs(v.ox + (205 - 4 * 29) / v.scale - under) < 1e-6  # the point under the mouse stays under it
        row_quick = np.asarray(ImageTk.getimage(quick).convert("L"), np.float32)[int(150 - v.coords(v._item)[1])]
        row_quick = row_quick[int(100 - v.coords(v._item)[0]):int(300 - v.coords(v._item)[0])]
        v._move(SimpleNamespace(x=205 - 4 * 200, y=138))  # far: the edge of the frame comes into view
        assert v._tk is not quick and not v._fine
        v._move(SimpleNamespace(x=205 - 4 * 29, y=138 - 2 * 29))
        # the mouse rests: the fine frame, in the same place as the quick one was
        v._rest()
        assert v._fine and v._later is None
        row_fine = np.asarray(ImageTk.getimage(v._tk).convert("L"), np.float32)[int(150 - v.coords(v._item)[1])]
        row_fine = row_fine[int(100 - v.coords(v._item)[0]):int(300 - v.coords(v._item)[0])]
        assert float(np.median(np.abs(row_fine - row_quick))) < 1.5
        assert float(np.median(np.abs(row_fine[1:] - row_quick[:-1]))) > 3.0  # (one pixel off would show)
        # a view that someone else draws on does not move
        v.locked = True
        ox = v.ox
        v._press(SimpleNamespace(x=100, y=100))
        v._move(SimpleNamespace(x=150, y=100))
        assert v.ox == ox
    finally:
        root.destroy()


def test_a_window_is_made_to_fit_its_screen():
    """With a display scale above 100 % Windows gives a program that does not scale itself a
    smaller screen (1280 x 720 for 1920 x 1080 at 150 %).  A window is opened no larger than
    that - and one that fits is left exactly as it was saved, its place too."""
    assert gui.fit_geometry("1920x1009+91+47", 1920, 1080) == "1920x1009+91+47"
    assert gui.fit_geometry("1500x900", 1920, 1080) == "1500x900"
    w, h = (int(v) for v in gui.fit_geometry("1500x900", 1280, 720).split("+")[0].split("x"))
    assert w == 1280 and 600 <= h < 720
    assert gui.fit_geometry("1500x900+400+200", 1093, 614).endswith("+0+0")  # (its title bar on the screen)
    assert gui.fit_geometry("not a geometry", 1280, 720) == "not a geometry"
    assert gui.least_size(1000, 600, 1920, 1080) == (1000, 600)
    lw, lh = gui.least_size(1000, 600, 911, 512)
    assert lw <= 911 and lh < 512  # (a window can always be made as small as its screen)


def test_every_control_of_the_window_can_be_reached_on_a_small_screen(tmp_path, monkeypatch):
    """The button "Render" and the last rows of the settings were below the edge of the window on
    a laptop with a display scale of 150 % (a stranger could not render at all): what is packed
    one under the other and does not fit is simply not there.  Now "Render" stands at the foot of
    its tab at any height, the settings over it give way and at last scroll, and rows of buttons
    go on in a second row in a narrow window."""
    import guifit
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "gui.json")
    try:
        root, app = gui.create()
    except Exception as e:  # noqa: BLE001  (no display on this machine)
        pytest.skip(f"no display: {e}")
    try:
        for size in ("1500x900", "1280x650", "1093x550", "1000x520"):
            guifit.unseen(root, size)
            assert guifit.every_tab(root, app.tabs) == {}, size
            assert app.go.winfo_viewable() and app.go.winfo_height() >= app.go.winfo_reqheight() - 1, size
            assert not app.page_settings.scrolls or size == "1000x520", size  # (the preview gives way first)
        # lower still: the settings scroll, "Render" stays, and every setting can be brought into view
        guifit.unseen(root, "1000x430")
        assert app.page_settings.scrolls and guifit.every_tab(root, app.tabs) == {}
        foot = root.winfo_rooty() + root.winfo_height()
        assert app.go.winfo_viewable() and app.go.winfo_rooty() + app.go.winfo_height() <= foot
        view = app.page_settings.canvas
        assert app.deform_scale.winfo_rooty() + app.deform_scale.winfo_height() > view.winfo_rooty() + view.winfo_height()  # (below what is seen)
        app.page_settings.see(app.deform_scale)
        root.update()
        assert view.winfo_rooty() <= app.deform_scale.winfo_rooty()
        assert app.deform_scale.winfo_rooty() + app.deform_scale.winfo_height() <= view.winfo_rooty() + view.winfo_height()
    finally:
        root.destroy()
