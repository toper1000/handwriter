"""Command line: ``python -m handwriter <command>``.

  build                         rebuild the glyph library from the aligned pages (harvest/*.txt)
  check  FILE                   validate a solution file without rendering
  render FILE --page PHOTO ...  write the solution onto the page photo(s), in order
  sheets                        contact sheets of the library (out/sheets/)
  gui                           the same in a window: text, page photos, Render, result
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _word_space(text: str) -> float:
    """``--word-space``: a percentage the renderer takes (said here, before anything is loaded)."""
    from .layout import WORD_SPACE_RANGE
    try:
        value = float(text.strip().rstrip("%"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of per cent") from None
    low, high = (round(v * 100) for v in WORD_SPACE_RANGE)
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"{text} is not between {low} and {high} (per cent)")
    return value


def _load_library():
    from . import places
    from .library import Library

    place = places.find()
    if place is None or not place.built:
        print("no glyph library yet: create one in the window (python -m handwriter gui), or run  python -m handwriter build",
              file=sys.stderr)
        raise SystemExit(2)
    return Library.load(place.library)


def cmd_build(args) -> int:
    from . import places
    from .build import build_library

    from . import fixing
    place = places.current()
    LIBRARY = place.library
    lib, log = build_library()
    log += [f"ink erased by hand no longer fits {o}: erase it again" for o in fixing.apply_edits(lib, place)]
    lib.save(LIBRARY)
    for line in log:
        print(line)
    labels = lib.labels()
    print(f"{len(lib.glyphs)} glyphs of {len({k[0] for k in labels})} symbols, "
          f"{sum(len(v) for v in lib.words.values())} written words ({len(lib.words)} different) -> {LIBRARY}")
    return 0


def cmd_check(args) -> int:
    from .check import check_document, report
    from .document import load_document

    doc = load_document(args.file)
    res = check_document(doc, _load_library())
    print(report(res))
    return 0 if res.ok else 1


def cmd_render(args) -> int:
    from .check import check_document, report
    from .document import load_document
    from .pipeline import render

    lib = _load_library()
    doc = load_document(args.file)
    res = check_document(doc, lib)
    if not res.ok:
        print(report(res))
        return 1
    photos = [Path(p) for p in args.page]
    for p in photos:
        if not p.exists():
            print(f"page photo not found: {p}", file=sys.stderr)
            return 2
    out = render(doc, photos, lib, Path(args.out), seed=args.seed, name=args.name or Path(args.file).stem,
                 soften=args.soften, debug=args.debug, slips=args.slips, show_through=args.show_through,
                 camera_filter=args.filter, deform=args.deform, word_space=args.word_space / 100.0)
    print(out.summary())
    return 1 if (out.overflow or any("cannot write" in p for p in out.problems)) else 0


def cmd_libraries(args) -> int:
    from . import libraries, places
    current = places.find()
    for place in places.everything():
        info = libraries.summary(place)
        mark = "*" if current is not None and current.root == place.root else " "
        built = f"{info['glyphs']} glyphs, built {info['when']}" if info["built"] else "not built yet"
        print(f"{mark} {place.name}: {built}   ({place.root})")
    if not places.everything():
        print("no library yet: make one in the window (python -m handwriter gui > Libraries...)")
    return 0


def cmd_sheets(args) -> int:
    import runpy

    sys.argv = ["contact_sheets"]
    runpy.run_module("tools.contact_sheets", run_name="__main__")
    sys.argv = ["synth_sheets"]
    runpy.run_module("tools.synth_sheets", run_name="__main__")
    return 0


def cmd_gui(args) -> int:
    from .gui import main as gui_main

    return gui_main()


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(prog="handwriter", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default=None, metavar="NAME",
                    help="the library to work with (a name from  python -m handwriter libraries , or a folder); "
                         "default: the one the window chose last")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("libraries", help="list the libraries").set_defaults(fn=cmd_libraries)
    c = sub.add_parser("check")
    c.add_argument("file")
    c.set_defaults(fn=cmd_check)
    r = sub.add_parser("render")
    r.add_argument("file")
    r.add_argument("--page", action="append", required=True, help="page photo; repeat for further pages")
    r.add_argument("--out", default=str(ROOT / "out" / "renders"))
    r.add_argument("--seed", type=int, default=None, help="same seed = same render; omitted = different every time")
    r.add_argument("--name", default=None)
    r.add_argument("--soften", type=float, default=None,
                   help="extra blur of the ink in photo pixels (default: calibrated on the sample pages)")
    r.add_argument("--slips", choices=("off", "few", "more"), default="off",
                   help="slips of the pen added by the program: words begun and struck out, numbers struck out, "
                        "letters gone over a second time (default: off - a spotless page)")
    r.add_argument("--show-through", action="store_true",
                   help="the writing on the other side of a leaf shows through the paper (a right-hand page and "
                        "the left-hand page after it are the two sides of a leaf); default: off")
    r.add_argument("--deform", type=float, nargs="?", const=1.0, default=0.0, metavar="STRENGTH",
                   help="no two the same: every letter and word is bent a little each time it is written, so "
                        "that two copies of the same glyph never look exactly alike (STRENGTH: 1 if left out, "
                        "0.5 = half as much, 2 = twice and the most); default: off")
    r.add_argument("--word-space", type=_word_space, default=100.0, metavar="PERCENT",
                   help="the room between words in per cent of what the library gives: 130 = every space wider by "
                        "three tenths, 80 = narrower by a fifth (50 to 200); default: 100 - as it is")
    r.add_argument("--filter", action="store_true",
                   help="experimental: the camera filter - the added ink is sharpened and coloured the way the "
                        "phone's processing did it to real ink; default: off")
    r.add_argument("--debug", action="store_true", help="write debug images to out/debug/")
    r.set_defaults(fn=cmd_render)
    sub.add_parser("sheets").set_defaults(fn=cmd_sheets)
    sub.add_parser("gui").set_defaults(fn=cmd_gui)
    args = ap.parse_args(argv)
    if args.library:
        from . import places
        try:
            places.use(args.library)
        except places.NoLibrary:
            names = ", ".join(p.name for p in places.everything()) or "none yet"
            print(f"no library called {args.library!r} (there are: {names})", file=sys.stderr)
            return 2
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
