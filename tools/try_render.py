"""Development helper: render a solution file onto a page photo and print the report.

usage: python -m tools.try_render <solution.txt> <photo> [--seed N] [--name NAME] [--soften S] [--avoid PREFIX ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.build import build_library  # noqa: E402
from handwriter.document import load_document  # noqa: E402
from handwriter.harvest import find_photo  # noqa: E402
from handwriter.library import Library  # noqa: E402
from handwriter.pipeline import render  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    opt = {}
    for key in ("--seed", "--name", "--soften"):
        if key in args:
            i = args.index(key)
            opt[key] = args[i + 1]
            del args[i:i + 2]
    avoid = ()
    if "--avoid" in args:
        i = args.index("--avoid")
        avoid = tuple(args[i + 1:])
        del args[i:]
    sol = Path(args[0])
    photos = [find_photo(a) if not Path(a).exists() else Path(a) for a in args[1:]]
    libdir = places.current().library
    if not (libdir / "index.json").exists() or "--rebuild" in sys.argv:
        lib, log = build_library()
        lib.save(libdir)
    lib = Library.load(libdir)
    doc = load_document(sol)
    for p in doc.problems:
        print(p)
    if not doc.ok:
        raise SystemExit(1)
    t = time.time()
    res = render(doc, photos, lib, ROOT / "out" / "renders", seed=int(opt["--seed"]) if "--seed" in opt else 1,
                 name=opt.get("--name", sol.stem), soften=float(opt["--soften"]) if "--soften" in opt else None, avoid=avoid, debug=True)
    print(res.summary())
    print(f"{time.time() - t:.1f}s; lines per page: {[len(p.lines) for p in res.pages]}")


if __name__ == "__main__":
    main()
