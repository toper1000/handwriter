"""An honest test of word assembly: write the text of a real page without using that page.

usage: python -m tools.holdout <page> <text file> [--blank blank-1] [--seed N]

The glyph library is built from every aligned page except ``<page>``; the text of the page is
rendered with it onto a blank photo and put next to the real page (out/holdout/).  Every word
of the render is therefore either assembled from other pages' words or happens to occur there:
what comes out is what the tool does with a text it has never seen in the writer's hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.build import build_library  # noqa: E402
from handwriter.document import load_document  # noqa: E402
from handwriter.harvest import find_photo, template_photos  # noqa: E402
from handwriter.pipeline import render  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]

    def opt(name: str, default: str) -> str:
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return default
    blank = opt("--blank", "blank-1")
    seed = int(opt("--seed", "7"))
    if len(args) != 2:
        print(__doc__)
        return 2
    page, text = args[0], Path(args[1])
    pages = sorted(p.stem for p in places.current().harvest.glob("sample-*.txt"))
    pages += sorted(p for p in template_photos() if (places.current().harvest / f"{p}.txt").exists())
    if page not in pages:
        print(f"{page} is not an aligned page")
        return 2
    pages.remove(page)
    print("building a library without", page, "...")
    lib, log = build_library(pages)
    print(log[-1])
    out = ROOT / "out" / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    doc = load_document(text)
    if not doc.ok:
        for p in doc.problems:
            print(p)
        return 1
    res = render(doc, [find_photo(blank)], lib, out, seed=seed, name=f"{page}_holdout")
    print(res.summary())
    if res.outputs:
        sys.argv = ["compare", page, str(res.outputs[0]), blank]
        import runpy
        runpy.run_module("tools.compare", run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
