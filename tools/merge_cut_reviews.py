"""Collect the results of the cut reviews (out/review/cuts_part*.txt) into harvest/wordcuts.txt.

usage: python -m tools.merge_cut_reviews [--dry] [--confirmed FILE.json]

Lines ``<name>: c1 c2 ...`` (or ``: -1``) of the reviews are taken over with their comments; a
correction whose number of cuts does not fit the word, or whose cuts are not ascending, is
reported and left out.  A word the review confirmed (``ok <name> <word>``) is frozen as well:
its cuts are written down as they were when it was looked at, so that a later change of the
automatic cutting cannot move a cut somebody has checked.  ``--confirmed`` names a JSON file
``{name: {"cuts": [...]}}`` with those cuts (written from the library the review sheets were drawn
from); without it the cuts already in harvest/wordcuts.txt are kept for confirmed words.
Lines for words no review mentions are kept as they are.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.library import Library  # noqa: E402
from handwriter.wordcut import footprint  # noqa: E402

LINE = re.compile(r"^(\S+/L\d+/\d+)\s*:\s*((?:exact\s+)?-?\d+(?:\s+\d+)*)\s*(?:#\s*(.*))?$")
WAS = "#was# "  # a line the user's cuts replaced (``fixing.set_cuts``): kept with its word
HEAD = """# Letter cuts of the written words, checked by eye (see harvest/CUTS_REVIEW.md and python -m tools.word_sheets).
# <word name>: cut positions in pixels from the left end of the ink of the upright word, one fewer
# than the word has letters (apostrophes not counted);  ": -1" = the word must not be cut up.
# "# ok" = the automatic cuts were confirmed and are frozen here; anything else was corrected by hand.
"""


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    dry = "--dry" in args
    confirmed: dict[str, dict] = {}
    if "--confirmed" in args:
        confirmed = json.loads(Path(args[args.index("--confirmed") + 1]).read_text(encoding="utf-8"))
    lib = Library.load(places.current().library)
    words = {g.origin: g for gs in lib.words.values() for g in gs}
    target = places.current().harvest / "wordcuts.txt"
    kept: dict[str, str] = {}
    was: dict[str, str] = {}
    if target.exists():
        for line in target.read_text(encoding="utf-8-sig").splitlines():
            m = LINE.match(line.strip())
            if m:
                kept[m.group(1)] = line.strip()
            elif line.startswith(WAS) and LINE.match(line[len(WAS):].strip()):
                was[LINE.match(line[len(WAS):].strip()).group(1)] = line.strip()
    seen_ok = seen_fix = frozen = 0
    reviewed: set[str] = set()
    for f in sorted((ROOT / "out" / "review").glob("cuts_part*.txt")):
        for raw in f.read_text(encoding="utf-8-sig").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("ok "):
                parts = s.split()
                seen_ok += 1
                if len(parts) < 2:
                    continue
                name = parts[1]
                reviewed.add(name)
                g = words.get(name)
                if g is None:
                    kept.pop(name, None)
                    continue
                need = len(footprint(g.text)) - 1
                cuts = (confirmed.get(name) or {}).get("cuts")
                if cuts is not None and len(cuts) == need and need > 0:
                    kept[name] = f"{name}: {' '.join(map(str, cuts))}  # ok {g.text}"
                    frozen += 1
                elif name in kept and "# ok" not in kept[name]:
                    kept.pop(name)  # an older correction of a word the review found right as it was
                continue
            m = LINE.match(s)
            if not m:
                print(f"{f.name}: cannot read: {s}")
                continue
            name, nums, note = m.group(1), [int(t) for t in m.group(2).split() if t != "exact"], (m.group(3) or "").strip()
            g = words.get(name)
            if g is None:
                print(f"{f.name}: {name}: there is no such word (excluded?)")
                continue
            need = len(footprint(g.text)) - 1
            if nums != [-1] and (len(nums) != need or any(b <= a for a, b in zip(nums, nums[1:]))):
                print(f"{f.name}: {name} ({g.text}): {len(nums)} cuts given, {need} needed, ascending — left out")
                continue
            reviewed.add(name)
            seen_fix += 1
            kept[name] = f"{name}: {' '.join(map(str, nums))}" + (f"  # {note}" if note else f"  # {g.text}")
    multi = [o for o, g in words.items() if len(footprint(g.text)) > 1]
    missing = [o for o in multi if o not in reviewed]
    loose = [o for o in multi if o not in kept]
    print(f"{seen_ok} words confirmed ({frozen} frozen now), {seen_fix} corrected, {len(missing)} of {len(multi)} words "
          f"not reviewed, {len(loose)} without fixed cuts")

    def order(name: str):
        page, line, item = name.split("/")
        return (page, int(line[1:]), int(item))
    body = "\n".join((was[k] + "\n" if k in was else "") + kept[k] for k in sorted(kept, key=order))
    if dry:
        print(f"(dry run: {len(kept)} lines would be written)")
        return
    target.write_text(HEAD + body + "\n", encoding="utf-8", newline="\n")
    print(f"{len(kept)} lines written to {target}")


if __name__ == "__main__":
    main()
