"""Prepare pages again after a change of the extraction and say what happened to the blobs.

usage: python -m tools.reprep [page ...]            (default: every aligned page)
       python -m tools.reprep --compare [page ...]  only compare out/cache with out/cache_before

The caches of the pages (out/cache/<page>.prep.npz, .layer.npz, .rect.jpg) are moved to
out/cache_before/ and the pages are prepared afresh.  The alignments refer to blobs by number;
numbers are carried over by ``harvest._stable_numbers`` (same place, at least 60 % overlap).
The report lists, per page: blobs then and now, how many of the blobs used by the alignment
were found again, and the ones that were not (these have to be looked at: tools.harvest_cli
check <page>).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter import places  # noqa: E402

from handwriter.harvest import CACHE, _aligned_numbers, prepare, template_photos  # noqa: E402

BEFORE = ROOT / "out" / "cache_before"


def pages_all() -> list[str]:
    out = sorted(p.stem for p in places.current().harvest.glob("sample-*.txt"))
    return out + sorted(p for p in template_photos() if (places.current().harvest / f"{p}.txt").exists())


def boxes(path: Path) -> dict[int, tuple]:
    z = np.load(path, allow_pickle=False)
    return {int(r[0]): (int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[9])) for r in z["comps"]}


def legacy_ok(old_f: Path, new_f: Path) -> str:
    """Were the old blobs reproduced exactly before they were carried over?  (checksum of the label image)"""
    import json
    meta = json.loads(str(np.load(new_f, allow_pickle=False)["meta"]))
    if "legacy_check" not in meta:
        return "segmented afresh"
    old = int(np.load(old_f, allow_pickle=False)["labels"].astype(np.int64).sum() % (2 ** 31))
    return "old blobs reproduced exactly" if old == meta["legacy_check"] else "OLD BLOBS NOT REPRODUCED EXACTLY"


def compare(page: str) -> int:
    old_f, new_f = BEFORE / f"{page}.prep.npz", CACHE / f"{page}.prep.npz"
    if not old_f.exists() or not new_f.exists():
        print(f"{page}: nothing to compare")
        return 0
    old, new = boxes(old_f), boxes(new_f)
    used = _aligned_numbers(page)
    lost = sorted(k for k in used if k in old and k not in new)
    fresh = sorted(k for k in new if k not in old)
    gone = sorted(k for k in old if k not in new)
    moved_row = sorted(k for k in used if k in old and k in new and old[k][5] != new[k][5])
    shift = [abs(new[k][0] - old[k][0]) + abs(new[k][1] - old[k][1]) for k in old if k in new]
    grow = [new[k][4] / max(old[k][4], 1) for k in old if k in new and old[k][4] >= 300]
    print(f"{page}: {legacy_ok(old_f, new_f)}; {len(old)} blobs before, {len(new)} now; {len(gone)} gone, {len(fresh)} new; "
          f"used by the alignment: {len(used)}, lost: {len(lost)}; rows changed: {len(moved_row)}; "
          f"median shift {np.median(shift) if shift else 0:.0f} px; area ratio median {np.median(grow) if grow else 1:.3f} "
          f"(5-95 %: {np.percentile(grow, 5) if grow else 1:.2f}-{np.percentile(grow, 95) if grow else 1:.2f})")
    if lost:
        print("   LOST (used by the alignment):", " ".join(map(str, lost)))
    if moved_row:
        print("   now in another row:", " ".join(f"{k}(L{old[k][5]}->L{new[k][5]})" for k in moved_row))
    big_new = [k for k in fresh if new[k][4] >= 150]
    if big_new:
        print("   new blobs of some size:", " ".join(f"{k}(L{new[k][5]}, area {new[k][4]})" for k in big_new))
    odd = [k for k in old if k in new and old[k][4] >= 300 and not (0.75 < new[k][4] / old[k][4] < 1.33)]
    if odd:
        print("   blobs whose area changed by more than a third:", " ".join(f"{k}({old[k][4]}->{new[k][4]})" for k in odd))
    return len(lost)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only_compare = "--compare" in sys.argv
    pages = args or pages_all()
    BEFORE.mkdir(parents=True, exist_ok=True)
    bad = 0
    for page in pages:
        if not only_compare:
            for suffix in (".prep.npz", ".layer.npz", ".rect.jpg"):  # (.layer0.npz, the old raster, never changes)
                f = CACHE / f"{page}{suffix}"
                if f.exists():
                    if suffix == ".prep.npz" and not (BEFORE / f.name).exists():
                        shutil.copy2(f, BEFORE / f.name)  # the first state is the reference
                    f.unlink()
            try:
                prepare(page)
            except RuntimeError as e:
                print(f"{page}: FAILED: {e}")
                bad += 1
                continue
        bad += compare(page)
        sys.stdout.flush()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
