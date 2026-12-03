"""One-off: record contaminated blobs reported by the aligners as ``X:`` lines (idempotent)."""
from __future__ import annotations

from pathlib import Path
from handwriter import places  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

REPORTED = {
    "sample-2": ("93 129 233", "fraction bars fused with letters and exponents of their numerator/denominator"),
    "sample-3": ("134 188 234 275", "integral sign with a limit digit; fraction bars with r / 6 / 9"),
    "sample-4": ("56 78 354 479 419 201", "fraction bars with a digit; blobs holding an upper limit"),
    "sample-5": ("11 255 315 351 406", "word with a stray exponent; integral with a 6; bars with phi / 2; root blob with a 0"),
    "sample-6": ("246", "fraction bar fused with letters of its numerator"),
}


def main() -> None:
    for name, (comps, why) in REPORTED.items():
        f = places.current().harvest / f"{name}.txt"
        text = f.read_text(encoding="utf-8-sig")
        if any(line.startswith("X:") for line in text.splitlines()):
            print(name, "already has an X: line")
            continue
        backup = f.with_suffix(".txt.bak")
        backup.write_bytes(f.read_bytes())
        text = text.rstrip("\n") + f"\n# contaminated blobs (reported by the aligner): {why}\nX: {comps}\n"
        f.write_bytes(text.encode("utf-8"))
        backup.unlink()
        print(name, "X:", comps)


if __name__ == "__main__":
    main()
