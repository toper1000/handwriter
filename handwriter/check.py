"""``check``: can this solution file be written, and with what?

Validates the file against the format (done by the parser) and against the glyph library:
every symbol must exist as real handwriting or be buildable from it, every word must be
writable.  Nothing is rendered.  Problems carry the line number of the block they are in.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .document import Document, Problem, all_inlines
from .inline import inline_needs
from .library import Library
from .symbols import BY_LABEL


@dataclass
class CheckResult:
    problems: list[Problem] = field(default_factory=list)
    synthesized: dict[str, int] = field(default_factory=dict)  # symbols that are not real handwriting
    assembled: dict[str, int] = field(default_factory=dict)  # words that are not written as a whole
    whole_words: int = 0

    @property
    def ok(self) -> bool:
        return not any(p.severity == "error" for p in self.problems)


def _name(label: str) -> str:
    s = BY_LABEL.get(label)
    if s is None:
        return label
    spelled = s.latex[0] if s.latex else label
    return f"{s.name} ({spelled})"


def check_document(doc: Document, lib: Library, hand=None) -> CheckResult:
    from .pipeline import make_hand

    res = CheckResult(problems=list(doc.problems))
    hand = hand or make_hand(lib, np.random.default_rng(0))
    synth, words = hand.synth, hand.words
    seen_missing: set[tuple[int, str]] = set()

    def symbol(label: str, level: int, line: int) -> None:
        if lib.variants(label, min(level, 1), sources=("template", "sample")) or \
                lib.variants(label, 1 - min(level, 1), sources=("template", "sample")):
            return
        if synth is not None and synth(label, 0, None) is not None:
            res.synthesized[label] = res.synthesized.get(label, 0) + 1
            return
        if (line, label) not in seen_missing:
            seen_missing.add((line, label))
            res.problems.append(Problem(line, 1, f"glyph missing from the library: {_name(label)}"))

    for line, segs in all_inlines(doc):
        for need in inline_needs(segs):
            label = need.label
            if label.startswith("word:"):
                w = label[5:]
                if w.isascii():
                    for ch in w:
                        symbol(ch, need.level, line)
                    continue
                if lib.words.get(w):
                    res.whole_words += 1
                    continue
                ok, why = words.can_write(w) if words is not None else (False, "no word library")
                if ok:
                    res.assembled[w] = res.assembled.get(w, 0) + 1
                elif (line, w) not in seen_missing:
                    seen_missing.add((line, w))
                    res.problems.append(Problem(line, 1, f"the word “{w}” cannot be written: {why}"))
            elif label.startswith("fn:"):
                if lib.has(label):
                    continue
                for ch in label[3:]:
                    symbol(ch, need.level, line)
            elif label in ("fracbar", "overline", "underline", "tablerule"):
                if not (lib.has("fracbar") or lib.has("minus")):
                    res.problems.append(Problem(line, 1, "no stroke in the library to draw a bar with"))
            elif label == "evalbar":
                symbol("vert", need.level, line)
            else:
                symbol(label, need.level, line)
    res.problems.sort(key=lambda p: (p.line, p.column))
    return res


def report(res: CheckResult) -> str:
    out = [str(p) for p in res.problems]
    if res.synthesized:
        out.append("synthesized symbols (built from your strokes, not written by you): "
                   + ", ".join(sorted(res.synthesized)))
    if res.assembled:
        out.append("words that will be assembled from pieces of your words: " + ", ".join(sorted(res.assembled)))
    errors = sum(p.severity == "error" for p in res.problems)
    warnings = len(res.problems) - errors
    out.append(f"{'OK' if errors == 0 else 'FAILED'}: {errors} error(s), {warnings} warning(s)")
    return "\n".join(out)
