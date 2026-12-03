"""Generate TEMPLATE.md and INVENTORY.md from template/manifest.txt and the symbol table.

usage:  python -m tools.build_template [--check]

--check only validates the manifest and prints statistics (nothing is written).
Exit code 1 if the manifest has layout problems or a core symbol is never collected.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwriter.inline import MathSeg, TextSeg, UnderlineSeg, words_of  # noqa: E402
from handwriter.symbols import BY_LABEL, CATEGORIES, CYR_LOWER, CYR_UPPER, SYMBOLS  # noqa: E402
from handwriter.template import (PAGE_LINES, TOP_LINE, TPage, TRow, cell_gap, coverage,  # noqa: E402
                                 load_manifest, problems)

MANIFEST = ROOT / "template" / "manifest.txt"
PAIRS = ROOT / "template" / "design" / "uk_ngrams.json"
GAP = "&emsp;&emsp;&emsp;"

# ---------------------------------------------------------------------------------------
# display helpers (KaTeX in the VS Code / GitHub Markdown preview)
# ---------------------------------------------------------------------------------------

_DISPLAY_FIX = [
    (r"\cov", r"\operatorname{cov}"), (r"\sgn", r"\operatorname{sgn}"), (r"\grad", r"\operatorname{grad}"),
    (r"\rot", r"\operatorname{rot}"), (r"\const", r"\mathrm{const}"), (r"\No", r"\text{№}"),
]


def katex(src: str) -> str:
    for a, b in _DISPLAY_FIX:
        src = re.sub(re.escape(a) + r"(?![a-zA-Z])", lambda _m, b=b: b, src)
    return src


def show_segs(segs: list) -> str:
    out = []
    for s in segs:
        if isinstance(s, TextSeg):
            out.append(s.text)
        elif isinstance(s, MathSeg):
            out.append(f"$\\displaystyle {katex(s.src)}$")
        elif isinstance(s, UnderlineSeg):
            out.append(f"<u>{show_segs(s.body)}</u>")
    return "".join(out)


def show_row(row: TRow) -> str:
    if row.table is not None:
        cols = len(row.table[0])
        body = r" \\ \hline ".join(" & ".join(katex(c.src) for c in r) for r in row.table)
        return f"$\\begin{{array}}{{{'|'.join('c' * cols)}}} {body} \\end{{array}}$"
    return GAP.join(show_segs(c.segs) for c in row.cells)


# ---------------------------------------------------------------------------------------
# time estimate
# ---------------------------------------------------------------------------------------

def row_seconds(row: TRow) -> float:
    if row.kind == "para" or row.letters:
        letters = sum(len(c.src.replace(" ", "")) for c in row.cells)
        return 6 * row.span + (1.3 if row.letters else 0.5) * letters
    if row.kind == "text":
        letters = sum(len(s.text.replace(" ", "")) for c in row.cells for s in c.segs if isinstance(s, TextSeg))
        extra = sum(len(c.needs) for c in row.cells) * 0.3
        return 4 + 0.42 * letters + extra
    glyphs = sum(len(c.needs) for c in row.cells)
    if row.natural or row.table is not None:
        return 5 + 0.95 * glyphs
    return 4 + 1.15 * glyphs + 0.35 * len(row.cells)


def page_minutes(page: TPage) -> float:
    return (25 + sum(row_seconds(r) for r in page.rows)) / 60


# ---------------------------------------------------------------------------------------
# TEMPLATE.md
# ---------------------------------------------------------------------------------------

HEAD = """# Handwriting template

*Generated from `template/manifest.txt` — do not edit by hand.*
Open this file in the Markdown preview (VS Code: **Ctrl+Shift+V**).

The renderer is built from your handwriting. The template is written in steps, one thing at a
time, and each step is useful on its own.

| Step | What it gives | Pages | Time |
|---|---|---|---|
| 1 — letters and words (**done**: written, photographed and in use since 2026-11-25) | any Ukrainian word, capitals, punctuation | {w_pages} | about {t_words} min |
| 2 — symbols and formulas (later) | your own Greek and Latin letters, operators, whole probability formulas | {c_pages} | about {t_core} min |
| 3 — extras (later) | rare symbols, more formulas | {e_pages} | about {t_ext} min |

---

# Step 1 — letters and words

## What you write, and why not just the alphabet

Your prose is joined handwriting. The shape of a letter depends on its neighbours, and letters
such as и, ш, т, л, м, н, п differ mainly in how their strokes are joined, so words put together
from separately written letters would not look like your writing. The assembled words were
unreadable so far because I had only 41 of your words to cut pieces from. So this step is mostly
**words**:

| Page | What | What it is for |
|---|---|---|
| W1 | a short text, copied as ordinary running text | how you write prose: gaps between words, punctuation, ends of lines, a new paragraph |
| W2 | the alphabet letter by letter, short phrases with every punctuation mark, the first words | letters that stand alone («а)», «і», «в»), capitals, every mark in its real place |
| W3–W5 | words chosen by a program from word statistics | the commonest words of ordinary text and of solutions as whole words, and the pairs of letters that occur most |

Together: **{n_words} words, {n_letters} letters.** The pairs of letters on these pages make up
**{pair_cov} %** of all joins between letters in ordinary Ukrainian text ({pair_cov2} % are written
at least twice). Every letter is written at least {min_letter} times (the rarest, ґ, {n_g} times) and
every capital at least {min_cap} times (И and Ь, which do not start ordinary words, once). A word
that is not on these pages is then assembled from pieces of these words, cut inside pairs of
letters that you really wrote.

The pages are in order of importance.

## How to write

1. **Write as you do in a solution you hand in:** your normal speed and size, joined as usual.
   Do not make it neater than your real pages, and do not copy the printed shapes on the screen:
   they only say *which* letter to write. The renders will look exactly as careful or as hurried
   as these pages.
2. **Pen and paper.** The pen you normally use, and a squared notebook. If you still have the
   notebook the two blank photos in `input/blank/` came from, use it: I then see your real ink on
   the very paper the pages are rendered on. Otherwise any squared notebook will do.
3. **One side of the sheet only.** Use right-hand pages and leave their backs empty: ink shows
   through the paper and would end up inside the letters.
4. **Top line: the page code** (`W1`, `W2`, …), on the second grid line from the top.
5. **W1 is text:** copy it the way you would write it in your notebook (see the page).
6. **W2–W5 are rows.** One numbered row is one line in the notebook, **on every second grid
   line**, as you always write. Start each row where you normally start a line, about two cells
   from the fold.
7. **Between words: your normal gap,** about one cell, not narrower. The gaps are how the program
   tells the words apart.
8. **Single letters** (rows 1–7 of W2): each letter on its own, about one empty cell between them.
9. If a row does not fit the width, do not squeeze it: continue on the next line.
10. The pages do not have to be written in one sitting.

## If you make a mistake

- A letter that came out ugly, but the way it sometimes does when you write: leave it.
- A wrong or missing letter, a wrong word: **cross the word out with one line and write it again
  right after it.** Do not repair a letter by writing over it.
- A skipped row: write it when you notice, lower on the page, and tell me (“W3: row 6 comes after
  row 9”).
- A page that went badly wrong: write it again on the next page and photograph only the good one.

## Photographing

- Your phone, the ordinary photo mode, main camera (1×). **No flash, no zoom, no filters, no
  “scan document” mode:** an ordinary photo, taken the way you took the sample pages.
- **One page per photo,** phone upright and roughly parallel to the page, the whole page in the
  frame with a little margin on all four sides.
- **Even light, and no shadow** of your hand or the phone on the page. Daylight by a window is best.
- Lay the notebook flat and **put a clean white sheet of paper under the page** you are shooting,
  so that nothing shows through from the pages below.
- Tap the page to focus and hold still. **Take two shots of every page.** Zoomed in, the printed
  grid should look sharp in the corners too.
- Do not crop, rotate or edit the photos.
- If you wrote in a notebook other than the one in `input/blank/`, also photograph one empty
  page of it the same way.

## Giving me the photos

- Copy the **original files** from the phone into the folder `input/template/` of this project
  (it already exists). A cable, a cloud drive or a messenger's “send as file” keep the original;
  an ordinary messenger photo or a screenshot does not.
- **Do not paste them into the chat:** the chat shrinks images, and the program needs the files.
- File names do not matter, because the page code is on the page. If you rename them,
  `W1.jpg` … `W5.jpg` is the tidy way. Keep both shots of a page.
- Then tell me to start. I will show you a short text that is on none of these pages, written by
  the program in your hand.
"""

LATER = """---

# Later steps — symbols and formulas (not now)

Nothing below is needed for step 1. It stays here so that the plan is in one place. Step 2 gives
the renderer your own Greek and Latin letters, operators and whole probability formulas in place
of the ones it now builds itself; step 3 adds rare symbols. Each page is useful on its own.

## How these pages are written

Pen, paper, one side of the sheet, the page code, photographing and sending are as in step 1.
What differs:

1. **Rows are further apart: start every row 3 lines below the previous one** (two empty rows of
   cells in between). Where a row is marked **↓4**, **↓5**, … start it that many lines lower: it is
   a tall one. The exact count is not critical; what matters is that rows never touch each other.
2. **Rows with several items** (shown with wide gaps): write the items left to right and leave
   **about one empty cell between items**; leave **two empty cells** wherever a row is marked
   *← 2 cells apart* (its items have spaces of their own, like `(x, y)` or `a + b`). Things inside
   one item (`x²`, `dx`, `P(A|B)`, `0,25`) are written with your normal spacing.
3. **Rows with one formula** (no wide gaps): write them exactly as you would in a solution.
4. Normal size. Do not aim at the cells; the grid is only for the row and item spacing.
5. A wrong or missing symbol: cross out the whole row with one long line and write the row again
   on the next free line.
"""

OUTRO = """## Adding more later

The library is built per photo and can grow at any time:

1. I (or you) append a new page to `template/manifest.txt`: any words, symbols or formulas, in the
   same notation as the solution files.
2. `python -m tools.build_template` regenerates this file with the new page at the end.
3. You write that page, photograph it into `input/template/`, and the library is rebuilt. Pages that
   are already photographed are not touched, and a word or symbol written again simply adds more
   variants.

The renderer's `check` command tells you which symbols of a solution are missing from the library
and which words would be assembled from pieces, so new pages can be driven by what you need.
"""


def page_span(ids: list[str]) -> str:
    """'A1–A8, F1, F2' for a list of page codes."""
    out: list[str] = []
    i = 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1][0] == ids[i][0] and int(ids[j + 1][1:]) == int(ids[j][1:]) + 1:
            j += 1
        out.append(ids[i] if j == i else (f"{ids[i]}, {ids[j]}" if j == i + 1 else f"{ids[i]}–{ids[j]}"))
        i = j + 1
    return ", ".join(out)


def word_page_facts(pages: list[TPage]) -> dict:
    """The numbers quoted in the instructions of step 1 (and checked by the tests)."""
    letters: dict[str, int] = {}
    caps: dict[str, int] = {}
    pairs: dict[str, int] = {}
    n_words = n_letters = 0
    for p in pages:
        if p.part != "words":
            continue
        for r in p.rows[1:]:
            for c in r.cells:
                for w in words_of(c.segs):
                    low = w.lower()
                    for ch in low:
                        if ch in CYR_LOWER:
                            letters[ch] = letters.get(ch, 0) + 1
                    if w[0] in CYR_UPPER:
                        caps[w[0]] = caps.get(w[0], 0) + 1
                    if r.letters:
                        continue
                    n_words += 1
                    n_letters += sum(ch in CYR_LOWER for ch in low)
                    for a, b in zip(low, low[1:]):
                        if a in CYR_LOWER and b in CYR_LOWER:
                            pairs[a + b] = pairs.get(a + b, 0) + 1
    ref = json.loads(PAIRS.read_text(encoding="utf-8"))["pairs"]
    ref = {k: v for k, v in ref.items() if k[0] in CYR_LOWER and k[1] in CYR_LOWER}
    total = sum(ref.values())
    return {
        "n_words": n_words, "n_letters": n_letters,
        "pair_cov": 100.0 * sum(v for k, v in ref.items() if pairs.get(k, 0) >= 1) / total,
        "pair_cov2": 100.0 * sum(v for k, v in ref.items() if pairs.get(k, 0) >= 2) / total,
        "letters": letters, "capitals": caps, "pairs": len(pairs),
        "min_letter": min(letters.get(ch, 0) for ch in CYR_LOWER if ch != "ґ"),
        "n_g": letters.get("ґ", 0),
        "min_cap": min(caps.get(ch, 0) for ch in CYR_UPPER if ch not in "ИЬ"),
    }


def minutes_of(pages: list[TPage], part: str) -> int:
    ps = [p for p in pages if p.part == part]
    return int(round((sum(page_minutes(p) for p in ps) + 0.5 * len(ps)) / 5) * 5)


def show_word_page(p: TPage) -> list[str]:
    out = [f"### Page {p.id} — {p.title}\n"]
    paras = [r for r in p.rows[1:] if r.kind == "para"]
    if paras:
        out.append("Copy this text **as ordinary running text**, the way you would write it in your notebook: "
                   "on every second line, from your usual left edge to the right edge, breaking the lines "
                   "wherever they end for you (split a word at the end of a line only if that is what you "
                   "normally do). Begin the second paragraph the way you begin a new paragraph. Punctuation "
                   "as printed.\n")
        out.append(f"**Top line:** `{p.id}`\n")
        for r in paras:
            out.append("> " + show_segs(r.cells[0].segs) + "\n")
        return out
    for r in p.rows[1:]:
        if r.note:
            out.append(f"- *{r.note}*")
    if any(r.note for r in p.rows[1:]):
        out.append("")
    out.append("| Row | Write |")
    out.append("|---|---|")
    out.append(f"| top | `{p.id}` &emsp; ← the page code, on the 2nd line from the top |")
    for r in p.rows[1:]:
        text = "&emsp;&ensp;".join(c.src for c in r.cells) if r.letters else show_row(r)
        out.append(f"| **{r.index}** | {text} |")
    out.append("")
    return out


def write_template_md(pages: list[TPage]) -> str:
    words = [p for p in pages if p.part == "words"]
    core = [p for p in pages if p.part == "core"]
    ext = [p for p in pages if p.part == "ext"]
    facts = word_page_facts(pages)
    out = [HEAD.format(
        w_pages=page_span([p.id for p in words]), c_pages=page_span([p.id for p in core]),
        e_pages=page_span([p.id for p in ext]), t_words=minutes_of(pages, "words"),
        t_core=minutes_of(pages, "core"), t_ext=minutes_of(pages, "ext"),
        n_words=facts["n_words"], n_letters=facts["n_letters"], pair_cov=f"{facts['pair_cov']:.0f}",
        pair_cov2=f"{facts['pair_cov2']:.0f}", min_letter=facts["min_letter"], n_g=facts["n_g"],
        min_cap=facts["min_cap"])]
    out.append("## The pages of step 1\n")
    out.append("| Page | Contents | Rows | Minutes |")
    out.append("|---|---|---|---|")
    for p in words:
        rows = "text" if any(r.kind == "para" for r in p.rows) else str(len(p.rows) - 1)
        out.append(f"| {p.id} | {p.title} | {rows} | {page_minutes(p):.0f} |")
    out.append("")
    out.append(f"With the photographs: **about {minutes_of(pages, 'words')} minutes.** The minutes are an "
               f"estimate for a quick writer; tell me the real figure and I will correct them.\n")
    for p in words:
        out += show_word_page(p)
    out.append(LATER)
    out.append("## The pages of steps 2 and 3\n")
    out.append("| Page | Contents | Rows | Minutes |")
    out.append("|---|---|---|---|")
    for part, title in (("core", "Step 2"), ("ext", "Step 3")):
        out.append(f"| **{title}** | | | |")
        for p in pages:
            if p.part == part:
                out.append(f"| {p.id} | {p.title} | {len(p.rows) - 1} | {page_minutes(p):.0f} |")
    out.append("")
    for p in core + ext:
        tag = "" if p.part == "core" else " *(step 3)*"
        out.append(f"---\n\n### Page {p.id} — {p.title}{tag}\n")
        kinds = {r.kind for r in p.rows[1:]}
        natural = all(r.natural or r.table is not None for r in p.rows[1:])
        if natural and kinds <= {"math", "table"}:
            out.append("Each row is one formula. Write it as you would in a solution — normal spacing, "
                       "normal size.\n")
        elif natural:
            out.append("Each row is one line of a solution. Joined handwriting, normal spacing, normal speed.\n")
        elif kinds == {"text"}:
            out.append("Joined handwriting, normal speed. Rows shown with wide gaps are separate items "
                       "(two empty cells between them); the others are ordinary lines.\n")
        else:
            out.append("One empty cell between items (two where marked).\n")
        out.append(f"**0**{GAP}$\\displaystyle {p.id}$ &emsp; ← the page code, on the 2nd line from the top\n")
        for r in p.rows[1:]:
            step = f" **↓{r.step}**" if r.step != 3 else ""
            wide = " &emsp;*← 2 cells apart*" if (len(r.cells) > 1 and r.table is None and cell_gap(r) >= 2
                                                  and r.kind == "math") else ""
            out.append(f"**{r.index}**{step}{GAP}{show_row(r)}{wide}\n")
            if r.note:
                out.append(f"&emsp;&emsp;*{r.note}*\n")
    out.append("---\n")
    out.append(OUTRO)
    return "\n".join(out)


# ---------------------------------------------------------------------------------------
# INVENTORY.md
# ---------------------------------------------------------------------------------------

_SHOW = {
    "fracbar": r"\frac{a}{b}", "radical": r"\sqrt{x},\ \sqrt[3]{x}", "overline": r"\bar{A},\ \overline{A+B}",
    "hat": r"\hat{a}", "tilde": r"\tilde{x}", "vec": r"\vec{a}", "underline": r"\underline{x = 5}",
    "casesbrace": r"\begin{cases} a \\ b \end{cases}", "evalbar": r"\left. F(x) \right|_a^b",
    "tablerule": r"\begin{array}{c|c} x & 1 \\ \hline p & 1 \end{array}", "degree": r"90^\circ",
    "prime": r"f'", "numero": r"\text{№}", "dash": r"\text{—}", "hyphen": r"\text{-}", "laquo": r"\text{«}",
    "raquo": r"\text{»}", "apostrophe": r"\text{'}", "lbrace": r"\{", "rbrace": r"\}", "vert": r"\vert",
    "dvert": r"\Vert", "percent": r"\%",
}
_TYPE = {
    "fracbar": r"`\frac{a}{b}`", "radical": r"`\sqrt{x}`, `\sqrt[3]{x}`",
    "overline": r"`\bar{A}`, `\overline{A+B}`", "hat": r"`\hat{a}`", "tilde": r"`\tilde{x}`",
    "vec": r"`\vec{a}`", "underline": r"`\underline{...}`", "casesbrace": r"`\begin{cases} ... \end{cases}`",
    "evalbar": r"`\left. ... \right|_a^b`", "tablerule": "table block", "degree": r"`^\circ`",
    "numero": "`№` in text", "dash": "`—` in text", "hyphen": "`-` in text", "laquo": "`«` in text",
    "raquo": "`»` in text", "apostrophe": "`'` in text", "comma": "`,` and `{,}` (decimal)",
}

CONSTRUCTS = """## Constructs

Symbols are only half of it; these are the structures the layout engine will draw. All of them nest
freely (a fraction inside an exponent inside a fraction, a root inside a fraction, …).

| Construct | Example | Typed as |
|---|---|---|
| Index, exponent, both | $x_i,\\ x^2,\\ C_n^k,\\ e^{-x^2}$ | `x_i`, `x^2`, `C_n^k`, `e^{-x^2}` |
| Derivative strokes | $f',\\ y'',\\ z'_x$ | `f'`, `y''`, `z'_x` |
| Fraction (bar drawn to fit) | $\\frac{k - np}{\\sqrt{npq}}$ | `\\frac{k-np}{\\sqrt{npq}}` |
| Root of any degree | $\\sqrt{2\\pi},\\ \\sqrt[3]{x}$ | `\\sqrt{2\\pi}`, `\\sqrt[3]{x}` |
| Integral with limits (single, double, …) | $\\int_{-\\infty}^{+\\infty},\\ \\iint_D$ | `\\int_{-\\infty}^{+\\infty}`, `\\iint_D` |
| Sum, product with limits | $\\sum_{k=1}^{n},\\ \\prod_{i=1}^{n}$ | `\\sum_{k=1}^{n}`, `\\prod_{i=1}^{n}` |
| Limit, max, min with the condition underneath | $\\lim_{n\\to\\infty},\\ \\max_i$ | `\\lim_{n\\to\\infty}`, `\\max_i` |
| Evaluation bar with limits | $\\left.\\frac{x^3}{3}\\right\\vert_0^1,\\ \\left[\\frac{x^2}{2}\\right]_0^1$ | `\\left.\\frac{x^3}{3}\\right|_0^1` |
| Brackets growing with their content | $\\left(1+\\frac{1}{n}\\right)^n,\\ \\left\\vert\\frac{a}{b}\\right\\vert$ | plain `( )`, `[ ]`, `\\{ \\}` grow automatically; `\\left… \\right…` also accepted |
| Binomial coefficient | $\\binom{n}{k}$ | `\\binom{n}{k}` |
| Bar, hat, tilde over a letter or an expression | $\\bar{A},\\ \\overline{A+B},\\ \\hat{p},\\ \\tilde{x}$ | `\\bar{A}`, `\\overline{A+B}`, `\\hat{p}`, `\\tilde{x}` |
| Piecewise definition, system (tall brace) | $F(x)=\\begin{cases}0, & x\\le 0\\\\ 1, & x>0\\end{cases}$ | `\\begin{cases} ... \\end{cases}` |
| Decimal comma, percent, interval | $0{,}25;\\ 12{,}5\\%;\\ [a;\\ b]$ | `0{,}25`, `12{,}5\\%`, `[a; b]` |
| Chain of equalities over several lines | break at `=`, `+`, `−`, the sign repeated at the start of the next line (as on your pages) | automatic, or forced by the author |
| Hand-ruled table (distribution series) | $\\begin{array}{c\\vert c\\vert c} x_i & 1 & 2 \\\\ \\hline p_i & 0{,}3 & 0{,}7 \\end{array}$ | table block (see FORMAT.md when it exists) |
| Words inside a formula | $x > 0 \\text{ при } t \\to \\infty$ | `\\text{при}` |
| Text line with formulas inside | Тоді $P(A) = 0{,}3$. | `Тоді $P(A) = 0{,}3$.` |
| Heading of a problem | № 7 (centred, as on your pages) | heading line |
| Item labels | 1) 2) а) б) | as text |
| Underlined answer | <u>Відповідь: $0{,}3$</u> | `\\underline{...}` |
| Empty rows between blocks, reserved empty space for a drawing, forced line and page breaks | — | block-level commands |

Not planned for now: drawings (graphs, Venn diagrams, trees), matrices and determinants, chemistry,
crossed-out corrections. Say so if any of these should be in.
"""


def _cell(text: str) -> str:
    return text.replace("|", r"\|")


def write_inventory_md(pages: list[TPage]) -> tuple[str, list[str]]:
    cov_core = coverage(pages, ("words", "core"))
    cov_all = coverage(pages)
    cov_words = coverage(pages, "words")
    missing: list[str] = []
    out = ["# Symbol inventory\n",
           "*Generated from `handwriter/symbols.py` and `template/manifest.txt` — do not edit by hand.*  ",
           "Open in the Markdown preview (VS Code: **Ctrl+Shift+V**).\n",
           "Everything the renderer will be able to write, compiled from what a probability course and a "
           "calculus course need and from your eight sample pages. **Please read it through and tell me "
           "what is missing or what you never use.** A symbol that is not in the library is never "
           "replaced by something similar: `check` and the renderer stop and name it.\n",
           "The numbers say how many separate handwritten instances the template collects: at normal "
           "size / at index size / drawn tall, in steps 1 and 2 of the template; “+ext” is the total "
           "once step 3 is written too. Many more "
           "instances of the common symbols (digits, x, y, r, =, +, −, brackets, fraction bars, "
           "integrals, sin, cos, φ, π) will be harvested from your sample pages on top of these.\n"]
    for cat, title in CATEGORIES.items():
        syms = [s for s in SYMBOLS if s.cat == cat]
        if cat in ("cyr_lower", "cyr_upper"):
            continue
        out.append(f"## {title}\n")
        out.append("| Symbol | Typed as | Meaning | Normal | Index size | Tall | Part |")
        out.append("|---|---|---|---|---|---|---|")
        for s in syms:
            if cat == "func":
                shown = "$" + katex(s.latex[0]) + "$"
            else:
                shown = "$" + _SHOW.get(s.label, s.latex[0]) + "$"
            typed = _TYPE.get(s.label) or ", ".join(f"`{x}`" for x in s.latex)
            n, sm, tl = cov_core.normal[s.label], cov_core.small[s.label], cov_core.tall[s.label]
            na, sma, tla = cov_all.normal[s.label], cov_all.small[s.label], cov_all.tall[s.label]
            if s.label in ("apostrophe", "hyphen"):  # written inside words
                chars = "'ʼ’" if s.label == "apostrophe" else "-‐"
                n += sum(cov_core.letters[ch] for ch in chars)
                na += sum(cov_all.letters[ch] for ch in chars)

            def num(a, b):
                return f"{a}" if a == b else (f"{a} (+ext {b})" if a else f"ext {b}")
            total_core = n + sm + tl
            total_all = na + sma + tla
            if s.tier == "core" and total_core == 0:
                missing.append(s.label)
            if total_all == 0:
                missing.append(s.label + " (nowhere)") if s.tier != "core" else None
            part = {"core": "core", "ext": "rare"}[s.tier]
            out.append(f"| {_cell(shown)} | {_cell(typed)} | {s.name} | {num(n, na) if na else '—'} | "
                       f"{num(sm, sma) if sma else '—'} | {num(tl, tla) if tla else '—'} | {part} |")
        out.append("")
    # ---- Ukrainian letters --------------------------------------------------------------
    out.append("## Ukrainian handwriting\n")
    out.append("Your prose is joined, so letters are not collected one by one: they are cut out of whole "
               "words at the connecting strokes, together with their neighbours. A word that was written "
               "as a whole is reused as a whole; any other word is assembled from the longest pieces "
               "available, and the render report lists every word that had to be assembled.\n")
    out.append("How often each letter occurs on the word pages of the template (step 1: inside words and "
               "on its own), and how often as a capital at the start of a word:\n")
    out.append("| Letter | In words | As capital | | Letter | In words | As capital |")
    out.append("|---|---|---|---|---|---|---|")
    rows = []
    for lo in CYR_LOWER:
        up = lo.upper()
        c, a = cov_words.letters[lo], cov_all.letters[lo]
        ci, ai = cov_words.initial[up], cov_all.initial[up]
        cap = "—" if up not in CYR_UPPER or ai == 0 else (f"{ci}" if ci == ai else f"{ci} (+ext {ai})")
        rows.append(f"{lo} {up if up in CYR_UPPER else ''} | {c}{'' if c == a else f' (+ext {a})'} | {cap}")
        if lo != "ґ" and c < 2:
            missing.append(f"letter {lo} only {c}x on the word pages")
    half = (len(rows) + 1) // 2
    for i in range(half):
        right = rows[i + half] if i + half < len(rows) else " | | "
        out.append(f"| {rows[i]} | | {right} |")
    out.append("")
    words = sorted(cov_all.words.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    cyr_words = [(w, n) for w, n in words if any(ch.lower() in CYR_LOWER for ch in w)]
    out.append(f"**{len(cyr_words)} different words, {sum(n for _, n in cyr_words)} written instances** "
               f"({sum(cov_all.letters.values())} letters). Whole words in the template:\n")
    out.append(", ".join(f"{w}" + (f" ×{n}" if n > 1 else "") for w, n in
                         sorted(cyr_words, key=lambda kv: kv[0].lower())) + "\n")
    out.append("Also available as whole words, harvested from your sample pages: Область, інтегрування, "
               "Перший, Другий, інтеграл, Підставляємо, значення, Знайти, масу, пластинки, густиною, "
               "Знаходимо, лінію, перетину, поверхонь, задовольняє, умову, Проекція, лінії, Межі, площу, "
               "фігури, обмеженої, лініями, Скласти, рівняння, дотичної, площини, нормалі, поверхні, "
               "точці, Досліджуємо, функцію, Відрізок, об'єм, тіла, обмеженого, поверхнями, октант, "
               "октанті, Знайдемо, область, площині.\n")
    out.append(CONSTRUCTS)
    return "\n".join(out), missing


# ---------------------------------------------------------------------------------------

def main() -> int:
    check_only = "--check" in sys.argv
    pages = load_manifest(MANIFEST)
    probs = problems(pages)
    cov_w = coverage(pages, "words")
    cov = coverage(pages, ("words", "core"))
    cov_all = coverage(pages)
    print(f"{len(pages)} pages; word pages: {sum(cov_w.words.values())} words, {sum(cov_w.letters.values())} "
          f"letters; steps 1-2: {cov.total_glyphs()} symbol instances; with step 3: {cov_all.total_glyphs()}")
    for p in pages:
        widest = max((r for r in p.rows if r.kind != "para"), key=lambda r: r.width)
        print(f"  {p.id:4s} {p.part:5s} rows={len(p.rows) - 1:2d} lines={p.lines_used:2d}/{PAGE_LINES} "
              f"widest=row {widest.index} ({widest.width:.1f} cells)  ~{page_minutes(p):.1f} min   {p.title}")
    template_md = write_template_md(pages)
    inventory_md, missing = write_inventory_md(pages)
    for m in probs:
        print("PROBLEM:", m)
    for m in missing:
        print("NOT COLLECTED:", m)
    if check_only:
        print("letters (word pages):", " ".join(f"{k}{v}" for k, v in sorted(cov_w.letters.items())))
        print("capitals (word pages):", " ".join(f"{k}{v}" for k, v in sorted(cov_w.initial.items()) if k.isupper()))
        print("marks (word pages):", {k: v for k, v in cov_w.normal.items() if not k.isdigit()})
        print("word-page facts:", word_page_facts(pages))
        low = {k: v for k, v in cov.normal.items() if v < 3 and k in BY_LABEL and BY_LABEL[k].tier == "core"}
        print("core symbols with < 3 normal-size instances:", low)
        print("small-size instances:", dict(sorted(cov.small.items(), key=lambda kv: -kv[1])))
        print("tall instances:", dict(cov.tall))
    else:
        (ROOT / "TEMPLATE.md").write_text(template_md, encoding="utf-8", newline="\n")
        (ROOT / "INVENTORY.md").write_text(inventory_md, encoding="utf-8", newline="\n")
        print("written: TEMPLATE.md, INVENTORY.md")
    return 1 if (probs or [m for m in missing if "nowhere" not in m]) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
