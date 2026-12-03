"""The symbol inventory: every glyph the renderer knows by name.

This table is the single source of truth for
  * what the input format accepts (LaTeX spelling and Unicode synonyms -> glyph label),
  * what the glyph library has to contain (INVENTORY.md and the template are generated
    from it),
  * the spacing class the layout engine uses for a symbol.

A *label* is the canonical name of a glyph shape in the library.  Two spellings that I
write the same way share one label (``\\varphi`` and ``\\phi``; the ratio colon and the
punctuation colon).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    label: str
    latex: tuple[str, ...]  # accepted spellings in math mode; the first one is canonical
    cat: str  # category key (see CATEGORIES)
    name: str  # human description
    cls: str = "ord"  # spacing class: ord | bin | rel | open | close | punct | op
    unicode: str = ""  # characters accepted as synonyms (first one is used for display)
    tier: str = "core"  # core: in the core template; ext: extension pages; rare: on request


CATEGORIES: dict[str, str] = {
    "digit": "Digits",
    "latin_lower": "Latin lowercase",
    "latin_upper": "Latin uppercase",
    "greek_lower": "Greek lowercase",
    "greek_upper": "Greek uppercase",
    "binop": "Arithmetic operators",
    "rel": "Relations",
    "arrow": "Arrows",
    "set": "Sets and logic",
    "misc": "Other math signs",
    "punct": "Punctuation",
    "delim": "Brackets and bars",
    "bigop": "Large operators",
    "stroke": "Strokes drawn to fit their content",
    "func": "Function names written as one unit",
    "cyr_lower": "Ukrainian lowercase (joined handwriting)",
    "cyr_upper": "Ukrainian capitals",
}

_S: list[Symbol] = []


def _add(label, latex, cat, name, cls="ord", unicode="", tier="core"):
    if isinstance(latex, str):
        latex = (latex,)
    _S.append(Symbol(label, tuple(latex), cat, name, cls, unicode, tier))


# ---- digits and Latin letters (typed as themselves) ------------------------------------
for ch in "0123456789":
    _add(ch, ch, "digit", f"digit {ch}")
for ch in "abcdefghijklmnopqrstuvwxyz":
    _add(ch, ch, "latin_lower", f"Latin {ch}")
for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _add(ch, ch, "latin_upper", f"Latin capital {ch}")

# ---- Greek -------------------------------------------------------------------------------
for label, latex, uni, tier in [
    ("alpha", r"\alpha", "α", "core"), ("beta", r"\beta", "β", "core"), ("gamma", r"\gamma", "γ", "core"),
    ("delta", r"\delta", "δ", "core"), ("epsilon", (r"\varepsilon", r"\epsilon"), "εϵ", "core"),
    ("zeta", r"\zeta", "ζ", "core"), ("eta", r"\eta", "η", "core"),
    ("theta", (r"\theta", r"\vartheta"), "θϑ", "core"), ("kappa", (r"\kappa", r"\varkappa"), "κϰ", "ext"),
    ("lambda", r"\lambda", "λ", "core"), ("mu", r"\mu", "μµ", "core"), ("nu", r"\nu", "ν", "core"),
    ("xi", r"\xi", "ξ", "core"), ("pi", r"\pi", "π", "core"), ("rho", (r"\rho", r"\varrho"), "ρϱ", "core"),
    ("sigma", r"\sigma", "σ", "core"), ("tau", r"\tau", "τ", "core"),
    ("phi", (r"\varphi", r"\phi"), "φϕ", "core"), ("chi", r"\chi", "χ", "core"),
    ("psi", r"\psi", "ψ", "core"), ("omega", r"\omega", "ω", "core"),
]:
    _add(label, latex, "greek_lower", f"Greek {label}", unicode=uni, tier=tier)
for label, uni in [("Gamma", "Γ"), ("Delta", "Δ∆"), ("Theta", "Θ"), ("Lambda", "Λ"), ("Sigma", "Σ"),
                   ("Pi", "Π"), ("Phi", "Φ"), ("Psi", "Ψ"), ("Omega", "ΩΩ")]:
    _add(label, "\\" + label, "greek_upper", f"Greek capital {label}", unicode=uni)

# ---- arithmetic --------------------------------------------------------------------------
_add("plus", "+", "binop", "plus", "bin", "+")
_add("minus", "-", "binop", "minus", "bin", "−–")
_add("pm", r"\pm", "binop", "plus-minus", "bin", "±")
_add("mp", r"\mp", "binop", "minus-plus", "bin", "∓", tier="ext")
_add("cdot", r"\cdot", "binop", "multiplication dot", "bin", "·⋅")
_add("times", r"\times", "binop", "multiplication cross", "bin", "×")
_add("slash", "/", "binop", "slash", "ord", "/")
_add("div", r"\div", "binop", "division sign", "bin", "÷", tier="ext")
_add("colon", ":", "punct", "colon (also ratio)", "punct", ":")

# ---- relations ---------------------------------------------------------------------------
_add("eq", "=", "rel", "equals", "rel", "=")
_add("ne", (r"\ne", r"\neq"), "rel", "not equal", "rel", "≠")
_add("approx", r"\approx", "rel", "approximately equal", "rel", "≈")
_add("equiv", r"\equiv", "rel", "identically equal", "rel", "≡")
_add("sim", r"\sim", "rel", "tilde relation (distributed as, equivalent)", "rel", "∼~")
_add("lt", "<", "rel", "less than", "rel", "<")
_add("gt", ">", "rel", "greater than", "rel", ">")
_add("le", (r"\le", r"\leq", r"\leqslant"), "rel", "less or equal", "rel", "≤⩽")
_add("ge", (r"\ge", r"\geq", r"\geqslant"), "rel", "greater or equal", "rel", "≥⩾")
_add("ll", r"\ll", "rel", "much less", "rel", "≪", tier="ext")
_add("gg", r"\gg", "rel", "much greater", "rel", "≫", tier="ext")
_add("propto", r"\propto", "rel", "proportional to", "rel", "∝", tier="ext")
_add("perp", r"\perp", "rel", "perpendicular", "rel", "⊥", tier="ext")
_add("parallel", r"\parallel", "rel", "parallel", "rel", "∥", tier="ext")

# ---- arrows ------------------------------------------------------------------------------
_add("to", (r"\to", r"\rightarrow"), "arrow", "arrow (tends to)", "rel", "→")
_add("Rightarrow", (r"\Rightarrow", r"\implies"), "arrow", "implies", "rel", "⇒")
_add("Leftrightarrow", (r"\Leftrightarrow", r"\iff"), "arrow", "equivalent", "rel", "⇔")
_add("nearrow", r"\nearrow", "arrow", "increases", "rel", "↗", tier="ext")
_add("searrow", r"\searrow", "arrow", "decreases", "rel", "↘", tier="ext")

# ---- sets and logic ----------------------------------------------------------------------
_add("in", r"\in", "set", "belongs to", "rel", "∈")
_add("notin", r"\notin", "set", "does not belong to", "rel", "∉")
_add("subset", r"\subset", "set", "subset", "rel", "⊂")
_add("subseteq", r"\subseteq", "set", "subset or equal", "rel", "⊆")
_add("supset", r"\supset", "set", "superset", "rel", "⊃", tier="ext")
_add("cup", r"\cup", "set", "union", "bin", "∪")
_add("cap", r"\cap", "set", "intersection", "bin", "∩")
_add("setminus", (r"\setminus", r"\backslash"), "set", "set difference", "bin", "∖\\")
_add("emptyset", (r"\varnothing", r"\emptyset"), "set", "empty set", "ord", "∅")
_add("forall", r"\forall", "set", "for all", "ord", "∀")
_add("exists", r"\exists", "set", "exists", "ord", "∃")

# ---- other signs -------------------------------------------------------------------------
_add("infty", r"\infty", "misc", "infinity", "ord", "∞")
_add("partial", r"\partial", "misc", "partial derivative d", "ord", "∂")
_add("nabla", r"\nabla", "misc", "nabla", "ord", "∇", tier="ext")
_add("prime", "'", "misc", "prime (derivative stroke)", "ord", "′’")
_add("degree", (r"^\circ", r"\degree"), "misc", "degree sign", "ord", "°")
_add("percent", r"\%", "misc", "percent", "ord", "%")
_add("excl", "!", "punct", "exclamation mark / factorial", "ord", "!")
_add("angle", r"\angle", "misc", "angle", "ord", "∠", tier="ext")
_add("ldots", (r"\ldots", r"\dots"), "misc", "dots on the line", "ord", "…")
_add("cdots", r"\cdots", "misc", "dots at mid height", "ord", "⋯", tier="ext")
_add("numero", r"\No", "misc", "number sign №", "ord", "№")

# ---- punctuation -------------------------------------------------------------------------
_add("comma", ",", "punct", "comma (also decimal comma, typed {,})", "punct", ",")
_add("period", ".", "punct", "full stop", "punct", ".")
_add("semicolon", ";", "punct", "semicolon", "punct", ";")
_add("question", "?", "punct", "question mark", "punct", "?", tier="ext")
_add("dash", r"\text{---}", "punct", "long dash", "punct", "—")
_add("hyphen", r"\text{-}", "punct", "hyphen inside a word", "punct", "‐-", tier="ext")
_add("laquo", r"\text{«}", "punct", "opening quote", "open", "«", tier="ext")
_add("raquo", r"\text{»}", "punct", "closing quote", "close", "»", tier="ext")
_add("apostrophe", r"\text{'}", "punct", "apostrophe inside a word", "ord", "'ʼ’")

# ---- brackets ----------------------------------------------------------------------------
_add("lparen", "(", "delim", "opening parenthesis", "open", "(")
_add("rparen", ")", "delim", "closing parenthesis", "close", ")")
_add("lbrack", "[", "delim", "opening square bracket", "open", "[")
_add("rbrack", "]", "delim", "closing square bracket", "close", "]")
_add("lbrace", r"\{", "delim", "opening brace", "open", "{")
_add("rbrace", r"\}", "delim", "closing brace", "close", "}")
_add("vert", ("|", r"\mid", r"\vert"), "delim", "vertical bar (given, modulus, evaluated at)", "ord", "|∣")
_add("dvert", (r"\|", r"\Vert"), "delim", "double bar (norm)", "ord", "‖", tier="ext")

# ---- large operators ---------------------------------------------------------------------
_add("int", r"\int", "bigop", "integral", "op", "∫")
_add("iint", r"\iint", "bigop", "double integral", "op", "∬")
_add("iiint", r"\iiint", "bigop", "triple integral", "op", "∭", tier="ext")
_add("oint", r"\oint", "bigop", "contour integral", "op", "∮", tier="ext")
_add("sum", r"\sum", "bigop", "sum", "op", "∑")
_add("prod", r"\prod", "bigop", "product", "op", "∏")
_add("bigcup", r"\bigcup", "bigop", "union over a family", "op", "⋃", tier="ext")
_add("bigcap", r"\bigcap", "bigop", "intersection over a family", "op", "⋂", tier="ext")

# ---- strokes that are drawn to fit (never typed directly; produced by constructs) ---------
_add("fracbar", r"\frac", "stroke", "fraction bar", tier="core")
_add("radical", r"\sqrt", "stroke", "root sign with its roof", tier="core")
_add("overline", (r"\overline", r"\bar"), "stroke", "bar over a letter or expression", tier="core")
_add("hat", (r"\hat", r"\widehat"), "stroke", "hat over a letter", tier="core")
_add("tilde", (r"\tilde", r"\widetilde"), "stroke", "tilde over a letter", tier="core")
_add("vec", (r"\vec", r"\overrightarrow"), "stroke", "arrow over a letter", tier="ext")
_add("underline", r"\underline", "stroke", "underline", tier="core")
_add("casesbrace", r"\begin{cases}", "stroke", "tall left brace of a system / piecewise definition", tier="core")
_add("evalbar", r"\right|", "stroke", "tall evaluation bar", tier="core")
_add("tablerule", r"\begin{table}", "stroke", "hand-drawn table lines", tier="core")

# ---- function names: written as one unit, assembled from letters when no unit exists -------
FUNCTIONS: dict[str, tuple[str, str]] = {
    # command -> (text that is written, tier)
    r"\sin": ("sin", "core"), r"\cos": ("cos", "core"), r"\tg": ("tg", "core"), r"\ctg": ("ctg", "core"),
    r"\arcsin": ("arcsin", "core"), r"\arccos": ("arccos", "core"), r"\arctg": ("arctg", "core"),
    r"\arcctg": ("arcctg", "core"), r"\ln": ("ln", "core"), r"\lg": ("lg", "core"), r"\log": ("log", "core"),
    r"\exp": ("exp", "core"), r"\cov": ("cov", "core"),
    r"\sh": ("sh", "ext"), r"\ch": ("ch", "ext"), r"\th": ("th", "ext"), r"\cth": ("cth", "ext"),
    r"\sgn": ("sgn", "ext"), r"\grad": ("grad", "ext"), r"\rot": ("rot", "ext"),
    # English spellings are legal input and are written as typed (check warns about them)
    r"\tan": ("tan", "ext"), r"\cot": ("cot", "ext"), r"\arctan": ("arctan", "ext"),
    r"\arccot": ("arccot", "ext"), r"\sinh": ("sinh", "ext"), r"\cosh": ("cosh", "ext"),
}
# operators whose limits are written underneath
LIMIT_OPERATORS: dict[str, tuple[str, str]] = {
    r"\lim": ("lim", "core"), r"\max": ("max", "core"), r"\min": ("min", "core"),
    r"\sup": ("sup", "ext"), r"\inf": ("inf", "ext"),
}
for _cmd, (_txt, _tier) in {**FUNCTIONS, **LIMIT_OPERATORS}.items():
    _add("fn:" + _txt, _cmd, "func", f"“{_txt}”", "op", tier=_tier)
_add("fn:const", r"\const", "func", "“const”", "ord")

# ---- Ukrainian letters ---------------------------------------------------------------------
CYR_LOWER = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
CYR_UPPER = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
for ch in CYR_LOWER:
    _add(ch, ch, "cyr_lower", f"Ukrainian {ch}", tier="ext" if ch == "ґ" else "core")
for ch in CYR_UPPER:
    _add(ch, ch, "cyr_upper", f"Ukrainian capital {ch}", tier="ext" if ch in "ҐИЇЬ" else "core")

SYMBOLS: tuple[Symbol, ...] = tuple(_S)
BY_LABEL: dict[str, Symbol] = {s.label: s for s in SYMBOLS}
assert len(BY_LABEL) == len(SYMBOLS), "duplicate label in the symbol table"

# spelling -> label for math mode (commands and single characters)
MATH_INPUT: dict[str, str] = {}
for _s in SYMBOLS:
    if _s.cat in ("stroke", "cyr_lower", "cyr_upper"):
        continue
    for _sp in _s.latex:
        if _sp.startswith(r"\text") or _sp == r"^\circ":
            continue
        MATH_INPUT.setdefault(_sp, _s.label)
    for _ch in _s.unicode:
        MATH_INPUT.setdefault(_ch, _s.label)

# character -> label for text mode
TEXT_INPUT: dict[str, str] = {}
for _s in SYMBOLS:
    if _s.cat in ("cyr_lower", "cyr_upper", "digit", "latin_lower", "latin_upper"):
        TEXT_INPUT[_s.label] = _s.label
for _ch, _lab in {",": "comma", ".": "period", ";": "semicolon", ":": "colon", "!": "excl", "?": "question",
                  "—": "dash", "–": "dash", "-": "hyphen", "«": "laquo", "»": "raquo", "(": "lparen",
                  ")": "rparen", "[": "lbrack", "]": "rbrack", "'": "apostrophe", "ʼ": "apostrophe",
                  "’": "apostrophe", "№": "numero", "%": "percent", "=": "eq", "+": "plus", "/": "slash",
                  "…": "ldots"}.items():
    TEXT_INPUT[_ch] = _lab

LETTERS = set(CYR_LOWER + CYR_UPPER + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def describe(label: str) -> str:
    s = BY_LABEL.get(label)
    return s.name if s else label
