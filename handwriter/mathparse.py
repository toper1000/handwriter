"""Parser for the math subset of the input format (strict LaTeX subset -> tree).

The tree is deliberately close to how formulas are *written by hand*, not to how TeX
typesets them: brackets always grow with their content, a fraction is a bar with two
rows, an integral carries its limits, an evaluation bar carries its limits.

Anything outside the subset raises :class:`ParseError` with the position in the source;
nothing is ever skipped or approximated silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .symbols import BY_LABEL, CYR_LOWER, CYR_UPPER, FUNCTIONS, LIMIT_OPERATORS, MATH_INPUT


class ParseError(ValueError):
    def __init__(self, message: str, pos: int = 0):
        super().__init__(message)
        self.message = message
        self.pos = pos


# --------------------------------------------------------------------------------------
# tree
# --------------------------------------------------------------------------------------

@dataclass
class Node:
    pos: int = field(default=0, kw_only=True)


@dataclass
class Sym(Node):
    label: str
    decimal: bool = False  # a comma typed as {,}: decimal comma, written tight
    tall: bool = False  # \Big| and friends: drawn tall


@dataclass
class Fn(Node):
    name: str  # the text that is written: "sin", "lim", ...


@dataclass
class Text(Node):
    text: str  # words inside a formula (\text{...})


@dataclass
class Space(Node):
    kind: str  # thin | med | quad | qquad | neg


@dataclass
class Row(Node):
    items: list[Node]


@dataclass
class Script(Node):
    base: Node | None
    sub: Row | None = None
    sup: Row | None = None
    primes: int = 0
    prime_pos: list[int] = field(default_factory=list)  # source position of every prime stroke


@dataclass
class Frac(Node):
    num: Row
    den: Row


@dataclass
class Binom(Node):
    top: Row
    bottom: Row


@dataclass
class Sqrt(Node):
    body: Row
    index: Row | None = None


@dataclass
class BigOp(Node):
    label: str  # int, iint, sum, prod, ... or fn:lim / fn:max / fn:min
    sub: Row | None = None
    sup: Row | None = None


@dataclass
class Delim(Node):
    left: str | None  # glyph label or None (\left.)
    right: str | None
    body: Row
    explicit: bool = False  # written with \left ... \right
    lpos: int = 0  # source position of the opening bracket character
    rpos: int = 0  # ... and of the closing one


@dataclass
class Accent(Node):
    kind: str  # overline | hat | tilde | vec | underline
    body: Row


@dataclass
class Cases(Node):
    rows: list[list[Row]]  # each row: 1 or 2 cells (value, condition)


# --------------------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------------------

_TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|\s+|.", re.S)

_SPACES = {r"\,": "thin", r"\:": "med", r"\;": "med", r"\ ": "med", r"\!": "neg", r"\quad": "quad",
           r"\qquad": "qquad", "~": "med"}
_IGNORED = {r"\displaystyle", r"\textstyle", r"\limits", r"\nolimits", r"\nonumber", r"\mathstrut"}
_SIZERS = {r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\Bigl", r"\biggl", r"\Biggl", r"\bigr", r"\Bigr",
           r"\biggr", r"\Biggr", r"\bigm", r"\Bigm", r"\biggm", r"\Biggm"}
_FRACS = {r"\frac", r"\dfrac", r"\tfrac"}
_ACCENTS = {r"\overline": "overline", r"\bar": "overline", r"\hat": "hat", r"\widehat": "hat",
            r"\tilde": "tilde", r"\widetilde": "tilde", r"\vec": "vec", r"\overrightarrow": "vec",
            r"\underline": "underline"}
_BIGOPS = {r"\int": "int", r"\iint": "iint", r"\iiint": "iiint", r"\oint": "oint", r"\sum": "sum",
           r"\prod": "prod", r"\bigcup": "bigcup", r"\bigcap": "bigcap"}
_UPRIGHT = {r"\mathrm", r"\operatorname", r"\mathit", r"\mathbf", r"\boldsymbol", r"\rm"}
_OPEN = {"(": "lparen", "[": "lbrack", r"\{": "lbrace", r"\lbrace": "lbrace", r"\lbrack": "lbrack"}
_CLOSE = {")": "rparen", "]": "rbrack", r"\}": "rbrace", r"\rbrace": "rbrace", r"\rbrack": "rbrack"}
_DELIMS = {**_OPEN, **_CLOSE, "|": "vert", r"\vert": "vert", r"\mid": "vert", r"\|": "dvert",
           r"\Vert": "dvert", ".": None, "/": "slash"}
_FN_TEXT = {txt: cmd for cmd, (txt, _) in {**FUNCTIONS, **LIMIT_OPERATORS}.items()}
_CYR = set(CYR_LOWER + CYR_UPPER)


@dataclass
class _Tok:
    text: str
    pos: int


def _tokenize(src: str) -> list[_Tok]:
    out = []
    for m in _TOKEN.finditer(src):
        t = m.group(0)
        if t.isspace():
            continue
        out.append(_Tok(t, m.start()))
    return out


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------

class _Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = _tokenize(src)
        self.i = 0
        self.warnings: list[tuple[str, int]] = []

    # -- helpers --
    def peek(self) -> str | None:
        return self.toks[self.i].text if self.i < len(self.toks) else None

    def pos(self) -> int:
        return self.toks[self.i].pos if self.i < len(self.toks) else len(self.src)

    def next(self) -> _Tok:
        if self.i >= len(self.toks):
            raise ParseError("unexpected end of formula", len(self.src))
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, text: str) -> _Tok:
        t = self.next()
        if t.text != text:
            raise ParseError(f"expected {text!r} but found {t.text!r}", t.pos)
        return t

    # -- grammar --
    def row(self, stops: tuple[str, ...]) -> Row:
        start = self.pos()
        items: list[Node] = []
        while True:
            t = self.peek()
            if t is None or t in stops:
                break
            if t in _CLOSE and not any(s in _CLOSE for s in stops):
                # a closing bracket with no opening one in this row, e.g. the label "1)"
                tok = self.next()
                self.warnings.append((f"unmatched {tok.text!r}", tok.pos))
                items.append(self.scripts(Sym(_CLOSE[tok.text], pos=tok.pos)))
                continue
            atom = self.atom()
            if atom is None:
                continue
            items.append(self.scripts(atom))
        return Row(items, pos=start)

    def arg(self) -> Row:
        """A mandatory argument: a braced group or a single token."""
        t = self.peek()
        if t is None:
            raise ParseError("missing argument", self.pos())
        if t == "{":
            tok = self.next()
            r = self.row(("}",))
            self.expect("}")
            r.pos = tok.pos
            return r
        p = self.pos()
        a = self.atom()
        if a is None:
            raise ParseError("missing argument", p)
        return Row([a], pos=p)

    def scripts(self, base: Node) -> Node:
        sub = sup = None
        primes = 0
        prime_pos: list[int] = []
        p = base.pos
        while True:
            t = self.peek()
            if t == "'":
                prime_pos.append(self.next().pos)
                primes += 1
            elif t == "^":
                tok = self.next()
                if sup is not None:
                    raise ParseError("double superscript", tok.pos)
                if self.peek() == r"\circ":
                    c = self.next()
                    sup = Row([Sym("degree", pos=c.pos)], pos=c.pos)
                else:
                    sup = self.arg()
            elif t == "_":
                tok = self.next()
                if sub is not None:
                    raise ParseError("double subscript", tok.pos)
                sub = self.arg()
            else:
                break
        if sub is None and sup is None and primes == 0:
            return base
        if isinstance(base, BigOp) and primes == 0:
            base.sub, base.sup = sub, sup
            return base
        return Script(base, sub, sup, primes, prime_pos, pos=p)

    def delimiter(self) -> tuple[str | None, int]:
        tok = self.next()
        if tok.text not in _DELIMS:
            raise ParseError(f"{tok.text!r} cannot be used as a bracket here", tok.pos)
        return _DELIMS[tok.text], tok.pos

    def raw_group(self) -> tuple[str, int]:
        """Contents of {...} taken literally (for \\text and friends)."""
        tok = self.expect("{")
        depth, j = 1, tok.pos + 1
        while j < len(self.src):
            c = self.src[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        else:
            raise ParseError("unclosed {", tok.pos)
        text = self.src[tok.pos + 1: j]
        while self.i < len(self.toks) and self.toks[self.i].pos <= j:
            self.i += 1
        return text, tok.pos

    def atom(self) -> Node | None:
        tok = self.next()
        t, p = tok.text, tok.pos
        if t == "{":
            r = self.row(("}",))
            self.expect("}")
            if len(r.items) == 1 and isinstance(r.items[0], Sym) and r.items[0].label == "comma":
                return Sym("comma", decimal=True, pos=r.items[0].pos)
            if len(r.items) == 1:
                return r.items[0]
            r.pos = p
            return r
        if t == "}":
            raise ParseError("unexpected }", p)
        if t in ("^", "_"):
            self.i -= 1
            return self.scripts_on_empty(p)
        if t == "&":
            raise ParseError("& is only allowed inside cases", p)
        if t == r"\\":
            raise ParseError(r"a line break (\\) is not allowed inside a formula; break lines at block level", p)
        if t in _SPACES:
            return Space(_SPACES[t], pos=p)
        if t in _IGNORED:
            return None
        if t in _FRACS:
            return Frac(self.arg(), self.arg(), pos=p)
        if t == r"\binom":
            return Binom(self.arg(), self.arg(), pos=p)
        if t == r"\sqrt":
            index = None
            if self.peek() == "[":
                self.next()
                index = self.row(("]",))
                self.expect("]")
            return Sqrt(self.arg(), index, pos=p)
        if t in _ACCENTS:
            return Accent(_ACCENTS[t], self.arg(), pos=p)
        if t in _BIGOPS:
            return BigOp(_BIGOPS[t], pos=p)
        if t in LIMIT_OPERATORS:
            return BigOp("fn:" + LIMIT_OPERATORS[t][0], pos=p)
        if t in FUNCTIONS:
            return Fn(FUNCTIONS[t][0], pos=p)
        if t == r"\const":
            return Fn("const", pos=p)
        if t in (r"\text", r"\textrm", r"\mbox"):
            text, _ = self.raw_group()
            return Text(text, pos=p)
        if t in _UPRIGHT:
            text, gp = self.raw_group()
            text = text.strip()
            if text in _FN_TEXT:
                cmd = _FN_TEXT[text]
                return BigOp("fn:" + text, pos=p) if cmd in LIMIT_OPERATORS else Fn(text, pos=p)
            if text == "const":
                return Fn("const", pos=p)
            sub = _Parser(text)
            r = sub.row(())
            for n in _walk_nodes(r):
                n.pos += gp + 1
                if isinstance(n, Delim):
                    n.lpos += gp + 1
                    n.rpos += gp + 1
                if isinstance(n, Script):
                    n.prime_pos = [q + gp + 1 for q in n.prime_pos]
            self.warnings += [(m, q + gp + 1) for m, q in sub.warnings]
            return r if len(r.items) != 1 else r.items[0]
        if t == r"\left":
            left, lp = self.delimiter()
            body = self.row((r"\right",))
            self.expect(r"\right")
            right, rp = self.delimiter()
            return Delim(left, right, body, explicit=True, lpos=lp, rpos=rp, pos=p)
        if t == r"\right":
            raise ParseError(r"\right without \left", p)
        if t in _SIZERS:
            label, dp = self.delimiter()
            if label is None:
                return None
            return Sym(label, tall=True, pos=dp)
        if t == r"\begin":
            env, _ = self.raw_group()
            if env != "cases":
                raise ParseError(f"environment {env!r} is not supported inside a formula", p)
            return self.cases(p)
        if t == r"\end":
            raise ParseError(r"\end without \begin", p)
        if t in _OPEN:
            body = self.row(tuple(_CLOSE))
            if self.peek() is None:
                self.warnings.append((f"unmatched {t!r}", p))
                return Row([Sym(_OPEN[t], pos=p), *body.items], pos=p)
            close = self.next()
            return Delim(_OPEN[t], _CLOSE[close.text], body, lpos=p, rpos=close.pos, pos=p)
        if t in MATH_INPUT:
            return Sym(MATH_INPUT[t], pos=p)
        if t in _CYR:
            # a Ukrainian word typed inside a formula without \text{}
            j = self.i
            word = t
            while j < len(self.toks) and self.toks[j].text in _CYR and self.toks[j].pos == p + len(word):
                word += self.toks[j].text
                j += 1
            self.i = j
            self.warnings.append((f"word {word!r} inside a formula: wrap it in \\text{{...}}", p))
            return Text(word, pos=p)
        if t.startswith("\\"):
            raise ParseError(f"unsupported command {t}", p)
        raise ParseError(f"unknown symbol {t!r}", p)

    def scripts_on_empty(self, p: int) -> Node:
        s = self.scripts(Row([], pos=p))
        if isinstance(s, Script):
            s.base = None
        return s

    def cases(self, p: int) -> Cases:
        rows: list[list[Row]] = []
        cells: list[Row] = []
        while True:
            cells.append(self.row(("&", r"\\", r"\end")))
            tok = self.next()
            if tok.text == "&":
                continue
            rows.append(cells)
            cells = []
            if tok.text == r"\end":
                env, _ = self.raw_group()
                if env != "cases":
                    raise ParseError(f"\\end{{{env}}} does not match \\begin{{cases}}", tok.pos)
                break
        rows = [r for r in rows if any(c.items for c in r)]
        if not rows:
            raise ParseError("empty cases", p)
        for r in rows:
            if len(r) > 2:
                raise ParseError("a cases row has at most two cells: value & condition", r[2].pos)
        return Cases(rows, pos=p)


def _walk_nodes(n: Node):
    yield n
    for child in children(n):
        yield from _walk_nodes(child)


def children(n: Node) -> list[Node]:
    if isinstance(n, Row):
        return list(n.items)
    if isinstance(n, Script):
        return [c for c in (n.base, n.sub, n.sup) if c is not None]
    if isinstance(n, Frac):
        return [n.num, n.den]
    if isinstance(n, Binom):
        return [n.top, n.bottom]
    if isinstance(n, Sqrt):
        return [c for c in (n.index, n.body) if c is not None]
    if isinstance(n, BigOp):
        return [c for c in (n.sub, n.sup) if c is not None]
    if isinstance(n, (Delim, Accent)):
        return [n.body]
    if isinstance(n, Cases):
        return [c for r in n.rows for c in r]
    return []


def parse_math(src: str) -> tuple[Row, list[tuple[str, int]]]:
    """Parse a formula. Returns (tree, warnings); raises ParseError on anything unsupported."""
    p = _Parser(src)
    tree = p.row(())
    if p.peek() is not None:
        tok = p.next()
        raise ParseError(f"unexpected {tok.text!r}", tok.pos)
    return tree, p.warnings


# --------------------------------------------------------------------------------------
# what has to be written: glyph requirements of a tree
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Need:
    """One thing the pen has to draw."""

    label: str  # glyph label, "fn:sin", or "word:<text>"
    level: int  # 0 = main line size, 1+ = index/exponent/limit size
    tall: bool = False  # drawn taller than one row (bracket around a fraction, etc.)


def _is_tall(n: Node) -> bool:
    """Does this content rise above/below an ordinary one-row line?"""
    return any(isinstance(x, (Frac, Binom, Cases, BigOp)) and not (isinstance(x, BigOp) and x.label.startswith("fn:"))
               or (isinstance(x, Sqrt) and any(isinstance(y, Frac) for y in _walk_nodes(x.body)))
               for x in _walk_nodes(n))


def needs(n: Node, level: int = 0) -> list[Need]:
    """Flatten a tree into the list of glyphs and strokes needed to write it."""
    out: list[Need] = []
    if isinstance(n, Sym):
        out.append(Need(n.label, level, n.tall))
    elif isinstance(n, Fn):
        out.append(Need("fn:" + n.name, level))
    elif isinstance(n, Text):
        for w in re.findall(r"[^\W\d_]+(?:['ʼ’\-][^\W\d_]+)*", n.text):
            out.append(Need("word:" + w, level))
    elif isinstance(n, Row):
        for c in n.items:
            out += needs(c, level)
    elif isinstance(n, Script):
        if n.base is not None:
            out += needs(n.base, level)
        out += [Need("prime", level)] * n.primes
        for s in (n.sub, n.sup):
            if s is not None:
                out += needs(s, level + 1)
    elif isinstance(n, Frac):
        out.append(Need("fracbar", level))
        out += needs(n.num, level) + needs(n.den, level)
    elif isinstance(n, Binom):
        out += [Need("lparen", level, True), Need("rparen", level, True)]
        out += needs(n.top, level) + needs(n.bottom, level)
    elif isinstance(n, Sqrt):
        out.append(Need("radical", level, _is_tall(n.body)))
        if n.index is not None:
            out += needs(n.index, level + 1)
        out += needs(n.body, level)
    elif isinstance(n, BigOp):
        out.append(Need(n.label, level))
        for s in (n.sub, n.sup):
            if s is not None:
                out += needs(s, level + 1)
    elif isinstance(n, Delim):
        tall = _is_tall(n.body)
        if n.left:
            out.append(Need(n.left, level, tall))
        out += needs(n.body, level)
        if n.right:
            out.append(Need("evalbar" if (n.right == "vert" and n.left is None) else n.right, level, tall))
    elif isinstance(n, Accent):
        out.append(Need(n.kind, level))
        out += needs(n.body, level)
    elif isinstance(n, Cases):
        out.append(Need("casesbrace", level, True))
        for r in n.rows:
            for c in r:
                out += needs(c, level)
    elif isinstance(n, Space):
        pass
    else:  # pragma: no cover
        raise TypeError(type(n))
    return out


def check_labels(ns: list[Need]) -> list[str]:
    """Labels that are not in the symbol table (should never happen for parsed input)."""
    return sorted({x.label for x in ns if not x.label.startswith("word:") and x.label not in BY_LABEL})
