"""The ``[graph]`` block: what a drawing shows, said in the solution text.

    [graph]
    x: -1 .. 3                         the stretch of the x axis that is drawn (and of y)
    y: -1 .. 3
    unit: 2                            cells per unit (optional; ``unit: 2 x 1`` for x and y apart)
    curve: y = 1 - x  $y = 1 - x$      a curve by its equation; the label in $...$ is optional
    curve: y = 2/(9x) if x > 0         only where the conditions hold
    curve: x^2 + y^2 = 4 dashed        any equation in x and y
    segment: (0; 1) (1; 0)             a straight stroke between two points (``dashed`` allowed)
    hatch: x + y >= 1, x*y <= 2/9      the region where all conditions hold is hatched
    point: (1/3; 2/3) $A$              a dot with an optional label
    mark x: 1/3; 2/3; 1                ticks with numbers on an axis (``1/2 $a$``: own label)
    mark y: 1
    label: (2; 0,5) $D$                something written at a place
    [end]

Expressions are plain calculator notation: ``+ - * / ^``, brackets, ``|x|``, numbers with a decimal
point or comma, ``pi`` and ``e``, the functions of ``FUNCS``; ``2x``, ``9x(1 - x)``, ``xy`` multiply.
Nothing is evaluated by Python itself: the text is parsed into a small tree and that is computed
with numpy.  Everything that cannot be drawn is an error with the number of its line.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import mathparse as mp
from .mathparse import ParseError


class GraphError(Exception):
    def __init__(self, message: str, col: int = 0):
        super().__init__(message)
        self.message = message
        self.col = col


def _ctg(v):
    return 1.0 / np.tan(v)


FUNCS = {"sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tg": np.tan, "tan": np.tan, "ctg": _ctg, "cot": _ctg,
         "ln": np.log, "lg": np.log10, "exp": np.exp, "abs": np.abs, "arcsin": np.arcsin, "arccos": np.arccos,
         "arctg": np.arctan, "arctan": np.arctan}
CONSTS = {"pi": math.pi, "e": math.e}
RELS = ("<=", ">=", "<", ">", "=")

_TOKEN = re.compile(r"\s*(?:(\d+(?:[.,]\d+)?)|([A-Za-z]+)|(<=|>=|[-+*/^()|<>=]))")
_SUBST = {"−": "-", "–": "-", "·": "*", "×": "*", "≤": "<=", "≥": ">=", "²": "^2", "³": "^3", "π": "pi"}


def _tokens(src: str) -> list[tuple[str, str, int]]:
    for a, b in _SUBST.items():
        src = src.replace(a, b)
    out, i = [], 0
    while i < len(src):
        if src[i].isspace():
            i += 1
            continue
        m = _TOKEN.match(src, i)
        if not m:
            raise GraphError(f"cannot read {src[i:i + 8]!r} in an expression", i)
        if m.group(1):
            out.append(("num", m.group(1), m.start(1)))
        elif m.group(2):
            out.extend(_names(m.group(2), m.start(2)))
        else:
            out.append(("op", m.group(3), m.start(3)))
        i = m.end()
    return out


def _names(word: str, pos: int) -> list[tuple[str, str, int]]:
    """``xy`` is x times y, ``pix`` is pi times x; a function name stays whole."""
    known = sorted(list(FUNCS) + list(CONSTS) + ["x", "y"], key=len, reverse=True)
    out, i = [], 0
    while i < len(word):
        for k in known:
            if word.startswith(k, i):
                out.append(("name", k, pos + i))
                i += len(k)
                break
        else:
            raise GraphError(f"unknown name {word!r} (known: x, y, pi, e, {', '.join(sorted(FUNCS))})", pos)
    return out


class _Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = _tokens(src)
        self.i = 0

    def peek(self) -> tuple[str, str, int] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> tuple[str, str, int]:
        t = self.peek()
        if t is None:
            raise GraphError("the expression ends too early", len(self.src))
        self.i += 1
        return t

    def is_op(self, *ops: str) -> bool:
        t = self.peek()
        return t is not None and t[0] == "op" and t[1] in ops

    def expr(self, in_abs: bool = False):
        a = self.term(in_abs)
        while self.is_op("+", "-"):
            op = self.take()[1]
            a = ("add" if op == "+" else "sub", a, self.term(in_abs))
        return a

    def term(self, in_abs: bool):
        a = self.unary(in_abs)
        while True:
            t = self.peek()
            if t is None:
                return a
            if t[0] == "op" and t[1] in ("*", "/"):
                self.take()
                a = ("mul" if t[1] == "*" else "div", a, self.unary(in_abs))
            elif t[0] in ("num", "name") or (t[0] == "op" and (t[1] == "(" or (t[1] == "|" and not in_abs))):
                a = ("mul", a, self.power(in_abs))  # 2x, 9x(1 - x), 2|x|
            else:
                return a

    def unary(self, in_abs: bool):
        if self.is_op("-"):
            self.take()
            return ("neg", self.unary(in_abs))
        if self.is_op("+"):
            self.take()
            return self.unary(in_abs)
        return self.power(in_abs)

    def power(self, in_abs: bool):
        a = self.atom(in_abs)
        if self.is_op("^"):
            self.take()
            return ("pow", a, self.unary(in_abs))
        return a

    def atom(self, in_abs: bool):
        kind, val, pos = self.take()
        if kind == "num":
            return ("num", float(val.replace(",", ".")), val)
        if kind == "name":
            if val in FUNCS:
                if not self.is_op("("):
                    raise GraphError(f"write the argument of {val} in brackets: {val}(x)", pos)
                self.take()
                a = self.expr()
                self.close(")", pos)
                return ("fn", val, a)
            return ("const", val) if val in CONSTS else ("var", val)
        if val == "(":
            a = self.expr()
            self.close(")", pos)
            return a
        if val == "|" and not in_abs:
            a = self.expr(True)
            self.close("|", pos)
            return ("fn", "abs", a)
        raise GraphError(f"unexpected {val!r}", pos)

    def close(self, what: str, pos: int) -> None:
        if not self.is_op(what):
            raise GraphError(f"bracket opened here is not closed with {what!r}", pos)
        self.take()


def parse_expr(src: str):
    p = _Parser(src)
    a = p.expr()
    if p.peek() is not None:
        raise GraphError(f"unexpected {p.peek()[1]!r}", p.peek()[2])
    return a


def parse_relation(src: str) -> list[tuple[str, tuple, tuple]]:
    """``0 <= x <= 1`` -> [("<=", 0, x), ("<=", x, 1)];  ``y = 2x`` -> [("=", y, 2x)]."""
    p = _Parser(src)
    parts = [p.expr()]
    ops = []
    while p.is_op(*RELS):
        ops.append(p.take()[1])
        parts.append(p.expr())
    if p.peek() is not None:
        raise GraphError(f"unexpected {p.peek()[1]!r}", p.peek()[2])
    if not ops:
        raise GraphError("an equation or an inequality is expected here (=, <, <=, >, >=)")
    return [(op, parts[k], parts[k + 1]) for k, op in enumerate(ops)]


def evaluate(a, x=0.0, y=0.0):
    with np.errstate(all="ignore"):
        return _ev(a, x, y)


def _ev(a, x, y):
    k = a[0]
    if k == "num":
        return a[1]
    if k == "var":
        return x if a[1] == "x" else y
    if k == "const":
        return CONSTS[a[1]]
    if k == "neg":
        return -_ev(a[1], x, y)
    if k == "fn":
        return FUNCS[a[1]](np.asarray(_ev(a[2], x, y), float))
    l, r = _ev(a[1], x, y), _ev(a[2], x, y)
    if k == "add":
        return l + r
    if k == "sub":
        return l - r
    if k == "mul":
        return l * r
    if k == "div":
        return np.asarray(l, float) / np.asarray(r, float)
    if k == "pow":
        return np.power(np.asarray(l, float), r)
    raise GraphError(f"cannot compute {k}")


def uses(a, name: str) -> bool:
    if a[0] == "var":
        return a[1] == name
    return any(uses(c, name) for c in a[1:] if isinstance(c, tuple))


def constant(src: str) -> float:
    a = parse_expr(src)
    if uses(a, "x") or uses(a, "y"):
        raise GraphError("a number is expected here, not an expression in x or y")
    v = float(evaluate(a))
    if not math.isfinite(v):
        raise GraphError(f"{src.strip()!r} is not a number")
    return v


def to_tex(a) -> str:
    """The expression as it is written by hand (labels of the marks on the axes)."""
    k = a[0]
    if k == "num":
        return a[2].replace(".", ",").replace(",", "{,}") if ("." in a[2] or "," in a[2]) else a[2]
    if k == "var":
        return a[1]
    if k == "const":
        return r"\pi" if a[1] == "pi" else "e"
    if k == "neg":
        return "-" + to_tex(a[1])
    if k == "fn":
        return r"\sqrt{%s}" % to_tex(a[2]) if a[1] == "sqrt" else r"\%s(%s)" % (a[1], to_tex(a[2]))
    l, r = to_tex(a[1]), to_tex(a[2])
    if k == "add":
        return f"{l} + {r}"
    if k == "sub":
        return f"{l} - {r}"
    if k == "mul":
        return rf"{l} \cdot {r}" if a[2][0] == "num" else l + r
    if k == "div":
        return r"\frac{%s}{%s}" % (l, r)
    return "%s^{%s}" % (l, r)


# --------------------------------------------------------------------------------------
# the block
# --------------------------------------------------------------------------------------

@dataclass
class Label:
    src: str
    tree: object
    line: int


@dataclass
class Curve:
    line: int
    kind: str  # "y" (y = f(x)), "x" (x = g(y)), "implicit" (F(x, y) = 0)
    f: tuple  # the right side for "y" / "x"; left minus right for "implicit"
    conds: list = field(default_factory=list)
    dashed: bool = False
    label: Label | None = None


@dataclass
class Segment:
    line: int
    a: tuple[float, float]
    b: tuple[float, float]
    dashed: bool = False


@dataclass
class Hatch:
    line: int
    conds: list


@dataclass
class Point:
    line: int
    xy: tuple[float, float]
    label: Label | None = None


@dataclass
class Mark:
    line: int
    axis: str
    value: float
    label: Label


@dataclass
class Note:
    line: int
    xy: tuple[float, float]
    label: Label


@dataclass
class GraphSpec:
    line: int = 0
    xr: tuple[float, float] | None = None
    yr: tuple[float, float] | None = None
    ux: float = 0.0  # cells per unit
    uy: float = 0.0
    xname: Label | None = None
    yname: Label | None = None
    origin: Label | None = None
    curves: list[Curve] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    hatches: list[Hatch] = field(default_factory=list)
    points: list[Point] = field(default_factory=list)
    marks: list[Mark] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)

    def labels(self) -> list[Label]:
        out = [self.xname, self.yname, self.origin]
        out += [c.label for c in self.curves] + [p.label for p in self.points]
        out += [m.label for m in self.marks] + [n.label for n in self.notes]
        return [l for l in out if l is not None]

    # where the axes cross (in units): the origin if it is shown, the lower left corner otherwise
    @property
    def x0(self) -> float:
        return 0.0 if self.xr[0] <= 0.0 <= self.xr[1] else self.xr[0]

    @property
    def y0(self) -> float:
        return 0.0 if self.yr[0] <= 0.0 <= self.yr[1] else self.yr[0]


MAX_W, MAX_H = 15.0, 13.0  # cells: the size a drawing gets when no unit is given
UNITS = (10.0, 5.0, 4.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
_LABEL = re.compile(r"\$([^$]+)\$")
_POINT = re.compile(r"\(([^();]+);([^();]+)\)")
_SEP = re.compile(r";|,(?=\s)")  # between conditions and marks: «;» or «, » (a comma inside 0,5 is a decimal comma)


def _split_brackets(text: str) -> list[str]:
    """Split a list at «;» or «, » outside brackets (points are written (a; b))."""
    out, depth, start = [], 0, 0
    for m in re.finditer(r"[()]|;|,(?=\s)", text):
        ch = m.group()
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            out.append(text[start:m.start()])
            start = m.end()
    out.append(text[start:])
    return [s.strip() for s in out if s.strip()]


def parse_graph(lines: list[tuple[int, str]], first_line: int, report) -> GraphSpec | None:
    """``lines``: (line number, text) between ``[graph]`` and ``[end]``.  ``report(line, col, message)``
    takes the errors.  None if the block cannot be drawn."""
    g = GraphSpec(first_line)
    unit: tuple[float, float] | None = None
    bad = False

    def label(src: str, no: int) -> Label | None:
        try:
            tree, _ = mp.parse_math(src)
        except ParseError as e:
            raise GraphError(f"in the label ${src}$: {e.message}") from None
        return Label(src.strip(), tree, no)

    def take_label(rest: str, no: int) -> tuple[str, Label | None]:
        m = None
        for m in _LABEL.finditer(rest):
            pass
        if m is None:
            if "$" in rest:
                raise GraphError("a label is written between two $ signs: $y = 2x$")
            return rest, None
        if rest[m.end():].strip() or len(_LABEL.findall(rest)) > 1:
            raise GraphError("one label per line, at its end")
        return rest[:m.start()].rstrip(), label(m.group(1), no)

    def point(text: str) -> tuple[float, float]:
        m = _POINT.fullmatch(text.strip())
        if not m:
            raise GraphError(f"a point is written (x; y), e.g. (1/3; 2); found {text.strip()!r}")
        return constant(m.group(1)), constant(m.group(2))

    def conds(text: str) -> list:
        out = []
        for part in _split_brackets(text):
            rel = parse_relation(part)
            if any(op == "=" for op, _, _ in rel):
                raise GraphError("a condition is an inequality (<, <=, >, >=)")
            out.extend(rel)
        if not out:
            raise GraphError("a condition is expected, e.g. x >= 0")
        return out

    for no, raw in lines:
        text = raw.strip()
        if not text:
            continue
        try:
            key, sep, rest = text.partition(":")
            key = " ".join(key.lower().split())
            if not sep:
                raise GraphError("every line of a graph is «what: ...», e.g. «curve: y = 2x»")
            rest = rest.strip()
            if key in ("x", "y"):
                rest, lab = take_label(rest, no)
                parts = re.split(r"\.\.+|…", rest)
                if len(parts) != 2:
                    raise GraphError(f"the stretch of an axis is written «{key}: -1 .. 3»")
                lo, hi = constant(parts[0]), constant(parts[1])
                if not lo < hi:
                    raise GraphError("an axis runs from the smaller number to the larger")
                if key == "x":
                    g.xr, g.xname = (lo, hi), lab
                else:
                    g.yr, g.yname = (lo, hi), lab
            elif key == "unit":
                parts = re.split(r"\s+x\s+", rest)
                vals = [constant(p) for p in parts]
                if len(vals) not in (1, 2) or min(vals) <= 0:
                    raise GraphError("«unit: 2» (cells per unit) or «unit: 2 x 1» (for x and for y)")
                unit = (vals[0], vals[-1])
            elif key == "origin":
                rest, lab = take_label(rest, no)
                if lab is None and rest.lower() != "none":
                    raise GraphError("«origin: $O$» or «origin: none»")
                g.origin = lab if lab is not None else Label("", None, no)
            elif key in ("curve", "line"):
                rest, lab = take_label(rest, no)
                dashed = bool(re.search(r"\bdashed\s*$", rest))
                rest = re.sub(r"\bdashed\s*$", "", rest).strip()
                eq, cond = rest, ""
                m = re.search(r"\bif\b", rest)
                if m:
                    eq, cond = rest[:m.start()], rest[m.end():]
                rel = parse_relation(eq)
                if len(rel) != 1 or rel[0][0] != "=":
                    raise GraphError("a curve is given by one equation, e.g. «curve: y = x^2» (conditions after «if»)")
                _, lhs, rhs = rel[0]
                if lhs == ("var", "y") and not uses(rhs, "y"):
                    kind, f = "y", rhs
                elif lhs == ("var", "x") and not uses(rhs, "x"):
                    kind, f = "x", rhs
                else:
                    kind, f = "implicit", ("sub", lhs, rhs)
                g.curves.append(Curve(no, kind, f, conds(cond) if m else [], dashed, lab))
            elif key == "segment":
                dashed = bool(re.search(r"\bdashed\s*$", rest))
                rest = re.sub(r"\bdashed\s*$", "", rest).strip()
                pts = _POINT.findall(rest)
                if len(pts) != 2 or _POINT.sub("", rest).strip(" -—–,"):
                    raise GraphError("a segment is written «segment: (0; 1) (1; 0)»")
                g.segments.append(Segment(no, (constant(pts[0][0]), constant(pts[0][1])),
                                          (constant(pts[1][0]), constant(pts[1][1])), dashed))
            elif key == "hatch":
                g.hatches.append(Hatch(no, conds(rest)))
            elif key == "point":
                rest, lab = take_label(rest, no)
                g.points.append(Point(no, point(rest), lab))
            elif key == "label":
                rest, lab = take_label(rest, no)
                if lab is None:
                    raise GraphError("«label: (2; 1) $D$»: the text between $ signs is missing")
                g.notes.append(Note(no, point(rest), lab))
            elif key in ("mark x", "mark y", "marks x", "marks y"):
                for part in _split_brackets(rest):
                    part, lab = take_label(part, no)
                    a = parse_expr(part)
                    v = constant(part)
                    g.marks.append(Mark(no, key[-1], v, lab or label(to_tex(a), no)))
            else:
                raise GraphError(f"unknown line «{key}:» in a graph; known: x, y, unit, curve, segment, hatch, "
                                 f"point, mark x, mark y, label, origin")
        except GraphError as e:
            report(no, e.col + 1, e.message)
            bad = True
    if g.xr is None or g.yr is None:
        report(first_line, 1, "a graph needs the stretch of both axes: «x: -1 .. 3» and «y: -1 .. 3»")
        return None
    if bad:
        return None
    w, h = g.xr[1] - g.xr[0], g.yr[1] - g.yr[0]
    if unit is None:
        fit = [u for u in UNITS if w * u <= MAX_W and h * u <= MAX_H]
        if not fit:
            report(first_line, 1, "the axes are too long to choose a unit: give «unit: N» (cells per unit)")
            return None
        unit = (fit[0], fit[0])
    g.ux, g.uy = unit
    if w * g.ux > 30 or h * g.uy > 36 or w * g.ux < 1.5 or h * g.uy < 1.5:
        report(first_line, 1, f"the drawing would be {w * g.ux:.1f} x {h * g.uy:.1f} cells: choose another «unit:»")
        return None
    # nothing is left out silently: a curve or a region of which nothing lies in the picture is an error
    for c in g.curves:
        if not curve_runs(g, c):
            report(c.line, 1, "nothing of this curve lies inside the stretch of the axes that is drawn")
            bad = True
    for hh in g.hatches:
        if not region(g, hh.conds)[2].any():
            report(hh.line, 1, "the region to hatch is empty inside the stretch of the axes that is drawn")
            bad = True
    for what, items in (("point", g.points), ("label", g.notes)):
        for it in items:
            if not (g.xr[0] <= it.xy[0] <= g.xr[1] and g.yr[0] <= it.xy[1] <= g.yr[1]):
                report(it.line, 1, f"the {what} lies outside the stretch of the axes that is drawn")
                bad = True
    for s in g.segments:
        for q in (s.a, s.b):
            if not (g.xr[0] <= q[0] <= g.xr[1] and g.yr[0] <= q[1] <= g.yr[1]):
                report(s.line, 1, "an end of the segment lies outside the stretch of the axes that is drawn")
                bad = True
    for m in g.marks:
        lo, hi = g.xr if m.axis == "x" else g.yr
        if not lo <= m.value <= hi:
            report(m.line, 1, f"the mark {m.label.src} lies outside the axis")
            bad = True
    return None if bad else g


# --------------------------------------------------------------------------------------
# geometry, in units of the drawing
# --------------------------------------------------------------------------------------

def holds(conds: list, x, y) -> np.ndarray:
    ok = np.ones(np.broadcast(x, y).shape, bool)
    for op, l, r in conds:
        a = np.asarray(evaluate(l, x, y), float) + 0.0 * x + 0.0 * y
        b = np.asarray(evaluate(r, x, y), float) + 0.0 * x + 0.0 * y
        with np.errstate(invalid="ignore"):
            ok &= {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op] & np.isfinite(a) & np.isfinite(b)
    return ok


def region(g: GraphSpec, conds: list, per_cell: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xs, ys, mask[j, i]): where all conditions hold, on a raster of ``per_cell`` points per cell."""
    xs = np.linspace(g.xr[0], g.xr[1], max(8, int((g.xr[1] - g.xr[0]) * g.ux * per_cell)))
    ys = np.linspace(g.yr[0], g.yr[1], max(8, int((g.yr[1] - g.yr[0]) * g.uy * per_cell)))
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, holds(conds, X, Y)


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def curve_runs(g: GraphSpec, c: Curve) -> list[np.ndarray]:
    """The curve inside the picture as polylines of (x, y) in units."""
    (xlo, xhi), (ylo, yhi) = g.xr, g.yr
    eps_x, eps_y = 1e-9 * (xhi - xlo), 1e-9 * (yhi - ylo)
    out: list[np.ndarray] = []
    if c.kind in ("y", "x"):
        along_x = c.kind == "y"
        lo, hi, u = (xlo, xhi, g.ux) if along_x else (ylo, yhi, g.uy)
        t = np.linspace(lo, hi, max(16, int((hi - lo) * u * 64)))
        v = np.asarray(evaluate(c.f, t, t), float) + 0.0 * t
        x, y = (t, v) if along_x else (v, t)
        ok = np.isfinite(v) & (x >= xlo - eps_x) & (x <= xhi + eps_x) & (y >= ylo - eps_y) & (y <= yhi + eps_y)
        if c.conds:
            ok &= holds(c.conds, np.where(np.isfinite(x), x, 0.0), np.where(np.isfinite(y), y, 0.0))
        # a jump (the two branches of 1/x) is not a stroke
        jump = np.abs(np.diff(v)) * (g.uy if along_x else g.ux) > 1.5
        for a, b in _runs(ok):
            cuts = [a] + [k + 1 for k in range(a, b - 1) if jump[k]] + [b]
            for p, q in zip(cuts, cuts[1:]):
                if q - p >= 2:
                    out.append(np.stack([x[p:q], y[p:q]], 1))
    else:
        xs = np.linspace(xlo, xhi, max(16, int((xhi - xlo) * g.ux * 24)))
        ys = np.linspace(ylo, yhi, max(16, int((yhi - ylo) * g.uy * 24)))
        X, Y = np.meshgrid(xs, ys)
        F = np.asarray(evaluate(c.f, X, Y), float) + 0.0 * X
        for line in contours(F, xs, ys):
            ok = np.ones(len(line), bool) if not c.conds else holds(c.conds, line[:, 0], line[:, 1])
            for a, b in _runs(ok):
                if b - a >= 2:
                    out.append(line[a:b])
    # (a run shorter than a fifth of a cell is a speck where a condition is met by rounding)
    keep = []
    for line in out:
        d = np.hypot(np.diff(line[:, 0]) * g.ux, np.diff(line[:, 1]) * g.uy).sum()
        if d >= 0.2:
            keep.append(line)
    return keep


def contours(F: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> list[np.ndarray]:
    """The lines F = 0 on a raster (marching squares), as polylines of (x, y)."""
    s = F > 0
    fin = np.isfinite(F)
    good = fin[:-1, :-1] & fin[:-1, 1:] & fin[1:, :-1] & fin[1:, 1:]
    mixed = good & ((s[:-1, :-1] != s[:-1, 1:]) | (s[:-1, :-1] != s[1:, :-1]) | (s[:-1, :-1] != s[1:, 1:]))
    cells = np.argwhere(mixed)
    if not len(cells):
        return []
    pts: dict[tuple[int, int, int], tuple[float, float]] = {}
    steps: list[float] = []

    def cross(kind: int, j: int, i: int) -> tuple[int, int, int]:
        key = (kind, j, i)
        if key not in pts:
            a = F[j, i]
            b = F[j, i + 1] if kind == 0 else F[j + 1, i]
            t = a / (a - b)
            steps.append(abs(a - b))
            pts[key] = (xs[i] + t * (xs[i + 1] - xs[i]), ys[j]) if kind == 0 else (xs[i], ys[j] + t * (ys[j + 1] - ys[j]))
        return key

    adj: dict[tuple[int, int, int], list] = defaultdict(list)
    jumps: dict[tuple[int, int, int], float] = {}
    for j, i in cells:
        j, i = int(j), int(i)
        e = []
        if s[j, i] != s[j, i + 1]:
            e.append(cross(0, j, i))
        if s[j, i + 1] != s[j + 1, i + 1]:
            e.append(cross(1, j, i + 1))
        if s[j + 1, i] != s[j + 1, i + 1]:
            e.append(cross(0, j + 1, i))
        if s[j, i] != s[j + 1, i]:
            e.append(cross(1, j, i))
        pairs = [(e[0], e[1])] if len(e) == 2 else [(e[0], e[3]), (e[1], e[2])] if len(e) == 4 else []
        for a, b in pairs:
            adj[a].append(b)
            adj[b].append(a)
    # a change of sign through infinity (1/x at 0) is no curve: its step is far larger than the others
    typical = float(np.median(steps)) if steps else 0.0
    for key in list(pts):
        kind, j, i = key
        a = F[j, i]
        b = F[j, i + 1] if kind == 0 else F[j + 1, i]
        jumps[key] = abs(a - b)
    dead = {k for k, v in jumps.items() if typical > 0 and v > 40 * typical}
    lines: list[np.ndarray] = []
    seen: set = set(dead)

    def walk(start):
        line = [start]
        seen.add(start)
        cur = start
        while True:
            nxt = [n for n in adj[cur] if n not in seen]
            if not nxt:
                break
            cur = nxt[0]
            seen.add(cur)
            line.append(cur)
        return line

    for start in [k for k in adj if len([n for n in adj[k] if n not in dead]) == 1] + list(adj):
        if start in seen:
            continue
        line = walk(start)
        if len(line) >= 3 and line[0] in adj[line[-1]] and line[0] not in dead:
            line.append(line[0])  # a closed curve
        if len(line) >= 2:
            lines.append(np.array([pts[k] for k in line], float))
    return lines
