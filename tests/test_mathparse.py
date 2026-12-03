"""Parser tests: the acceptance formulas of the brief must parse, and nonsense must fail loudly."""
from __future__ import annotations

import pytest

from handwriter.mathparse import (BigOp, Cases, Delim, Frac, ParseError, Script, Sqrt, Sym, check_labels,
                                  needs, parse_math)

ACCEPTANCE = [
    r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-a)^2}{2\sigma^2}}",
    r"P(H_i|A) = \frac{P(H_i)P(A|H_i)}{\sum_{k=1}^{n} P(H_k)P(A|H_k)}",
    r"P_n(k) = C_n^k p^k q^{n-k}",
    r"P_n(k) \approx \frac{\lambda^k}{k!} e^{-\lambda}",
    r"M(X) = \int_{-\infty}^{+\infty} x f(x)\,dx",
    r"P(k_1 \le k \le k_2) \approx \Phi\left(\frac{k_2-np}{\sqrt{npq}}\right) - \Phi\left(\frac{k_1-np}{\sqrt{npq}}\right)",
    r"\lim_{n\to\infty}\left(1+\frac{1}{n}\right)^n = e",
    r"\int_0^1 x^2\,dx = \left.\frac{x^3}{3}\right|_0^1 = \frac{1}{3}",
    r"F(x) = \begin{cases} 0, & x \le 0 \\ x^2, & 0 < x \le 1 \\ 1, & x > 1 \end{cases}",
]


@pytest.mark.parametrize("src", ACCEPTANCE)
def test_acceptance_formulas_parse(src):
    tree, warnings = parse_math(src)
    assert warnings == []
    ns = needs(tree)
    assert ns
    assert check_labels(ns) == []


def labels(src, level=None):
    tree, _ = parse_math(src)
    return [n.label for n in needs(tree) if level is None or n.level == level]


def test_scripts_and_levels():
    assert labels("x^2") == ["x", "2"]
    assert labels("x^2", level=1) == ["2"]
    assert labels("C_n^k", level=1) == ["n", "k"]
    assert labels("e^{-x^2}", level=2) == ["2"]
    assert labels("y''") == ["y", "prime", "prime"]
    assert labels("z'_x") == ["z", "prime", "x"]


def test_decimal_comma_and_plain_comma():
    tree, _ = parse_math("0{,}5")
    comma = tree.items[1]
    assert isinstance(comma, Sym) and comma.label == "comma" and comma.decimal
    tree, _ = parse_math("(1, 2)")
    inner = tree.items[0].body.items
    assert inner[1].label == "comma" and not inner[1].decimal


def test_brackets_pair_up_and_grow():
    tree, _ = parse_math(r"\left(\frac{a}{b}\right)^n")
    s = tree.items[0]
    assert isinstance(s, Script) and isinstance(s.base, Delim) and isinstance(s.base.body.items[0], Frac)
    assert [n.tall for n in needs(tree) if n.label in ("lparen", "rparen")] == [True, True]
    # plain brackets are paired too, and an interval may mix bracket kinds
    tree, w = parse_math("x \\in [0; 1)")
    d = tree.items[2]
    assert isinstance(d, Delim) and (d.left, d.right) == ("lbrack", "rparen") and w == []
    assert [n.tall for n in needs(tree) if n.label == "lbrack"] == [False]


def test_evaluation_bar_and_big_operators():
    tree, _ = parse_math(r"\left.\frac{x^3}{3}\right|_0^1")
    assert "evalbar" in [n.label for n in needs(tree)]
    tree, _ = parse_math(r"\sum_{k=1}^{n} a_k")
    op = tree.items[0]
    assert isinstance(op, BigOp) and op.label == "sum" and op.sub is not None and op.sup is not None
    tree, _ = parse_math(r"\lim_{x \to 0} \frac{\sin x}{x}")
    assert isinstance(tree.items[0], BigOp) and tree.items[0].label == "fn:lim"
    assert "fn:sin" in labels(r"\sin^2 x")


def test_roots_and_cases():
    tree, _ = parse_math(r"\sqrt[3]{x}")
    r = tree.items[0]
    assert isinstance(r, Sqrt) and r.index is not None
    tree, _ = parse_math(r"\begin{cases} x \ge 0 \\ y \ge 0 \end{cases}")
    c = tree.items[0]
    assert isinstance(c, Cases) and len(c.rows) == 2


def test_synonyms_share_a_glyph():
    assert labels(r"\varphi") == labels(r"\phi") == ["phi"]
    assert labels(r"\le") == labels(r"\leq") == labels("≤") == ["le"]
    assert labels(r"\mathrm{d}x") == ["d", "x"]
    assert labels(r"\operatorname{cov}(X, Y)")[0] == "fn:cov"
    assert labels(r"90^\circ") == ["9", "0", "degree"]


@pytest.mark.parametrize("src", [
    r"\frac{1}{2",  # unclosed brace
    r"\foo{x}",  # unknown command
    r"x^2^3",  # double superscript
    r"a \\ b",  # line break inside a formula
    r"\left( x",  # \left without \right
    r"\begin{matrix} a \end{matrix}",  # unsupported environment
    "x § y",  # unknown character
    r"\mathbb{R}",  # unsupported alphabet
])
def test_errors_are_loud(src):
    with pytest.raises(ParseError):
        parse_math(src)


def test_error_position_points_at_the_problem():
    with pytest.raises(ParseError) as e:
        parse_math(r"x + \foo")
    assert e.value.pos == 4
