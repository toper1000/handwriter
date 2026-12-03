# Solution file format

The exact reference for the text the renderer accepts. It is LaTeX math inside a minimal
Markdown-like structure, restricted to a fixed subset. The renderer is a literal transcriber:
it writes what the file says, symbol for symbol, and decides nothing about how a solution is
structured. Whatever it cannot write is an error with a line number; nothing is skipped.

Validate a file without rendering:

```
python -m handwriter check my-solution.txt
```

Files are UTF-8 plain text. Every example in this document is run through `check` by the tests.

## Blocks

A file is a sequence of blocks. Blank lines separate paragraphs; they do **not** produce empty
rows on the page (use `[skip]` for that).

| Block | Written as | On the page |
|---|---|---|
| Heading | a line starting with `#` | one centred line |
| Paragraph | one or more lines of text | written from the left edge, wrapped where the page ends |
| Formula | `$$ … $$` | on its own line(s) |
| Table | consecutive lines starting with `\|` | a freehand-ruled table |
| Empty rows | `[skip]` or `[skip N]` | N empty writing rows (a row is two cells) |
| Reserved space | `[space N]` | N cells of height left empty, for a drawing made by hand |
| Drawing | `[graph]` … `[end]` | axes, curves and hatched regions, drawn by the program |
| Page break | `[newpage]` | continue on the next page photo |

### Headings

```solution
# № 7
```

Everything allowed in a paragraph line is allowed in a heading.

### Paragraphs

```solution
Нехай $A$ — подія, тоді $P(A) = 0{,}3$.
```

- Text and inline formulas `$…$` mix freely. Lines are wrapped by the renderer the way the
  writer breaks lines; consecutive source lines form one paragraph.
- A source line ending in `\\` forces a line break at that point.
- Running text is never squeezed to fit: a word that does not fit starts the next line.
- `\underline{…}` underlines text, formulas or both.
- Leading spaces indent: two spaces are one cell (at most 8 cells).
  - The spaces before the **first** source line of a paragraph indent its first written line —
    the way a new paragraph of a text begins. The lines the renderer wraps go back to the left edge.
  - The spaces before the **further** source lines of the paragraph say where everything after
    the first written line starts (the smallest of them counts). Indent them all alike to move
    the whole paragraph to the right; indent only them to make a list under a heading line.
  - A paragraph that is one line holding (almost) only a formula keeps its indent, and what is
    carried over to the next line is indented a little more.

```solution
Маємо два випадки: \\
  1) $x \ge 0$; \\
  2) $x < 0$.

\underline{Відповідь: $x = 5$.}
```

```solution
# Кіт і зошит

    Уранці я сів писати розв'язок задачі. Тільки-но взяв ручку, як на стіл стрибнув наш кіт.

    — Посунься, будь ласка! — сказав я.
```

Allowed in text: Ukrainian and Latin letters, digits, spaces and the characters
`, . ; : ! ? ( ) [ ] — – - « » ' № % = + / …`. A Latin word in the text is written in the
print-like hand used for formulas. Anything else (including `{ } \ _ ^ * #` in the middle of a
line) is an error.

### Formulas on their own line

```solution
$$M(X) = \int_{-\infty}^{+\infty} x f(x)\,dx$$
```

- A formula that does not fit the line is broken after `=`, `+` or `−` at the outermost level
  (also inside a pair of brackets that is too long), and the sign is written again at the start
  of the next line — the way the writer does it. Continuation lines are indented.
- `\\` at the outermost level forces a break there (the sign is not repeated; write it yourself
  if you want it).
- Leading spaces before `$$` indent the formula like a paragraph.
- A formula may span several source lines.

```solution
$$S = \int_0^1 x^2\,dx = \left.\frac{x^3}{3}\right|_0^1 \\
  = \frac{1}{3}$$
```

### Tables

```solution
| $x_i$ | $1$ | $2$ | $3$ |
| $p_i$ | $0{,}2$ | $0{,}5$ | $0{,}3$ |
```

Each line is one row; cells are separated by `|`; every row needs the same number of cells. A
separator row such as `|---|---|` is ignored. Cells hold text and inline formulas. Inside a
cell write `\mid` instead of `|` in a formula. Rules are drawn freehand.

### Empty rows, reserved space, page breaks

```solution
Побудуємо графік функції.

[space 8]

[skip]

Отже, функція зростає.

[newpage]

# № 8
```

### Drawings (graphs)

A drawing is described between a line `[graph]` and a line `[end]`, one statement per line. The
program draws it by hand: axes with arrows on the printed lines of the page, the curves, hatched
regions, and the numbers and letters in the writer's hand.

```solution
Сприятлива область:

[graph]
x: -0.3 .. 1.3
y: -0.3 .. 1.3
unit: 6
segment: (1; 0) (1; 1)
segment: (0; 1) (1; 1)
curve: y = 1 - x $y = 1 - x$
curve: y = 2/(9x) if x >= 2/9, x <= 1 $y = \frac{2}{9x}$
segment: (1/3; 0) (1/3; 2/3) dashed
hatch: x + y <= 1, x*y <= 2/9, x >= 0, y >= 0
mark x: 1/3; 2/3; 1
mark y: 1
[end]
```

| Line | Meaning |
|---|---|
| `x: -1 .. 3` and `y: -1 .. 3` | the stretch of each axis that is drawn (both are required). A label in `$…$` at the end renames the axis: `x: 0 .. 5 $t$` |
| `unit: 2` | cells per unit (`unit: 2 x 1` for x and y apart). Without it the largest of 10, 5, 4, 2, 1, 0.5, … is taken that keeps the drawing within 15 x 13 cells |
| `curve: y = x^2` | a curve by its equation: `y = …`, `x = …` (a vertical line: `x = 2`) or any equation in x and y (`x^2 + y^2 = 4`) |
| `curve: y = 1/x if x > 0, x <= 2` | … only where the conditions after `if` hold |
| `… dashed` | the curve or segment is dashed |
| `… $y = \frac{1}{x}$` | a label in `$…$` at the end of a `curve:` line is written beside the curve |
| `segment: (0; 1) (1; 0)` | a straight stroke between two points |
| `hatch: x + y >= 1, x*y <= 2` | the region where all the inequalities hold is hatched |
| `point: (1/3; 2/3) $A$` | a dot, with an optional label |
| `mark x: 1; 2; 1/2 $a$` and `mark y: …` | ticks on an axis with their numbers (`1/3` is written as a fraction; a label in `$…$` replaces the number) |
| `label: (2; 0,5) $D$` | something written with its middle at a place |
| `origin: none` or `origin: $O$` | what stands where the axes cross (default: 0) |

- Expressions are calculator notation: `+ - * / ^`, brackets, `|x|`, numbers with a decimal point
  or comma (`0.5`, `0,5`), `pi`, `e`, and the functions `sqrt sin cos tg ctg ln lg exp abs arcsin
  arccos arctg` with their argument in brackets: `ln(x)`. `2x`, `9x(1 - x)` and `xy` multiply.
- Points are written `(x; y)`. Conditions and marks are separated by `;` or by a comma followed by
  a space.
- The names of the axes are x and y; the unknowns of the expressions are always `x` and `y`.
- The curve is drawn only inside the stretch of the axes. A curve or a region of which nothing
  lies inside is an error, as is every line that cannot be read: nothing is left out silently.
- The drawing takes the room it needs and is never broken over two pages.

```solution
[graph]
x: -4 .. 4 $t$
y: -1.5 .. 1.5
curve: y = sin(x) $y = \sin t$
curve: y = 1 dashed
point: (pi/2; 1)
mark x: -pi; pi/2; pi
mark y: 1; -1
[end]
```

## Formulas

Standard LaTeX math, restricted to the following. Spaces never matter.

### Symbols

| | Written as |
|---|---|
| Digits, Latin letters | `0`…`9`, `a`…`z`, `A`…`Z` |
| Decimal comma | `0{,}25` (a bare comma between digits gives a warning) |
| Greek | `\alpha \beta \gamma \delta \varepsilon \zeta \eta \theta \kappa \lambda \mu \nu \xi \pi \rho \sigma \tau \varphi \chi \psi \omega` and `\Gamma \Delta \Theta \Lambda \Sigma \Pi \Phi \Psi \Omega` (`\phi` = `\varphi`, `\epsilon` = `\varepsilon`) |
| Arithmetic | `+ - \pm \mp \cdot \times / \div :` |
| Relations | `= \ne \approx \equiv \sim < > \le \ge \ll \gg \propto \perp \parallel` |
| Arrows | `\to \Rightarrow \Leftrightarrow \nearrow \searrow` |
| Sets, logic | `\in \notin \subset \subseteq \supset \cup \cap \setminus \varnothing \forall \exists` |
| Other | `\infty \partial \nabla \angle \ldots \cdots \% ! ^\circ \No` |
| Punctuation | `, . ; : ?` |

Unicode characters of these symbols (`≤`, `∞`, `λ`, `→`, …) are accepted as synonyms.

### Structures

| | Written as |
|---|---|
| Index, exponent | `x_i`, `x^2`, `C_n^k`, `e^{-x^2}` (braces for more than one symbol) |
| Derivative strokes | `f'`, `y''`, `z'_x` |
| Fraction | `\frac{a}{b}` (`\dfrac`, `\tfrac` are the same) |
| Root | `\sqrt{x}`, `\sqrt[3]{x}` |
| Integrals | `\int_a^b`, `\iint_D`, `\iiint`, `\oint` — limits optional |
| Sum, product, unions | `\sum_{k=1}^{n}`, `\prod`, `\bigcup`, `\bigcap` |
| Limit and the like | `\lim_{n\to\infty}`, `\max_i`, `\min`, `\sup`, `\inf` |
| Brackets | `( ) [ ] \{ \}` and `|` — a matching pair grows with what it encloses; `\left` / `\right` are accepted but not needed |
| Evaluation bar | `\left.\frac{x^3}{3}\right|_0^1`, or with brackets `\left[\frac{x^2}{2}\right]_0^1` |
| Binomial coefficient | `\binom{n}{k}` |
| Marks over or under | `\bar{A}`, `\overline{A+B}`, `\hat{p}`, `\tilde{x}`, `\vec{a}`, `\underline{x=5}` |
| System, piecewise definition | `\begin{cases} … \end{cases}`, rows separated by `\\`, optional condition after `&` |
| Words in a formula | `\text{при}` |
| Spacing | `\,` `\;` `\quad` `\qquad` |

```solution
$$F(x) = \begin{cases} 0, & x \le 0 \\ x^2, & 0 < x \le 1 \\ 1, & x > 1 \end{cases}$$

$$P(H_i|A) = \frac{P(H_i)P(A|H_i)}{\sum_{k=1}^{n} P(H_k)P(A|H_k)}$$

$$\lim_{n\to\infty}\left(1+\frac{1}{n}\right)^n = e, \quad \overline{A \cup B} = \bar{A} \cap \bar{B}$$
```

### Function names

Written as one unit: `\sin \cos \tg \ctg \arcsin \arccos \arctg \arcctg \ln \lg \log \exp \cov`
and `\sh \ch \th \cth \sgn \grad \rot \const`. The English spellings `\tan \cot \arctan \sinh
\cosh` are accepted and are written as typed. `\mathrm{…}` and `\operatorname{…}` around one of
these names mean the same; around anything else they are simply ignored.

### Not supported

Matrices and determinants, `\mathbb`, `\mathcal`, colours, `\boxed`, alignment environments,
crossed-out text, drawings other than graphs (`[graph]`). `check` reports each use with its line
and column.

## What `check` reports

```
line 12, column 9: error: unsupported command \mathbb
line 20, column 1: error: the word “ґанок” cannot be written: no handwriting for the letter(s) ґ
line 31, column 14: warning: comma between digits: write {,} for a decimal comma or ', ' for a separator
synthesized symbols (built from your strokes, not written by you): lambda, sum
words that will be assembled from pieces of your words: Тоді, маємо
OK: 0 error(s), 1 warning(s)
```

Errors stop a render. The last lines are information: symbols that exist in the library only as
recipes built from the writer's strokes, and words that were never written as a whole.
