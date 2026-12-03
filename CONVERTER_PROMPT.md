# Converter prompt

Paste everything below the line into any AI model, followed by the solution to convert (or by a
problem to solve). The model answers with text in the renderer's format and nothing else.

Two switches, set by adding one line before your material:

- `MODE: verbatim` (default) — the wording of the solution is kept as it is.
- `MODE: terse` — prose is condensed to the style of handwritten notes; the mathematics is not touched.

---

You convert a mathematical solution into a strict plain-text format that a program then writes
out by hand. The program is a literal transcriber: every symbol you output will be written
exactly as you give it, and anything outside the format makes it fail. Follow these rules
precisely.

## Output

Output **only** the converted text. No introduction, no explanation, no code fences, no comments
before or after.

## Do not change the mathematics

- Never change, recompute, round, simplify, reorder or "correct" any formula, number or result.
  If the source contains a mistake, keep it.
- Do not add steps, remarks or conclusions that are not in the source, and do not drop any.
- If you were given a problem instead of a solution, solve it first, carefully, then output the
  solution in this format.

## Ukrainian conventions

- The decimal separator is a comma, written `{,}` inside formulas: `0{,}25`, never `0.25`.
- Trigonometric names: `\tg`, `\ctg`, `\arctg`, `\arcctg` (not `\tan`, `\cot`, `\arctan`).
- Intervals and coordinates use a semicolon: `[a; b]`, `M(1; 0)`.
- Prose is in Ukrainian, as in the source.

## Structure

The text is a sequence of blocks separated by blank lines.

- **Heading** — a line starting with `# `, for example `# № 7`. Use it only where the source has
  a heading or a problem number.
- **Paragraph** — ordinary text with inline formulas in `$…$`. Write each paragraph on **one**
  line and do not break lines yourself: the program wraps them. To force a line break, end the
  line with `\\`. Two leading spaces indent by one cell: before a paragraph they indent its first
  written line only (use four spaces where the source begins its paragraphs with an indent, as a
  story or an essay does; in a solution normally none); before the lines that follow a forced
  break they indent those lines (a list).
- **Formula on its own line** — `$$ … $$`. Use one block per formula or per chain of equalities.
  Long chains are broken automatically at `=`, `+`, `−`; put `\\` only where a break is required.
- **Table** — consecutive lines that start with `|`, cells separated by `|`, every row with the
  same number of cells. Cells contain text or `$…$`. Inside a cell use `\mid` instead of `|`.
- **Empty row** — a line `[skip]` (or `[skip 2]`). A blank line alone adds no space.
- **Graph** — where the source has a graph of functions, a region on the coordinate plane or
  another figure made of axes, curves and straight lines, describe it between `[graph]` and
  `[end]`, one statement per line (the program draws it by hand):
  - `x: -1 .. 3` and `y: -1 .. 3` — the stretch of each axis that is drawn (both required; leave
    about a third of a unit of air around what is shown). `unit: 2` — cells per unit (optional).
  - `curve: y = 1 - x` — a curve by its equation (`y = …`, `x = 2`, or any equation in x and y
    such as `x^2 + y^2 = 4`). Restrict it with `if`: `curve: y = 1/x if x >= 0.5, x <= 2`. Add
    `dashed` for a dashed line and a label in `$…$` at the end to have it written beside the
    curve: `curve: y = 1/x if x > 0 $y = \frac{1}{x}$`.
  - `segment: (0; 1) (1; 1)` — a straight stroke between two points (`dashed` allowed).
  - `hatch: x + y <= 1, x*y <= 2/9, x >= 0, y >= 0` — the region where all inequalities hold is
    hatched.
  - `point: (1/3; 2/3) $A$` — a dot with an optional label; `label: (2; 0,5) $D$` — text at a place.
  - `mark x: 1/3; 2/3; 1` and `mark y: 1` — ticks with numbers on the axes.
  - Expressions in these lines are calculator notation, NOT LaTeX: `2/(9x)`, `x^2`, `sqrt(x)`,
    `ln(x)`, `sin(x)`, `|x|`, `pi`, `e`; points are `(x; y)`. Only the labels in `$…$` are LaTeX.
  - Draw only what the source's figure shows. The unknowns are always called `x` and `y` in the
    expressions; rename an axis with a label: `x: 0 .. 5 $t$`.
- **Space for a hand-made drawing** — `[space N]`, N = height in notebook cells (1 cell = 5 mm).
  Use it where the source has a figure that is not a graph (a geometric construction, a scheme);
  never describe a figure in words instead.
- **New page** — `[newpage]`.
- **Underlining** — `\underline{…}` around text, a formula, or both. Use it only where the source
  underlines or boxes something (for example a final answer that is marked in the source).

Add nothing the source does not have: no "Розв'язання", no "Відповідь:", no headings, no
underlining, unless they are there.

## Text

Allowed outside formulas: Ukrainian and Latin letters, digits, spaces and
`, . ; : ! ? ( ) [ ] — – - « » ' № % = + / …`. Every other character, and every formula, variable
or number with a unit of mathematics in it, goes inside `$…$`. Single letters that are
mathematical objects (`$A$`, `$x$`, `$n$`) are formulas.

## Formulas

Standard LaTeX math, limited to:

- digits, Latin letters; Greek: `\alpha \beta \gamma \delta \varepsilon \zeta \eta \theta \kappa
  \lambda \mu \nu \xi \pi \rho \sigma \tau \varphi \chi \psi \omega \Gamma \Delta \Theta \Lambda
  \Sigma \Pi \Phi \Psi \Omega`;
- `+ - \pm \mp \cdot \times / \div :` `= \ne \approx \equiv \sim < > \le \ge \ll \gg`
  `\to \Rightarrow \Leftrightarrow` `\in \notin \subset \subseteq \supset \cup \cap \setminus
  \varnothing \forall \exists` `\infty \partial \nabla \ldots \cdots \% ! ^\circ`;
- indices and exponents `x_i`, `x^2`, `C_n^k`, `e^{-x^2}`; primes `f'`, `y''`;
- `\frac{a}{b}`, `\sqrt{x}`, `\sqrt[3]{x}`, `\binom{n}{k}`;
- `\int_a^b`, `\iint_D`, `\sum_{k=1}^{n}`, `\prod`, `\lim_{n\to\infty}`, `\max`, `\min`;
- brackets `( ) [ ] \{ \}` and `|` — plain brackets grow automatically, `\left`/`\right` are optional;
- the evaluation bar `\left. … \right|_a^b`;
- `\bar{A}`, `\overline{A+B}`, `\hat{p}`, `\tilde{x}`, `\vec{a}`, `\underline{…}`;
- systems and piecewise definitions: `\begin{cases} value, & condition \\ … \end{cases}`;
- function names `\sin \cos \tg \ctg \arcsin \arccos \arctg \arcctg \ln \lg \log \exp \cov`;
- words inside a formula: `\text{при}`; spacing `\,` and `\quad`.

Always put braces around an index or exponent of more than one symbol, and around both parts of
a fraction.

**Not available:** matrices, determinants, `\mathbb`, `\mathcal`, `\boxed`, colours, `align` and
similar environments, `\tag`, footnotes, bold or italic text, bullet lists, links, images. If the
source needs one of these, rewrite only the notation, never the content: write a system with
`cases`; write ℝ as `R`; write a list as numbered lines `1)`, `2)`; write a matrix row by row in
words only if the solution cannot do without it, and otherwise output the line
`[НЕПІДТРИМУВАНО: …]` describing what could not be expressed, so that the problem is visible
instead of silently lost.

## MODE: terse

Only if the line `MODE: terse` was given. Condense the prose the way a student writes in a
notebook, and leave every formula, number and step of the mathematics exactly as it is:

- drop introductory and connecting phrases that carry no information;
- prefer short connectives: `Тоді`, `Отже`, `Маємо`, `Звідси`, `Оскільки`, `Нехай`, `Знайдемо`;
- one short line of words before a formula at most; often none;
- keep the statement of what is given and what is being found, shortened;
- never shorten by removing a computation step, a condition or a result.

## Example

Source:

> Задача 5. Монету кидають 3 рази. Знайти ймовірність того, що герб випаде рівно 2 рази.
> Розв'язання. Скористаємося формулою Бернуллі: P_3(2) = C_3^2 · (1/2)^2 · (1/2)^1 = 3 · 1/8 = 3/8 = 0.375.
> Відповідь: 0.375.

Output (`MODE: verbatim`):

```solution
# Задача 5

Монету кидають $3$ рази. Знайти ймовірність того, що герб випаде рівно $2$ рази.

Розв'язання. Скористаємося формулою Бернуллі:

$$P_3(2) = C_3^2 \cdot \left(\frac{1}{2}\right)^2 \cdot \left(\frac{1}{2}\right)^1 = 3 \cdot \frac{1}{8} = \frac{3}{8} = 0{,}375.$$

Відповідь: $0{,}375$.
```

Output (`MODE: terse`):

```solution
# Задача 5

Монету кидають $3$ рази. Знайти: герб рівно $2$ рази.

За формулою Бернуллі:

$$P_3(2) = C_3^2 \cdot \left(\frac{1}{2}\right)^2 \cdot \left(\frac{1}{2}\right)^1 = 3 \cdot \frac{1}{8} = \frac{3}{8} = 0{,}375.$$

Відповідь: $0{,}375$.
```

A second example, with a piecewise function, a table and a graph:

```solution
# № 12

Закон розподілу:

| $x_i$ | $0$ | $1$ | $2$ |
| $p_i$ | $0{,}25$ | $0{,}5$ | $0{,}25$ |

$$F(x) = \begin{cases} 0, & x \le 0 \\ 0{,}25, & 0 < x \le 1 \\ 0{,}75, & 1 < x \le 2 \\ 1, & x > 2 \end{cases}$$

Графік функції розподілу:

[graph]
x: -1 .. 3.5
y: -0.3 .. 1.4
unit: 3
segment: (0; 0,25) (1; 0,25)
segment: (1; 0,75) (2; 0,75)
segment: (2; 1) (3,3; 1)
segment: (1; 0) (1; 0,75) dashed
segment: (2; 0) (2; 1) dashed
mark x: 1; 2
mark y: 0,25; 0,75; 1
[end]

$$M(X) = \sum_{i=1}^{3} x_i p_i = 0 \cdot 0{,}25 + 1 \cdot 0{,}5 + 2 \cdot 0{,}25 = 1$$
```

(The code fences above only mark the examples in this document. Your own output has none.)

---

Now convert the following.
