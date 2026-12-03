"""Design of the word pages of the template: which words give the most for the least writing.

Joined handwriting cannot be assembled from an alphabet: what a letter looks like depends on
its neighbours, and a word built from pieces is only as good as the joins between them.  So
the word pages are chosen to cover, with as few letters as possible,

  * the words that occur most often (they are then written as a whole),
  * the pairs, triples and quadruples of letters that occur most often (a new word is then
    assembled from long pieces, and a cut falls inside a pair that was really written),
  * every letter, capital and punctuation mark several times.

Two frequency sources are mixed: ordinary Ukrainian text (word forms counted in the UD
Ukrainian-IU treebank, https://github.com/UniversalDependencies/UD_Ukrainian-IU, which is not
part of this repository) and the prose of written solutions
(``template/design/domain_prose.txt``).

usage:
  python -m tools.design_words stats  <folder with uk_iu-ud-*.conllu>   # -> template/design/uk_stats.json
  python -m tools.design_words select [letters]                         # choose words, print coverage
  python -m tools.design_words pages  [letters] [rows]                  # the W pages as manifest text
  python -m tools.design_words report                                   # coverage of template/manifest.txt

``stats`` is only needed again if the frequency source changes.  ``pages 1035 57`` printed the
W pages of the manifest; they must not change after they are photographed.  ``report`` needs
``uk_stats.json`` as well (it is not in the repository: run ``stats`` first).
"""
from __future__ import annotations

import heapq
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "template" / "design"
STATS = DESIGN / "uk_stats.json"
NGRAMS = DESIGN / "uk_ngrams.json"

LOW = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
UP = LOW.upper()
VOWELS = set("аеєиіїоуюя")
WORD = re.compile(r"[А-ЩЬЮЯҐЄІЇа-щьюяґєії]+(?:'[А-ЩЬЮЯҐЄІЇа-щьюяґєії]+)*")


def norm_text(s: str) -> str:
    return s.replace("’", "'").replace("ʼ", "'").replace("`", "'")


def tokens(text: str) -> list[str]:
    """Words of a text; the case of the first letter is kept, the rest is lowercased.

    All-capital tokens (abbreviations) are skipped; a hyphen separates words.
    """
    out = []
    for m in WORD.finditer(norm_text(text)):
        w = m.group(0)
        if len(w) > 1 and sum(ch.isupper() for ch in w) > 1:
            continue
        out.append(w[0] + w[1:].lower())
    return out


def grams(word: str, n: int) -> list[str]:
    t = "^" + word + "$"
    return [t[i:i + n] for i in range(len(t) - n + 1)]


def table(words: Counter, n: int) -> dict[str, float]:
    c: Counter = Counter()
    for w, k in words.items():
        for g in grams(w, n):
            c[g] += k
    tot = sum(c.values())
    return {g: v / tot for g, v in c.items()}


def mix(a: dict[str, float], b: dict[str, float], wa: float = 0.5) -> dict[str, float]:
    return {k: wa * a.get(k, 0.0) + (1.0 - wa) * b.get(k, 0.0) for k in set(a) | set(b)}


# ---------------------------------------------------------------------------------------
# frequency sources
# ---------------------------------------------------------------------------------------

def ud_sentences(folder: Path, part: str) -> list[str]:
    out = []
    for line in (folder / f"uk_iu-ud-{part}.conllu").read_text(encoding="utf-8").splitlines():
        if line.startswith("# text = ") and not re.search(r"[ыэъёЫЭЪЁ]", line):
            out.append(line[9:])
    return out


def cmd_stats(folder: Path) -> None:
    train = Counter(t for s in ud_sentences(folder, "train") for t in tokens(s))
    dev = Counter(t for s in ud_sentences(folder, "dev") + ud_sentences(folder, "test") for t in tokens(s))
    DESIGN.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps({"train": train, "heldout": dev}, ensure_ascii=False), encoding="utf-8")
    # letter statistics kept in the repository (used by the tests)
    low: Counter = Counter()
    for w, k in train.items():
        low[w.lower()] += k
    pairs: Counter = Counter()
    letters: Counter = Counter()
    for w, k in low.items():
        for ch in w:
            letters[ch] += k
        for a, b in zip(w, w[1:]):
            pairs[a + b] += k
    caps: Counter = Counter()
    for w, k in train.items():
        if w[0].isupper():
            caps[w[0]] += k
    NGRAMS.write_text(json.dumps(
        {"source": "letter statistics of the UD Ukrainian-IU treebank, training part (pairs inside words)",
         "letters": dict(letters.most_common()), "pairs": dict(pairs.most_common()),
         "capitals": dict(caps.most_common())}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"train: {sum(train.values())} words, {len(train)} different; held out: {sum(dev.values())}")
    print("written:", STATS.name, NGRAMS.name)


def load_sources() -> tuple[Counter, Counter, Counter]:
    data = json.loads(STATS.read_text(encoding="utf-8"))
    general, heldout = Counter(data["train"]), Counter(data["heldout"])
    domain: Counter = Counter()
    for line in (DESIGN / "domain_prose.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            domain.update(tokens(line))
    return general, domain, heldout


# ---------------------------------------------------------------------------------------
# what is fixed by hand: a paragraph of running text, punctuation in phrases, rare letters
# ---------------------------------------------------------------------------------------

PARAGRAPHS = [
    "Задача № 7. В урні лежать десять куль: три білі й сім чорних. Навмання виймають дві кулі. "
    "Яка ймовірність того, що обидві виявляться білими?",
    "Учора ввечері я довго думав над цією задачею (годину, не менше!). Спочатку помилився, бо забув "
    "про порядок; потім усе-таки знайшов правильну відповідь. «Не так уже й складно…» — сказав я "
    "собі та закрив зошит. Сьогодні розв'яжу ще п'ять таких.",
]

# rows of single letters (one empty cell between them)
LETTER_ROWS = [
    "А Б В Г Ґ Д Е Є Ж З И", "І Ї Й К Л М Н О П Р С", "Т У Ф Х Ц Ч Ш Щ Ь Ю Я",
    "а б в г ґ д е є ж з и і", "ї й к л м н о п р с т у", "ф х ц ч ш щ ь ю я",
    "і в у з а й я є о ж б",
]

# short natural phrases that carry the punctuation marks
PHRASES = [
    "Що це? Хто там? Чому ні?",
    "Так! Добре! Ура, вийшло!",
    "по-перше, по-друге, будь-який",
    "м'яч, об'єм, ім'я, пам'ять",
    "«Так», — сказав він.",
    "«Ні», — сказала вона.",
    "Відповідь: так; ні; завжди.",
    "(так чи ні); № 3, № 12…",
]

# capitals and letters that must not depend on chance (the selection supplies the others)
MUST = "Юрій Юлія Євген Їжак Житомир Едуард Елемент Шевченко Харків Ґанок ґудзик аґрус дзиґа".split()

# connectives of solutions and the commonest words of ordinary text, chosen by hand: the
# statistics alone leave them out because their letter pairs are covered by other words,
# but a word that stands in every solution should exist as a whole
ALSO = """Тоді тоді Маємо маємо Тому можна тобто Дано Оскільки Звідси Підставимо Позначимо Перевірка
Доведення Таким чином Розглянемо Очевидно вони був була були буде вже які все всі дуже де тут один
після цього""".split()


# added by hand after the selection: words that bring ф, щ and three capitals up to their floors,
# and words for the most frequent pairs of letters that were still missing
EXTRA = ("Ймовірність Жодна Єдиний функція формули фігури щільність Щільність площа "
         "текст факти наша людям працює лише твій щойно землі книзі чути група джерело пункт "
         "здається більше зробимо множник ключ вказує курс отже кількість").split()

# words of solutions that normally carry a punctuation mark get it on the page too (once)
MARKS = {"Маємо": "Маємо:", "Дано": "Дано:", "Перевірка": "Перевірка:", "Доведення": "Доведення.",
         "Знайти": "Знайти:", "Отже": "Отже,", "Очевидно": "Очевидно,", "Звідси": "Звідси:"}

ROWS_PER_PAGE = 18  # rows on every second grid line under the page code


def fixed_tokens() -> list[str]:
    out = []
    for p in PARAGRAPHS + PHRASES:
        out += tokens(p)
    return out + MUST + ALSO


# ---------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------

A_WORD, B = 1.0, {2: 0.5, 3: 0.35, 4: 0.25}
MEAN_LEN = 5.6
LETTER_FLOOR = 12
CAP_FLOOR = {**{c: 3 for c in "ВПНМУСДКТАЗО"}, **{c: 2 for c in "БЯІГРЛЧЦЩХФШЄЙЖЕЮЇ"}, "Ґ": 1}
W_GENERAL = 0.6  # share of ordinary text in the word frequencies (the rest: solutions)


def f_gram(c: int) -> float:
    return 1.0 - 0.4 ** c


def f_word(c: int) -> float:
    return 1.0 - 0.5 ** c


class Model:
    def __init__(self, general: Counter, domain: Counter) -> None:
        tg, td = sum(general.values()), sum(domain.values())
        self.pw = mix({w: k / tg for w, k in general.items()}, {w: k / td for w, k in domain.items()}, W_GENERAL)
        self.pn = {n: mix(table(general, n), table(domain, n), W_GENERAL) for n in B}
        self.cw: Counter = Counter()
        self.cn = {n: Counter() for n in B}
        self.letters: Counter = Counter()
        self.caps: Counter = Counter()
        self.chosen: list[str] = []

    def gain(self, w: str) -> float:
        g = A_WORD * self.pw.get(w, 0.0) * len(w) * (f_word(self.cw[w] + 1) - f_word(self.cw[w]))
        for n, b in B.items():
            seen: Counter = Counter()
            pn, cn = self.pn[n], self.cn[n]
            for x in grams(w, n):
                p = pn.get(x)
                if p:
                    c = cn[x] + seen[x]
                    g += b * MEAN_LEN * p * (f_gram(c + 1) - f_gram(c))
                seen[x] += 1
        for ch in set(w.lower()):
            if ch in LOW and self.letters[ch] < LETTER_FLOOR:
                g += 0.002 * (LETTER_FLOOR - self.letters[ch]) / LETTER_FLOOR
        if w[0] in CAP_FLOOR and self.caps[w[0]] < CAP_FLOOR[w[0]]:
            g += 0.004
        return g

    def add(self, w: str) -> None:
        self.cw[w] += 1
        for n in B:
            self.cn[n].update(grams(w, n))
        self.letters.update(ch for ch in w.lower() if ch in LOW)
        if w[0].isupper():
            self.caps[w[0]] += 1
        self.chosen.append(w)

    def remove(self, w: str) -> None:
        self.cw[w] -= 1
        for n in B:
            self.cn[n].subtract(grams(w, n))
        self.letters.subtract(ch for ch in w.lower() if ch in LOW)
        if w[0].isupper():
            self.caps[w[0]] -= 1
        self.chosen.remove(w)

    def loss(self, w: str) -> float:
        """What would be lost, per letter of writing, if one instance of a word were taken out."""
        self.remove(w)
        g = self.gain(w)
        self.add(w)
        return g / (len(w) + 1.5)

    def size(self) -> int:
        return sum(len(w) for w in self.chosen)


def candidates(general: Counter, domain: Counter) -> list[str]:
    """Words the selection may choose from: common ordinary words and the words of solutions.

    A capitalised word qualifies when it is an ordinary word at the start of a sentence (its
    lowercase form is common too) or a very frequent name; this keeps rare surnames out.
    """
    dom_low = {w.lower() for w in domain}
    out = {w for w, k in general.items() if k >= 3} | set(domain)
    good = []
    for w in out:
        low = w.lower()
        if not (2 <= len(low) <= 12) or not (set(low) & VOWELS):
            continue
        if len(low) <= 3 and general.get(w, 0) + general.get(low, 0) < 25 and w not in domain:
            continue  # short tokens are mostly abbreviations
        if w[0].isupper() and w not in domain and low not in dom_low                 and general.get(low, 0) < 3 and general.get(w, 0) < 30:
            continue
        good.append(w)
    return sorted(good)


def select(model: Model, cands: list[str], budget: int) -> list[str]:
    cost = {w: len(w) + 1.5 for w in cands}
    heap = [(-model.gain(w) / cost[w], w) for w in cands]
    heapq.heapify(heap)
    picked = []
    start = model.size()
    while heap and model.size() - start < budget:
        _, w = heapq.heappop(heap)
        fresh = model.gain(w) / cost[w]
        if heap and fresh < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-fresh, w))
            continue
        model.add(w)
        picked.append(w)
        heapq.heappush(heap, (-model.gain(w) / cost[w], w))
    return picked


# ---------------------------------------------------------------------------------------
# how well can other text be written from a set of written words?
# ---------------------------------------------------------------------------------------

EXIT = {**{c: "top" for c in "оюбф"}, **{c: "bowl" for c in "вь"}, **{c: "loop" for c in "удзрцщ"}, "'": "apo"}
ENTRY = {**{c: "oval" for c in "аодсфбє"}, **{c: "hook" for c in "лмя"}, "'": "apo"}


def exit_class(ch: str) -> str:
    return "cap" if ch.isupper() else EXIT.get(ch, "base")


def entry_class(ch: str) -> str:
    return ENTRY.get(ch, "minim")


class Inventory:
    """Everything that can be cut out of the written words: runs of letters with their neighbours."""

    def __init__(self, words: list[str]) -> None:
        self.whole = set(words)
        self.inst: dict[str, set[tuple[str, str]]] = {}
        for w in self.whole:
            t = "^" + w + "$"
            for i in range(1, len(t) - 1):
                for j in range(i + 1, len(t)):
                    self.inst.setdefault(t[i:j], set()).add((t[i - 1], t[j]))

    @staticmethod
    def _left(have: str, want: str) -> tuple[float, int]:
        """(cost, kind) of the left side of a piece: 0 no cut, 1 same pair, 2 same kind of join, 3 other."""
        if want == "^":
            return (0.0, 0) if have == "^" else (1.2, 3)
        if have == want:
            return 0.12, 1
        if have != "^" and exit_class(have) == exit_class(want):
            return 0.4, 2
        return 1.0, 3

    @staticmethod
    def _right(have: str, want: str) -> tuple[float, int]:
        if want == "$":
            return (0.0, 0) if have == "$" else (0.3, 0)
        if have == want:
            return 0.12, 1
        if have != "$" and entry_class(have) == entry_class(want):
            return 0.4, 2
        return 1.0, 3

    def plan(self, w: str) -> tuple[int, list[int]] | None:
        """Cheapest way to write a word: (pieces, [sides of cuts of kind 1, 2, 3]); None if impossible.

        A piece is a run of letters that was written in one go.  Every cut has two sides (the end
        of one piece, the start of the next); a side is good when that letter was written next to
        the same neighbour (kind 1) or to a neighbour that joins the same way (kind 2).
        """
        n = len(w)
        if w in self.whole:
            return 1, [0, 0, 0]
        inf = 1e9
        best: list[tuple[float, int, tuple[int, int, int]]] = [(inf, 0, (0, 0, 0))] * (n + 1)
        best[0] = (0.0, 0, (0, 0, 0))
        for i in range(1, n + 1):
            for j in range(i):
                if best[j][0] >= inf:
                    continue
                inst = self.inst.get(w[j:i])
                if not inst:
                    continue
                want_l = "^" if j == 0 else w[j - 1]
                want_r = "$" if i == n else w[i]
                bc, bk = inf, (0, 0)
                for have_l, have_r in inst:
                    cl, kl = self._left(have_l, want_l)
                    cr, kr = self._right(have_r, want_r)
                    if cl + cr < bc:
                        bc, bk = cl + cr, (kl, kr)
                c = best[j][0] + bc + 0.02
                if c < best[i][0]:
                    k = list(best[j][2])
                    for kind in bk:
                        if kind:
                            k[kind - 1] += 1
                    best[i] = (c, best[j][1] + 1, (k[0], k[1], k[2]))
        if best[n][0] >= inf:
            return None
        return best[n][1], list(best[n][2])


def evaluate(inv: Inventory, text: Counter) -> dict[str, float]:
    tok = sum(text.values())
    whole = sum(k for w, k in text.items() if w in inv.whole)
    joins = inside = fail = pieces = letters = 0
    sides = [0, 0, 0]
    for w, k in text.items():
        plan = inv.plan(w)
        if plan is None:
            fail += k
            continue
        p, kinds = plan
        joins += k * (len(w) - 1)
        inside += k * (len(w) - p)
        pieces += k * p
        letters += k * len(w)
        for i in range(3):
            sides[i] += k * kinds[i]
    j = max(joins, 1)
    return {"whole": whole / tok, "inside": inside / j, "same": sides[0] / 2 / j, "kind": sides[1] / 2 / j,
            "other": sides[2] / 2 / j, "piece_len": letters / max(pieces, 1), "fail": fail / tok}


def show_eval(name: str, e: dict[str, float]) -> str:
    return (f"{name:9s} whole words {100 * e['whole']:4.1f}% | joins written as such {100 * e['inside']:4.1f}%, "
            f"cut: same pair {100 * e['same']:4.1f}%, same kind of join {100 * e['kind']:4.1f}%, "
            f"other {100 * e['other']:4.1f}% | piece {e['piece_len']:.2f} letters | impossible {100 * e['fail']:.2f}%")


# ---------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------

WIDE, NARROW = set("шщжмютф"), set("іїсеєгьз")
ROW_LIMIT, WORD_GAP = 23.5, 1.2


def word_width(w: str) -> float:
    x = 0.0
    for ch in w:
        if ch == "'":
            x += 0.3
        elif ch.isupper():
            x += 1.15
        elif ch in WIDE:
            x += 1.05
        elif ch in NARROW:
            x += 0.66
        else:
            x += 0.8
    return x


def row_width(row: list[str]) -> float:
    return sum(word_width(w) for w in row) + WORD_GAP * (len(row) - 1)


def fits(row: list[str]) -> bool:
    """Inside the width by this estimate and by the cruder one of handwriter/template.py."""
    letters = sum(len(w) for w in row)
    return row_width(row) <= ROW_LIMIT and 0.85 * letters + 0.4 + 1.2 * (len(row) - 1) <= 24.9


def pack(words: list[str]) -> list[list[str]]:
    """Rows that fit the page width.  The most valuable words come first (so the first pages
    matter most); a word never stands twice in a row."""
    pool = list(words)
    rows: list[list[str]] = []
    while pool:
        row = [pool.pop(0)]
        k = 0
        while k < len(pool):
            if pool[k] not in row and fits(row + [pool[k]]):
                row.append(pool.pop(k))
                if row_width(row) > ROW_LIMIT - 2.2:
                    break
            else:
                k += 1
                if k > 40:  # stay close to the order of value
                    break
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------

def run_selection(budget: int, log: bool) -> tuple[Model, list[str], Counter, Counter]:
    general, domain, heldout = load_sources()
    model = Model(general, domain)
    fixed = fixed_tokens()
    for w in fixed:
        model.add(w)
    cands = candidates(general, domain)
    dom_eval = Counter(domain)
    if log:
        print(f"fixed part: {len(fixed)} words, {model.size()} letters; {len(cands)} candidate words")
    steps = [0]
    while steps[-1] < budget:
        steps.append(min(budget, steps[-1] + 250))
    picked: list[str] = []
    for a, b in zip(steps, steps[1:]):
        if log and a == 0:
            inv = Inventory(model.chosen)
            print(f"--- fixed only ({model.size()} letters)")
            print("  " + show_eval("general", evaluate(inv, heldout)))
            print("  " + show_eval("solutions", evaluate(inv, dom_eval)))
        picked += select(model, cands, b - a)
        if log:
            inv = Inventory(model.chosen)
            print(f"--- + {sum(len(w) for w in picked)} chosen letters ({len(picked)} words; total {model.size()})")
            print("  " + show_eval("general", evaluate(inv, heldout)))
            print("  " + show_eval("solutions", evaluate(inv, dom_eval)))
    return model, picked, heldout, dom_eval


def cmd_select(budget: int) -> None:
    model, picked, _, _ = run_selection(budget, log=True)
    print("\nchosen, in order:")
    print(" ".join(picked))
    print("\nletters:", " ".join(f"{ch}{model.letters[ch]}" for ch in LOW))
    print("below the floor:", [ch for ch in LOW if model.letters[ch] < LETTER_FLOOR] or "none")
    print("capitals:", " ".join(f"{ch}{model.caps[ch]}" for ch in UP if model.caps[ch]))
    print("capitals below the floor:", [c for c, k in CAP_FLOOR.items() if model.caps[c] < k] or "none")


def final_rows(budget: int, target_rows: int) -> list[list[str]]:
    """The word rows of the template: selection, hand-picked additions, then pruning to the page budget.

    To make room for the additions, the statistically chosen words that would be missed least are
    taken out again (only long lowercase words: short words and sentence openers are worth more as
    whole words than their letters say).
    """
    model, picked, _, _ = run_selection(budget, log=False)
    for w in EXTRA:
        model.add(w)
    head = [w for r in pack(ALSO + MUST) for w in r]
    rest = [w for r in pack(picked) for w in r]
    while len(pack(head + EXTRA + rest)) > target_rows:
        w = min(sorted({x for x in rest if len(x) >= 5 and x[0].islower()}), key=model.loss)
        model.remove(w)
        rest.remove(w)
    return pack(head + EXTRA + rest)


def cmd_pages(budget: int, target_rows: int) -> None:
    rows = final_rows(budget, target_rows)
    done: set[str] = set()
    for r in rows:
        for k, w in enumerate(r):
            if w in MARKS and w not in done:
                r[k] = MARKS[w]
                done.add(w)
    print("== W1 | Running text | words")
    for p in PARAGRAPHS:
        print("P: " + p)
    print("\n== W2 | Letters, punctuation, first words | words")
    for i, r in enumerate(LETTER_ROWS):
        print("T: " + " ;; ".join(r.split()))
        if i == 0:
            print("> rows 1-7: single letters, each on its own, about one empty cell apart")
    for i, r in enumerate(PHRASES):
        print("T: " + r)
        if i == 0:
            print("> rows 8-15: short phrases with all their punctuation; quotation marks and the dash "
                  "the way you write them by hand")
    first = ROWS_PER_PAGE - len(LETTER_ROWS) - len(PHRASES)
    for i, r in enumerate(rows[:first]):
        print("T: " + " ".join(r))
        if i == 0:
            print("> from row 16 on: words, with your normal gap between them")
    rest = rows[first:]
    for k in range(0, len(rest), ROWS_PER_PAGE):
        print(f"\n== W{3 + k // ROWS_PER_PAGE} | Words {1 + k // ROWS_PER_PAGE} | words")
        for r in rest[k:k + ROWS_PER_PAGE]:
            print("T: " + " ".join(r))


def manifest_words() -> list[str]:
    sys.path.insert(0, str(ROOT))
    from handwriter.template import load_manifest  # noqa: PLC0415

    out = []
    for p in load_manifest(ROOT / "template" / "manifest.txt"):
        if p.part != "words":
            continue
        for r in p.rows[1:]:
            for c in r.cells:
                out += tokens(c.src)
    return out


def cmd_report() -> None:
    _, domain, heldout = load_sources()
    words = manifest_words()
    inv = Inventory(words)
    print(f"word pages of the manifest: {len(words)} words, {sum(len(w) for w in words)} letters")
    print("  " + show_eval("general", evaluate(inv, heldout)))
    print("  " + show_eval("solutions", evaluate(inv, Counter(domain))))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "stats" and arg:
        cmd_stats(Path(arg))
    elif cmd == "select":
        cmd_select(int(arg or 1000))
    elif cmd == "pages":
        cmd_pages(int(arg or 1035), int(sys.argv[3]) if len(sys.argv) > 3 else 57)
    elif cmd == "report":
        cmd_report()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
