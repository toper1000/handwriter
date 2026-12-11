"""The whole pipeline as a library call: document + page photos -> rendered photos + report."""
from __future__ import annotations

import hashlib
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .compose import Area, Composer, PageLayout
from .document import Document
from .imageio import Photo, load_photo, save_jpeg
from .ink import InkColour
from .layout import WORD_SPACE, WORD_SPACE_RANGE, Hand, MissingGlyph
from .library import Library
from .page import PageGeom, analyze_page
from .preview import lib_colour
from .prose import Prose
from .render import Variation, composite, draw_page, save_like

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out" / "cache"
SLIP_LEVELS = ("off", "few", "more")  # (as ``slips.LEVELS``; that module is loaded only when slips are asked for)
MAX_PAGES = 400  # how many pages a text may take when the photos given are used again and again
ANALYSIS_VERSION = 8  # bump when handwriter/page.py or grid.py change what they return
# Camera matching, calibrated with tools/measure_page.py so that rendered ink measures like the
# writer's real ink on his template pages (taken with the same phone in the same weeks as the
# blank pages).  Real W1-W5, mean (range): stroke width 0.453 mm (0.437-0.469), core amount 1.06
# (0.94-1.15), its 90th percentile 1.90 (1.75-2.03), edge steepness 0.258 (0.246-0.269), blue/red
# 0.534.  The story render measured (soften:gain -> width, core, p90, steepness):
#   0.8:1.12 -> 0.484, 1.21, 1.92, 0.220   (the setting before the geometry fix of 2026-11-26)
#   0.5:1.0  -> 0.437, 1.16, 1.91, 0.239;   0.45:0.95 -> 0.437, 1.11, 1.82, 0.242;   0.3:1.0 -> 0.421, ..., 0.251
SOFTEN = 0.45  # extra blur of the ink in photo pixels
INK_GAIN = 0.97
BLUE_TRIM = 0.96  # rendered ink measured 4 % less blue than real ink (chroma is averaged at stroke edges)


@dataclass
class RenderResult:
    outputs: list[Path] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    overflow: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    pages: list[PageLayout] = field(default_factory=list)
    seed: int = 0
    slips: list[str] = field(default_factory=list)  # every slip of the pen that was added (none unless asked for)
    slips_summary: str = ""
    through: list[str] = field(default_factory=list)  # what shows through the paper where (none unless asked for)
    looped: str = ""  # said when the text took more pages than photos were given and the photos were used again
    filtered: str = ""  # said when the camera filter was on
    deformed: str = ""  # said when every glyph was bent a little (``deform``)
    spacing: list[str] = field(default_factory=list)  # said when the room between words is not the library's own

    def summary(self) -> str:
        out = [f"seed {self.seed}"]
        for p in self.outputs:
            out.append(f"written: {p}")
        names = {"synthesized": "synthesized symbols (not from your handwriting)",
                 "assembled": "words and names assembled from pieces",
                 "resized": "symbols taken from the other size",
                 "stretched": "strokes stretched to fit",
                 "squeezed": "layout",
                 "matched": "ink",
                 "missing": "MISSING"}
        for key, title in names.items():
            items = {k: v for k, v in self.report.get(key, {}).items() if isinstance(v, int)}
            if items:
                out.append(f"{title}: " + ", ".join(f"{k}" + (f" ×{v}" if v > 1 else "") for k, v in sorted(items.items())))
            elif key in ("synthesized", "assembled"):
                out.append(f"{title}: none")
        if self.slips_summary:
            out.append("slips of the pen (added by the program, not part of your text): " + self.slips_summary)
        out.extend(self.through)
        if self.filtered:
            out.append(self.filtered)
        if self.deformed:
            out.append(self.deformed)
        out.extend(self.spacing)
        if self.looped:
            out.append(self.looped)
        for p in self.problems:
            out.append("problem: " + p)
        for o in self.overflow:
            out.append("DID NOT FIT: " + o)
        return "\n".join(out)

    def slips_list(self) -> str:
        """Every slip of the pen that was added, with the line of the solution it stands in."""
        if not self.slips:
            return ""
        return "\n".join(["", "slips of the pen (extra ink; the text itself is written whole):"]
                         + ["  " + s for s in self.slips]) + "\n"

    def pieces(self) -> str:
        """What every assembled word was made of (for the report file): letters, the written word
        they come from, its name, the letters used (counted from 0)."""
        made = self.report.get("pieces", {})
        if not made:
            return ""
        out = ["", "pieces of the assembled words  (letters: written word, its name [letters used, counted from 0]):"]
        for word in sorted(made, key=str.lower):
            for d in made[word]:
                out.append(f"  {word} = {d}")
        out.append("A letter that is badly formed in its written word can be struck off in harvest/badletters.txt (see README).")
        return "\n".join(out)


def page_geometry(path: Path, photo: Photo | None = None) -> PageGeom:
    """Analysis of a target photo, cached by file content."""
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = Path(path).read_bytes()
    key = hashlib.sha1(raw).hexdigest()[:16]
    f = CACHE / f"page_{key}_v{ANALYSIS_VERSION}.pkl"
    if f.exists():
        try:
            return pickle.loads(f.read_bytes())
        except Exception:  # noqa: BLE001
            pass
    photo = photo or load_photo(path)
    geom = analyze_page(photo.rgb)
    f.write_bytes(pickle.dumps(geom))
    return geom


def area_of(geom: PageGeom) -> Area:
    if geom.fold != "right":
        return Area(geom.text_left, geom.text_right, geom.first_base, geom.last_base, geom.start_base, geom.right - 0.25)
    # A left-hand page ends in the fold.  His longest lines end 1.0 to 2.7 cells before it; nothing
    # is ever written into the gutter.  (With the limit 0.6 cell from the edge a tightened line
    # ended 0.3 cell from the fold on the new blank pages - nobody can write there.)
    return Area(geom.text_left, geom.text_right - 0.4, geom.first_base, geom.last_base, geom.start_base, geom.right - 1.0)


def make_hand(lib: Library, rng: np.random.Generator) -> Hand:
    """The writer: real glyphs first, then symbols built from his strokes, words assembled from his words."""
    from .synth import Synth
    from .wordsynth import WordSynth
    words = WordSynth(lib, rng)
    symbols = Synth(lib, rng, words)
    words.symbols = symbols
    hand = Hand(lib, rng, synth=symbols)
    hand.prose = Prose(lib, rng, synth=words)
    hand.words = words
    return hand


def render(doc: Document, photos: list[Path], lib: Library, out_dir: Path, seed: int | None = None,
           name: str = "render", colour: InkColour | None = None, soften: float | None = None,
           var: Variation | None = None, avoid: tuple[str, ...] = (), synth=None, word_synth=None,
           debug: bool = False, slips: str = "off", show_through: bool = False,
           camera_filter: bool = False, deform: float = 0.0, word_space: float = 1.0) -> RenderResult:
    """Render ``doc`` onto the given page photos (in order).  If the text takes more pages than
    photos were given, the photos are used again from the first (``RenderResult.looped`` says so).

    ``word_space``: 1 = the room between words as the library gives it; 1.3 = every typed space
    wider by three tenths, 0.8 narrower by a fifth (``layout.WORD_SPACE_RANGE``).  Other spaces
    move the line ends, so the pages are other pages than at 1.
    ``slips``: "off" (a spotless page, as always), "few" or "more" - words begun and struck out,
    numbers struck out, letters gone over a second time (``handwriter/slips.py``).
    ``show_through``: the writing on the other side of a leaf shows through the paper
    (``handwriter/showthrough.py``); the writing of the page itself is the same with and without.
    ``deform``: 0 = off; 1 = every glyph is bent a little each time it is written, so that no
    two copies of a letter or word are the same (``handwriter/deform.py``); 0.5 half as much, 2
    twice.  Glyph choices, layout and placement are those of the render without it.
    ``camera_filter``: experimental - the ink is sharpened and coloured the way the phone's own
    processing did it to his real ink (``handwriter/camera.py``); what is written, and where, is
    the same with and without."""
    if slips not in SLIP_LEVELS:
        raise ValueError(f"slips: {slips!r} is not one of {', '.join(SLIP_LEVELS)}")
    if not WORD_SPACE_RANGE[0] <= word_space <= WORD_SPACE_RANGE[1]:
        raise ValueError(f"word spacing: {word_space * 100:g} % is not between {WORD_SPACE_RANGE[0] * 100:g} % "
                         f"and {WORD_SPACE_RANGE[1] * 100:g} %")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    loaded = [load_photo(p) for p in photos]
    geoms = [page_geometry(p, ph) for p, ph in zip(photos, loaded)]
    hand = make_hand(lib, rng)
    hand.exclude = set(avoid)
    if word_space != 1.0:
        hand.word_space = float(word_space)
    comp = Composer(hand, rng)
    if slips != "off":
        from .slips import Slips
        comp.slips = Slips(slips, seed, hand)
    res = RenderResult(seed=seed)
    n = len(loaded)
    areas = [area_of(g) for g in geoms]
    try:
        # (more room than the photos give: the same photos again, in order, as often as needed)
        pages, overflow = comp.compose(doc, areas * max(1, -(-MAX_PAGES // max(n, 1))))
    except MissingGlyph as e:
        res.report = hand.report
        res.problems.append(f"cannot write {e.label!r}: it is not in the glyph library and cannot be synthesized")
        return res
    while len(pages) > n and not pages[-1].lines:
        pages.pop()  # (a page beyond the photos given exists only if something is written on it)
    if len(pages) > n:
        res.looped = (f"not enough page photos for the whole text: it took {len(pages)} pages and {n} "
                      f"photo{'s were' if n != 1 else ' was'} given, so the photo{'s were' if n != 1 else ' was'} used again "
                      f"from the first (page {n + 1} is written on the photo of page 1, and so on)")
    res.pages, res.overflow, res.problems, res.report = pages, overflow, list(comp.problems), hand.report
    if comp.slips is not None:
        res.slips, res.slips_summary = list(comp.slips.done), comp.slips.summary()
    if comp.squeezed:
        res.report.setdefault("squeezed", {})["lines tightened at the right edge"] = comp.squeezed
    if hand.usual_spaces:
        res.spacing.append("spaces between words: this library holds no measured ones, so usual widths were taken - "
                           f"{WORD_SPACE[0][1]:g} to {WORD_SPACE[-1][1]:g} cells, mostly about "
                           f"{WORD_SPACE[len(WORD_SPACE) // 2][1]:g}; \"Word spacing\" makes them wider or narrower")
    if word_space != 1.0:
        res.spacing.append(f"word spacing {word_space * 100:g} %: every space between words "
                           f"{'wider' if word_space > 1 else 'narrower'} than the library gives it")
    if colour is None:
        colour = lib_colour(lib)
        colour = InkColour(colour.grid, colour.dens * np.array([1.0, 1.0, BLUE_TRIM], np.float32))
    # a render replaces the pages of an earlier render with the same name (one page then, several
    # now, or the other way round), so that no stale page is left lying next to the new ones
    wanted = {f"{name}{'' if len(pages) == 1 else f'_p{i + 1}'}" for i in range(len(pages))}
    for old in list(out_dir.glob(f"{name}.*")) + list(out_dir.glob(f"{name}_p[0-9]*.*")):
        if old.suffix.lower() in (".jpg", ".jpeg", ".png") and old.stem not in wanted:
            try:
                old.unlink()
            except OSError:
                res.problems.append(f"an older page of this render could not be removed: {old.name}")
    if var is None:
        var = Variation()
        wob = np.asarray(lib.stats.get("word_wobble", []), float)
        if len(wob) >= 30:
            # words sit a little above or below the line of their row; part of that is the slow
            # wander of the row itself, which the renderer draws separately
            sd = 1.4826 * float(np.median(np.abs(wob - np.median(wob))))
            var.word_dy = float(np.clip(np.sqrt(max(sd ** 2 - var.line_wander ** 2, 0.0)), 0.012, 0.05))
    mates: dict[int, int] = {}  # page -> the page on the other side of its leaf (only with show-through)
    if show_through:
        from . import showthrough
        folds = [geoms[i % n].fold for i in range(len(pages))]
        mates = showthrough.leaves(folds)
        res.through = showthrough.describe(folds)
    cam = None
    if camera_filter:
        from .camera import CameraFilter
        cam = CameraFilter()
        res.filtered = "camera filter (experimental): the added ink sharpened and coloured as the phone does it"
    extra = {} if cam is None else {"camera": cam}  # (without the filter: the call of before, argument for argument)
    shapes = None
    if deform and deform > 0:
        from .deform import Deform
        shapes = Deform(deform, seed)
        res.deformed = (f"no two the same: every letter and word bent a little each time it is written "
                        f"(strength {shapes.strength:g})")
    ready: dict[int, tuple] = {}  # pages drawn and still needed: (ink, its colour)

    def drawn(k: int) -> tuple:
        """The ink of page ``k``.  Pages are drawn in their order whatever is asked for first (the
        page behind a leaf is needed before its own turn), so the generator is used as always."""
        while (j := len(drawn.done)) <= k:
            geom = geoms[j % n]
            bounds = (np.floor(geom.left) - 1, np.floor(geom.top) - 1, np.ceil(geom.right) + 1, np.ceil(geom.bottom) + 1)
            bent = {} if shapes is None else {"shapes": shapes.page(j)}  # (without it: the call of before)
            canvas = draw_page(pages[j], bounds, rng, lib.stats.get("ink_peak", 1.8), var, **bent)
            page_colour = colour
            gain = INK_GAIN
            if geom.ink_colour and geom.ink_level and (canvas.data > 0.45).any():
                # writing already on this page: match its colour and darkness
                page_colour = InkColour.from_json(geom.ink_colour)
                ours = float(np.percentile(canvas.data[canvas.data > 0.45], 80))
                gain *= float(np.clip(geom.ink_level / max(ours, 1e-6), 0.7, 1.4))
                res.report.setdefault("matched", {})["ink matched to the writing already on the page"] = 1
            canvas.data *= gain
            ready[j] = (canvas, page_colour)
            drawn.done.append(j)
        return ready[k]
    drawn.done = []

    for i in range(len(pages)):
        photo, geom = loaded[i % n], geoms[i % n]
        canvas, page_colour = drawn(i)
        dbg: dict = {}
        if i in mates:
            # the other side of this leaf shows through: laid UNDER the ink of this page, made
            # with a generator of its own - the writing of the page is what it is without it
            m = mates[i]
            behind = showthrough.through(canvas, geom, drawn(m)[0], geoms[m % n], showthrough.Leaf.of(seed, min(i, m)),
                                         np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x7EAF, 1000 + i]), first=i < m)
            out8 = composite(photo.rgb, geom.grid, canvas, page_colour, SOFTEN if soften is None else soften,
                             dbg if debug else None, under=behind, tint=showthrough.TINT, **extra)
            del behind
        else:
            out8 = composite(photo.rgb, geom.grid, canvas, page_colour, SOFTEN if soften is None else soften,
                             dbg if debug else None, **extra)
        for k in [k for k in ready if k <= i and mates.get(k, -1) <= i]:
            del ready[k]  # (drawn pages are kept only while a page still to come needs them)
        suffix = photo.path.suffix if photo.path else ".jpg"
        target = out_dir / (f"{name}{'' if len(pages) == 1 else f'_p{i + 1}'}{suffix}")
        written = save_like(photo, out8, target)
        if written != target:
            res.problems.append(f"{target.name} is open in another program; the page was saved as {written.name}")
        res.outputs.append(written)
        if debug:
            from .preview import ink_to_rgb
            import cv2
            small = cv2.resize(canvas.data, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            save_jpeg(ROOT / "out" / "debug" / f"{name}_p{i + 1}_ink.jpg", ink_to_rgb(small, colour), 90)
    res.report["seconds"] = {"total": round(time.time() - t0, 1)}
    if res.outputs:
        (out_dir / f"{name}.report.txt").write_text(res.summary() + "\n" + res.slips_list() + res.pieces() + "\n",
                                                    encoding="utf-8")
    if debug and getattr(hand, "words", None) is not None and hand.words.made:
        # every assembled word of this render as it was written, with its pieces
        from .preview import pack_tiles, word_tile
        from .wordsynth import describe_pieces
        sheet = pack_tiles([word_tile(g, colour, 0.6, g.text, describe_pieces(g)) for g in hand.words.made])
        (ROOT / "out" / "debug").mkdir(parents=True, exist_ok=True)
        sheet.save(ROOT / "out" / "debug" / f"{name}_words.png")
    return res
