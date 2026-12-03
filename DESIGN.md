# Design

How the renderer works, stage by stage, and how realism is achieved and checked.
First written after studying the pages; this version describes what is built.

## 1. What the pages show

Measured with the grid detector (1 cell = 5 mm) and by reading every page at full resolution.

**Notebook and photos**

- A5 squared notebook, about 30 × 42 cells per page, red margin line 2 cells from the outer
  edge. The blank photos are a different notebook with a wider margin and a greyer grid.
- Samsung Galaxy S23+, 12 MP, JPEG quality ≈ 94–95, 4:2:0, one cell = 85–100 px. Samples at
  ISO 800 with a hard shadow over the lower third of several pages; inside the shadow the camera
  raises contrast so much that printed lines read three to four times darker than in the light.
- Pages curve near the spine and are shot in perspective: a degree-7 polynomial plus a smooth
  residual fits the grid to 0.3–1.0 px RMS; a homography would not.
- Printed lines: optical density 0.15–0.5. Pen strokes: up to 2.0 in red and green, about 1.3 in
  blue; in four of the eight samples the stroke cores are clipped to black by the camera.
- Writing on the back of the sheet shows through on every sample page.

**The hand**

- Two scripts: formulas in separate print-like symbols slanted about 20°, prose in joined school
  cursive (0.8 cell per letter, word gaps about one cell).
- Baselines sit on printed lines (+0.04 cell, sd 0.09), on every second line; lines with
  fractions or limits take three or four. Lines tilt by about ±0.01 (a quarter of a cell over
  the page width).
- Digits 0.86 cell tall, indices and exponents 0.66. Exponents are raised by 0.6 cell; indices
  of letters hang 0.2 below the line, limits at an evaluation bar 0.8 below.
- Fraction bars overshoot the content by 0.15 cell on the left and hardly at all on the right,
  and tilt upwards by about 3°. Integral limits sit at the lower right and upper right of the sign.
- Long chains are broken after `=`, `+`, `−` with the sign repeated on the next line, which is
  indented by about a cell; a line that is only slightly too long is squeezed in instead.
- Pen: blue-violet ballpoint, 0.43 mm stroke in the photos.
- All eight samples are multivariable calculus: no probability notation, no table, no brace,
  hardly any Greek or capital letters.

## 2. Principles

1. **Real ink first.** A stroke in a render is a photograph of a stroke the writer wrote. Where a
   symbol was never written it is assembled from his strokes by a recipe, and the render says so.
2. **Everything happens on the flat page.** Layout, variation and stitching work in page
   coordinates (cells); perspective, curl and lens distortion are applied once, at the end, by
   the grid mapping, so the text follows the paper.
3. **Ink is an absorber.** Glyphs are stored as an amount of ink; compositing multiplies the photo
   by the ink's transmittance per colour channel, so shadows, light and paper texture run through
   the strokes, and pixels away from ink are untouched.
4. **A pen has one width.** Glyphs are never enlarged or shrunk as pictures. Bars, brackets and
   root signs are lengthened along the stroke; a size change redraws the stroke at its old width.
5. **Variation is structured**: slow drift along the line and down the page, context-dependent
   spacing copied from measured configurations, small independent noise last.
6. **Fail loudly.** What cannot be written stops `check` and the render with a line number. What
   was synthesized, assembled, resized or stretched is listed after every render.
7. **Look at it.** Every claim about realism is checked on images next to the real pages and by
   the same measurements on both.

## 3. Pipeline

```
real pages ──► grid ──► ink layer ──► components ──► alignment (symbol@component) ──┐
                                                                                    ▼
solution text ──► parse ──► check ──► layout (boxes of real glyphs) ◄──────── glyph library
                                         │                                  + word assembly
                                         ▼                                  + symbol recipes
target photo ──► grid, page edges, ──► compose lines on the page ──► draw ink raster (variation)
                 margin, existing ink                                        │
                                                                             ▼
                                             warp to the photo, soften, absorb, encode like the source
```

## 4. From photos to a glyph library

**Grid** (`grid.py`). Fringe analysis: in a density image the printed lines of one direction are
a fringe pattern cos(2π·v). Demodulation with a carrier, a weight mask that excludes ink, phase
unwrapping, a robust polynomial fit and two refinement passes give the page coordinates u, v at
every pixel. No peaks are picked and no lines are indexed, so writing across the lines,
show-through and shadows do not break it.

**Coordinate maps** between page raster and photo are computed on a coarse mesh and brought to
full resolution with a real spline (`grid.upsample_field`) — never with an image-resize kernel,
which bends a linear ramp between the nodes and stretches and squeezes everything drawn through
it (that was the "shaky letters, beaded ink" bug). Pages aligned before that fix
keep their components: they are reproduced on the old raster and carried over to the true one
(`harvest.prepare`, `tools/reprep.py`).

**Ink** (`ink.py`). Paper level by normalised convolution over paper pixels; transmittance;
resampling to the page raster at 128 px per cell. The printed grid is *modelled and subtracted*,
not masked: for every printed line the density profile across it is measured locally on its
ink-free stretches, so a stroke crossing a line stays continuous. Thresholds follow the local
strength of the printed lines, which keeps the extraction working inside camera-boosted
shadows. The red margin line is recognised by its colour and dropped. Result: one number per
pixel — the amount of ink — and a colour curve for the photo (density of each channel as a
function of the amount).

**Alignment** (`harvest.py`, `tools/harvest_cli.py`, `harvest/README.md`). A page is cut into
numbered ink components and line panels. The transcription of every line is written in the
renderer's own notation with component numbers attached (`x@12^{2@13}`); the real parser turns it
into a tree, so every component gets a symbol, a size level and a structural role. A checker
reports unassigned components, double use and syntax, and draws the assignment for review.
Blobs that hold more than one symbol are marked (`X:`) and never become glyphs.

**Library** (`build.py`, `library.py`). For every line the baseline of each row of writing (main
line, numerator, exponent, limit) is fitted to the symbols that sit on it; each glyph is stored
relative to the baseline of its own row, with its page of origin. Outliers are dropped (a
"fraction bar" as tall as a digit) or pulled back (a glyph far from its symbol's usual height).
Ink from different photos is brought to one level, softly focused glyphs are restored, and every
glyph gets a quality score from focus, light and faintness. The same pass measures the writer's
habits: gaps between neighbours by symbol pair and by class, script positions by kind of base,
fraction and limit geometry, line offsets and tilt.

**Template pages** (`rows.py`, `harvest.py`, `tools/template_align.py`). A template page is
photographed with the desk around it and written on every second line, so two things are done
before the ink is divided into components. The fold and whatever lies beyond it are removed (a
dark line running down the page near one side). Then the page is divided into *rows*: the rows
are found from the ink itself, and between two neighbouring rows a seam is drawn from the left
edge to the right one by dynamic programming — it passes below the descenders of the upper row
and above the tall letters of the lower one and crosses ink only where the two rows really touch.
Ink that is surely one row's (just under the upper row, inside the band of the lower one) costs
up to four times as much to cross, so the seam goes to the point of contact instead of cutting a
descender where its ink happens to be thin. A pixel may have two owners (`PagePrep.also`;
`PagePrep.mask` takes both): where a tip ends on a tip the ink the cut itself took (2.5 px)
belongs to both letters, so neither has a notch. But a seam is ONE line across the page, and
where the loop of a «д» closes on a stroke of the row below, a tail passes through a tall loop
or two strokes lie on each other, no line divides the two letters - and ink handed out by a
radius around the cut gives each of them a stub of the other. There every stroke is *followed*
through the place: `harvest/cuts.txt` holds its centre line as a chain of points (`stroke`),
whose first point - on ink that is surely one blob's - says whose it is. Nobody reads a centre
line off a picture to the pixel (and the pages aligned before 2026-11-26 are segmented on the
old raster, up to five pixels beside the true one), so the line is moved onto the middle of the
ink wherever the stroke runs alone, and its width is measured there (`harvest._trace`); through
the place itself the points stand as written. The ink within a stroke's width of its line is
that blob's, ink within the width of two lines is shared, the soft rim goes to the nearest
line (`harvest._own_strokes`). Every touching place of a page is listed and drawn by
`tools/seam_audit.py` - and shown once more, large, as each row's ink ALONE, which is how the
words will be cut out and the only view on which a stub shows (17 places on the five word
pages, ten of them with stroke lines); `tools/seam_zoom.py` is the view the lines are read
off. Because the text of every row is known, the alignment is
*proposed* by the program (components ordered along the row in an upright frame and distributed
over the row's words by widths and gaps; marks take their strokes by shape) and then checked and
corrected by eye; the result is an ordinary alignment file. Crossed-out words are junk.

**Letter cuts** (`wordcut.py`, `tools/word_sheets.py`, `harvest/CUTS_REVIEW.md`). Each written
word is de-slanted; dots, bars and apostrophes are set aside. Where one letter ends and the next
begins is forced alignment with the known text: every letter of the alphabet has a *template* —
what its ink looks like on average, learned from the words themselves — and the cuts of a word
are the ones for which every piece looks most like its letter, has a plausible width, and whose
boundaries pass through as little ink as possible. Templates and cuts are refined in turns; a
word is always measured against templates built without it. Every cut was then checked by eye on
sheets (about one word in five needed a correction); corrections live in `harvest/wordcuts.txt`
and anchor the templates. Each letter keeps a number saying how unlike its template it is.

**Word assembly** (`wordsynth.py`). A word that was never written is covered with runs of
consecutive letters taken from written words (unit selection). What decides which runs are taken
is how they meet:

- Every boundary between two letters of a written word is classified from the ink: a *join* (one
  thin stroke runs across; its extent and the height of its centre line are measured), a *lift*
  (no ink joins the letters; the gap is measured) or *fused*. After у, д, з the join is the stroke
  that comes back up from the loop under the line.
- Which ink belongs to which letter is not decided by a vertical line: the boundary is a
  cheapest path around ink, the loop of a descender belongs to
  the letter it hangs from wherever it swings, and so do flags and roofs above the small letters
  and the dots, bars and apostrophes. Only ACROSS the joining stroke itself the boundary is a
  straight cut down the column of the reviewed cut - the same line from which the stroke is
  rewritten when a piece is used; a path that started in the middle of the stroke left a steep
  stroke sideways, and the wedge between the two lines was a white slit in one piece and a
  speck in the other. The pale edge of a stroke along a boundary goes with its stroke.
  Ink is never taken from a letter because it touches the
  next one through the joining stroke (that is how every letter meets the next), and a stroke
  that only dips under the line on its way to the next letter hangs from neither.
- The connection of a letter that is left along the line begins at the foot of its last stroke
  (the stem itself is the letter). Two runs are joined inside their joining strokes, at a column
  where both strokes pass at the same height with the same direction, and cross-faded over a
  few pixels there: the line of ink is continuous without stretching anything. Two strokes that
  never pass at one height (one runs along the line, the other came over from the top of an «о»)
  are not joined at a made-up height: the right letter is met without its old stroke, at the
  end of the left one. A run that ends with a lift is followed at the distance the writer
  leaves between those two letters; a letter cut out of ink it shares with its neighbour is
  followed directly. Two pieces whose ink would lie on top of each other are never written
  (that pair is banned and another way is looked for).
- A run cut out of the middle of a word that begins or ends the new word must begin and end as
  his words do: they begin with the body of the letter (only л, м, я with a hook from the line;
  в, е with their own first stroke) and end low. Only what is KNOWN to be the old joining
  stroke is taken away: at the start, the stroke the boundary was traced along (one thin run
  of ink per column), up to where the letter's body begins - the first column with two runs;
  at the end, the stroke that left the letter is followed back from the cut, column by column
  for as long as it is one thin stroke coming down, and taken away above a third of a
  letter's height - above the line where it comes up from the loop of a у, д, з - with a soft
  end. A stroke that is cut off (a word end, a letter met without a stroke of its own) also
  ends before it runs into the foot of its old neighbour, and what hangs under the line at the
  start of a piece cut out after a у, д, з is a stub only if it hangs deeper than feet go.
  Finding the stroke by walking into the piece from its
  outermost ink took a letter's own first or last stroke for a joining stroke one time in
  ten (notches in о, ц, с, р; the «м» of «Протягом» gone). And as a net under all rules of
  this kind: a piece in which a letter keeps less than about half of its own ink is not
  written - another way to make the word is looked for.
- An apostrophe between two pieces stands free: it is put where neither neighbour has ink at
  ITS height (a tall «в» leans over the gap, a «я» begins with a stroke from above), with air
  on both sides, and the letters move apart as far as that takes; the search prefers letters
  that leave it room. A mark that would touch a letter after all is not written and the word
  is refused: an apostrophe that cannot be told from the letters is an apostrophe left out.
- The search (dynamic programming with a beam) prefers long runs, runs whose neighbours in the
  source are the letters — or at least the kind of letter (oval, hook, top stroke; high, loop or
  base exit) — they get in the new word, joining strokes that come from and go to the same
  heights, letters that look like their template, the template over the sample pages, and it
  does not break pairs the writer always joins or join pairs he never does.

- The thin stroke a written word begins or runs out with is a joining stroke with one end in the
  air: inside a new word it joins like any other. Where the loops of two neighbouring letters
  have run together under the line the source word is not taken apart; a dotted letter found
  without its dot is not reused; pale, smeared letters (near the fold, retraced) cost more; and
  single letters can be struck off by hand (`harvest/badletters.txt`).

Letters written on their own (the alphabet rows) serve as one-letter words and symbols.

**Symbols that were never written** (`synth.py`). Recipes built only from real glyphs: turned,
mirrored, cropped, overlaid (∞ is an 8 on its side, a brace is two integral-shaped strokes, P is a
stem with a mirrored c, Σ is a turned `<` between two bars). Size changes keep the pen width.

**Sources and priority.** template > sample > synth; a better source hides a worse one per symbol
(a symbol the template holds fewer than four times is used together with the sample instances:
a bracket that happens to stand on a page of words does not push out the many real ones).
Spacing habits between words come from running text only, not from the template's word lists.

## 5. From a solution file to a photo

**Format and check** (`document.py`, `mathparse.py`, `inline.py`, `check.py`): see `FORMAT.md`.
All problems of a file are reported, not just the first.

**Formula layout** (`layout.py`). Recursive boxes of placed glyphs. Every distance is drawn from
the measurements — a random real configuration, not an average — with a line-level tightness that
drifts. On top of the sampled gaps the ink of a symbol is never allowed to run into the ink
before it (row-wise ink profiles), which also lets an integrand slide in between the limits of an
integral, as on the real pages. Brackets grow only around tall content, by stretching a real
bracket along its stroke.

**Page composition** (`compose.py`). Baselines on printed lines two cells apart - of every
line, also one with fractions (its words on the line, the bar in the middle of the row above);
a line moves further down, by whole rows, only when its ink would run into the line above
(letters may interleave, structures may not). No line begins with a dash. How far a line sits from its printed line and how much it tilts is drawn per line from
what the writer's pages show (running text and formula lines apart, the offset holding at the
middle of the line); every word stands on its own feet (`glyphops.feet_row`: the level the lowest fifth of its columns reach) and the renderer
adds the scatter of words around their row. Prose is broken between words and never squeezed; the first line of a paragraph can be
indented the way the writer starts one. Formulas are broken after `=`, `+`, `−` with the sign
repeated and the continuation indented; a slightly long formula line is squeezed at its end.
Tables are ruled with the writer's long strokes. Writing starts below existing ink and continues
on the next photo.

**Prose** (`prose.py`, `wordsynth.py`, `compose.py`). A word he wrote as a whole is used as a
whole, but the same instance rests about a page before it returns; in between, and for every
word he never wrote, the word is assembled from pieces of his words. What stands inside running
text is chosen for text: brackets of the size and roundness he gives them there, digits and
symbols that stand on the line, small formulas kept in one piece. What
continues on the next photo is broken again for the width of that page.

**Slips of the pen** (`slips.py`; only on request: `--slips few|more`, the window's "Slips").
While a line of a paragraph or a row of a formula is laid out, a word begun and struck out is
put in front of a word, a wrong number struck out in front of a number, and words, letters and
digits are gone over a second time (a second pass a pixel or two beside the first). The
strokes are ribbons of his ink (`graph.Pen`); how often is drawn from waiting times with a
generator of its own. Nothing of the text is changed; signs are never struck and nothing is put
under a cross. Off - the default - no line of the module runs and a page is byte for byte the
page of before.

**Show-through** (`showthrough.py`; only on request: `--show-through`, the window's "Paper").
A right-hand page directly followed by a left-hand page is the front and the back of one leaf.
The ink of the other page - as it was drawn - is mirrored so that the red margin lines of the
two sides lie on each other (`showthrough.register`; the fold is known to a cell or two only),
at the height at which both pages end, with a small miss of the leaf's own, weighted by how firm each stroke
is, softened a little, broken up by the unevenness of paper, kept to the paper of the page and
multiplied into the photo UNDER the ink as a neutral grey of the density measured on his pages
(`render.composite(under=...)`). Pages are drawn in their order whatever is needed first, the
layer has a generator of its own: the writing of a page is the same with and without.

**Camera filter** (`camera.py`; experimental, only on request: `--filter`, the window's
"Filter"). In `render.composite`, after the ink has been turned into transmittance: the ink is
laid on at 0.91 of its density, then - in sRGB, as a phone works - the LUMINANCE of what the ink
changed is sharpened (unsharp masks of 1.2 px and, faintly, 6 px in a photo of 87 px per cell)
and its colour scaled by 1.17. Fitted until edge steepness, the foot of strokes, the spread and
grain of stroke cores and their colour measured as on the real template pages.

**No two the same** (`deform.py`; only on request: `--deform [STRENGTH]`, the window's
"Letters" with its slider). The same glyph is the same pixels wherever it is put, and moving,
turning or resizing it as a whole (`render.Variation`) leaves its shape. For every placement
one displacement field is drawn over the whole glyph: smooth curves ALONG it (through random
knots about a letter apart - no wave that repeats) for a local stretch (the two ends of a long
glyph pinned: a word keeps its length), a local lean (x moves with the height over the line),
a local height (about the line), an unevenness of top against foot, and a hair of "sit". The
field is continuous, so strokes that meet still meet - nothing is pinned at the seams and
nothing can tear there. It is not applied and then stamped: `render._stamp` reads the glyph
THROUGH it in the one bicubic resampling it does anyway (`cv2.remap` instead of
`cv2.warpAffine`; a field of zero gives the same patch), so the ink is as sharp as without.
Own generator per page (`Deform(strength, seed).page(j)`): choices, layout and placement are
those of the page without the option. Bent: words, letters, digits, signs; not drawings,
underlines, strokes stretched to fit, long bars. Amounts are a small part of what his own
instances of a letter differ by.

**More pages than photos** (`pipeline.render`). The photos are used again from the first, in
order; the result says so.

**Target page** (`page.py`). Paper edges from where the printed lines end, the margin line from
its colour, the side of the fold, the writing area, existing writing (and its colour and
darkness, which new ink is matched to).

**Ink onto the photo** (`render.py`). The page is drawn as an ink-amount raster with slow drifts
of baseline, size, slant and pressure along each line and down the page; a glyph instance used
again is deformed more. The raster is carried to the photo through the grid mapping, softened to
the sharpness real ink has in the writer's photos, turned into transmittance by the ink's colour
curve and multiplied into the photo in linear light. The result is encoded once with the source's
quantisation tables, chroma subsampling, EXIF and colour profile.

## 6. How realism is verified

1. **Re-synthesis**: the text of a real page is rendered and placed next to the real page
   (`tools/compare.py`), full page and strips at equal scale.
2. **Measurement**: `tools/measure_page.py` measures stroke width, ink density, colour, edge
   steepness, baseline offsets and line pitch from a photo, real or rendered, with the same code.
   The softening and gain of the compositor are calibrated on these numbers (on the template
   pages, which were photographed like the blank pages).
   `tools/line_audit.py` does the same for where the writing sits: feet of the letters against
   the printed lines, per row a robust level and tilt, for a real page or a render.
   `tools/stage_check.py` shows one written word after every stage of the pipeline — the tool
   to use when the ink of every letter looks wrong in the same way.
3. **Blind test**: `tools/blind_set.py` composites untouched ink layers of real pages and renders
   onto the same blank paper and shuffles crops; a fresh judge who knows nothing about the pipeline
   says which are generated and why (formulas, and separately running text).
4. **Hold-out**: `tools/holdout.py` builds the library without one real page, writes that page's
   text and puts the result next to the page — what the tool does with words it has never seen.
5. **Proofreading**: a reader who is given only the rendered pages and the text they should
   show reports every word, digit and mark that reads as something else.
6. **By eye** at every step: `tools/try_words.py` (assembled words with the pieces they were made
   of), `tools/word_pieces.py` (which ink belongs to which letter, how letters meet).

## 7. Limits of the present library

Letters, words and punctuation come from the five word pages of the template; formulas still
come from eight pages of one subject.
