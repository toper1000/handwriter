# Handwriter

Writes a text - a math solution, a letter, anything - onto a photo of a squared-notebook page
**in your own handwriting**. The ink is taken from photographs of your real writing: nothing is
drawn with a font or a generative model, and the result is a photo of your page with your pen's
ink on it, following the printed lines, the curl of the paper and the light of the photo.
Everything runs locally and offline, on an ordinary computer (no GPU).

It was built for Ukrainian text with mathematics (probability and calculus solutions): joined
handwriting, digits, Latin and Greek letters, fractions, roots, integrals, sums, limits, systems,
tables and simple graphs.

## What you need

- Python 3.12 or newer (developed on 3.14, Windows 11; Linux and macOS should work).
- A squared notebook (5 mm cells), the pen you normally write with, and a phone camera.
- About an hour and a half to copy the template pages by hand - once. That is where the program
  gets your letters from.

## Quick start

**Windows.** Install Python 3.12 or newer from [python.org](https://www.python.org/downloads/),
get the project (`git clone https://github.com/toper1000/handwriter.git`, or *Code > Download ZIP*
on that page, unpacked) and double-click `Handwriter.bat`. The first time it sets the program up
by itself: it tells you what it is about to do, makes the folder `.venv` in the project folder and
downloads the packages named in `requirements.txt` into it (about 350 MB, a few minutes). Then
the window opens; every later start opens it at once.

**By hand** (Linux, macOS - or Windows, if you prefer):

```
git clone https://github.com/toper1000/handwriter.git
cd handwriter
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     (Windows)
.venv/bin/python -m pip install -r requirements.txt         (Linux, macOS)

.venv\Scripts\python -m handwriter gui                      (Windows)
.venv/bin/python -m handwriter gui                          (Linux, macOS)
```

All commands below are run from the project folder with that Python. Nothing else has to be
installed, and no script has to be run by hand: everything is done from the window.

## From blank pages to pages in your hand

The first time, the window says **Handwriting: no library yet**. Press **Libraries...** - that
window has everything, and its first tab (*How to*) explains each step where you need it.

1. **New...** - give the library a name (yours).
2. **Tab *Pages*.** Pick a template page: the picture shows what to write, row by row. Copy it
   into your notebook as you would write a page you hand in - normal speed, normal size, joined
   as usual. The pages W1-W5 (letters and words, about 30 minutes) are enough for ordinary text;
   A1-A8, F1, F2 (about an hour) add digits, symbols and formulas. You can add pages later.
3. **Photograph** each page (ordinary photo mode, no flash, the whole page, even light - the tab
   *How to* has the list) and give the photos to their pages: **Add photo...**, or **Add
   several...** if you named the files `W1.jpg`, `A3.jpg` ...
4. **Analyse all new.** The program finds the grid, the ink and the rows of every photo (about a
   minute per page) and works out which ink is which letter.
5. **Tab *Rows*:** the rows it is not sure of. Each is shown with every letter, word or symbol
   in its own colour, and a line over it says what the program doubts. A row that is right as
   it stands: press *This row is right* (a doubt is only advice - the row is used either way).
   Where you crossed something out or wrote something else than the
   template, type what is really there (or *Leave this row out* - on a row that is left out the
   same button says *Use this row again*); a piece of ink in the wrong
   colour is moved with a click and Ctrl+click. A letter that got no ink at all is picked by its
   name in the strip under the picture; two things that touch and came out as one piece of ink
   (a dot of the row below sitting on a letter) are separated with *Cut ink*: draw a line
   through the place, or around the part.
6. **Build library** (a minute or two), then **Write with this library**.
7. Back in the main window: paste a text, add photos of **blank pages of the same notebook**
   (photographed the same way), press **Render**.
8. Something on the page looks wrong? On the *Result* tab tick **Inspect** and click the letter:
   the program shows which of your glyphs it is, or which pieces a word was put together from,
   with a button to stop using it. The tab *Glyphs* of the Libraries window shows every glyph
   of the library for the same purpose: *Do not use*, *Letters...*, *Show its row* - and the ink
   of a glyph can be mended there: *Draw ink* draws what is missing with the glyph's own ink,
   *Erase ink* rubs out what does not belong to it, with Undo / Redo, in a picture you can zoom
   and move; *Save* puts it into the library at once.
   *Letters...* shows a written word with every letter's ink in its own colour and the places
   where it is cut as lines you can drag: a word you never wrote is put together from such
   letters, so a badly cut one shows in other words. A cut you save counts at once (no *Build
   library*): the window you came from shows the word as it will now be written, and a page
   rendered again with the same seed is written from the same pieces, with the letter cut
   where you put it.

**How good the first result is.** Honestly: the automatic analysis gets most of a page right,
not all of it. On the author's own pages, analysed with no help, about half of the rows (six
symbols in ten) came out exactly as after careful correction by hand; of the rest, the program
flagged most itself, but not all. A
library built without looking at the flagged rows writes readable pages in your hand with a
visible mistake every few lines (a word taken from a crossed-out word, a wrong letter). Half an
hour in the tabs *Rows* and *Glyphs* removes most of them, and *Inspect* removes the rest as you
meet them. The program was tuned on one person's joined, right-leaning handwriting of ordinary
size; writing that is very different (printed letters, upright, very large) will need more of
that care.

**After an update of the program.** A page that was analysed keeps the rows and pieces of ink
it was divided into - everything you corrected on it refers to them - so a newer version does
not change it by itself. To have a page divided anew (pages of symbols analysed before
12 December 2026 could come out with a row of integrals or sums cut in two, or with a row of
nothing but the tails of the row above), give it its photo again with **Add photo...** and
analyse it: your corrections of that page are gone with the old division; rows you had left out
stay left out until you press *Use this row again*.

**Several libraries.** Every library is one folder, `libraries/<name>/` (photos, what was found
on them, your corrections, the built glyphs). The Libraries window lists them; *Write with this
library* chooses the one the main window (and the command line) uses. To move a library to
another computer, copy its folder. *Delete* only moves it to `libraries/.trash/`.

## The window

One window for the whole job. At the top right: **Handwriting** - the library that is written
with - and **Libraries...** (make, choose, check and correct libraries: see above). Left: the text of the solution - open or paste it, **Check** (F5)
lists its problems with their line numbers (click one to jump to the line). **Copy converter
prompt** puts [CONVERTER_PROMPT.md](CONVERTER_PROMPT.md) on the clipboard: give it, with your
solution, to any AI model and paste the answer here. Right, tab *Pages*: the photos of the pages
to write on, in order; the name of the result, the seed (empty = a different page every time;
after a render the field holds the seed that was used, so the same page can be written again)
and the folder to save to; **Slips** - whether the page gets slips of the pen (see below; "none"
unless you choose otherwise); **Paper** - whether the writing on the other side of a leaf shows
through (see below; off unless you tick it); **Filter** - the experimental camera filter (see
below; off unless you tick it); **Letters** - "no two the same": every letter and word bent a
little each time it is written, with a slider for how much (see below; off unless you tick
it); **Spaces** - a slider that makes the room between words wider or narrower (see below; 100 %
= as it is); **Render** (F9) takes about a minute per page. If
the text takes more pages than you gave photos, the photos are used again from the first, and
the window says so. Tab *Result*: the
written pages (wheel = zoom, drag = move, double click = whole page); with **Inspect** ticked, a
click on a letter shows where it comes from and lets you stop it being used. Tab *Report*: what was not
taken from your handwriting as it stands - built symbols, words put together from pieces - and
anything that did not fit. The window remembers the last solution, pages and folder.

Everything below does the same from the command line.

## Rendering a solution

1. Write the solution as a text file in the format of [FORMAT.md](FORMAT.md) — or give
   [CONVERTER_PROMPT.md](CONVERTER_PROMPT.md) plus your solution to any AI model and save its answer.
2. Check it:

   ```
   python -m handwriter check input/solutions/my.txt
   ```

   Every problem is listed with its line number. The last lines say which symbols would be
   synthesized and which words would be assembled from pieces.
3. Render it onto one or more page photos (blank or partly written; they are used in order):

   ```
   python -m handwriter render input/solutions/my.txt --page input/blank/blank-1.jpg --page input/blank/blank-2.jpg
   ```

   (`python -m handwriter --library NAME render ...` writes with another library than the one
   chosen in the window; `python -m handwriter libraries` lists them.)
   The result goes to `out/renders/<name>.jpg` (`_p1`, `_p2`, … for several pages) at the size,
   JPEG settings and EXIF data of the source photo, with `<name>.report.txt` next to it.

   - `--seed N` reproduces a render exactly; without it every render is different.
   - `--slips few` or `--slips more` adds slips of the pen (next section); without it the page is spotless.
   - `--show-through` lets the writing on the other side of a leaf show through the paper (see below).
   - `--filter` switches the experimental camera filter on (see below).
   - `--deform` (or `--deform 0.5` ... `--deform 2`) bends every letter a little each time it is written (see below).
   - `--word-space 130` makes the room between words wider (80: narrower; 50 to 200 per cent of what it is - see below).
   - `--name NAME`, `--out FOLDER` choose where the result goes; `--debug` writes the ink layer to `out/debug/`.
   - Writing starts below anything already written on the page.
   - If the text takes more pages than photos were given, the photos are used again from the
     first, in order (two photos: page 3 is written on the first photo again, page 4 on the
     second ...). The report - and the window, in a message - says that this happened.

### Graphs

A solution may hold drawings: a block `[graph]` … `[end]` describes axes, curves by their
equations, straight segments, hatched regions, points and the numbers on the axes
([FORMAT.md](FORMAT.md), "Drawings"). The program draws them by hand on the printed lines of the
page. The ink of every stroke is cut from your own long strokes (fraction bars); the numbers and
letters are your glyphs. No page of yours holds a drawing, so HOW you draw (how straight, which
arrowheads, how you hatch) is the program's guess — every drawing is listed in the report.

```
python -m tools.graph_sheet input/solutions/my.txt     all drawings of a file on one sheet (out/sheets/graphs_my.png)
```

### Slips of the pen

A page you write is not spotless, and a rendered page was. On request the program adds what your
own pages have:

- a word begun and struck out in front of the word (two to five letters, a letter left out,
  now and then the whole word), under one firm stroke or two;
- a wrong number struck out in front of the right one (several digits under a stroke through
  the middle; a single 3, 5 or 8 under one long slanting stroke);
- a word, a few letters of it, a digit or a letter of a formula gone over a second time - broader and darker.

Window: **Slips** = *none* / *a few* / *more*. Command line: `--slips few` / `--slips more`.
"A few" is under one crossing and about two places gone over per page of solutions, "more" is two
to three crossings and four to five such places (the author's template pages of words have about
three crossings each). It is **off unless you ask for it**, and off means off: the page is exactly the
page the same seed gave before.

Nothing of your text is changed: what is struck out is extra ink, and the word or number it
belongs to follows whole. Signs are never struck (a stroke through «−» is a «+»), nor headings,
tables and drawings; nothing is put under a cross of two strokes (it hides what is under it and
reads as «×»). Where and what is the program's choice (it is not part of the solution
format); every slip is listed in the report with the line of the solution it stands in. The
strokes are cut from your fraction bars; the shapes follow the crossings on your pages.

```
python -m tools.slip_sheet [FILE] [--every 5]     many slips at once on white paper, to look at them (out/sheets/slips_<name>.png)
python -m tools.slip_sheet FILE --level more      what one page of that level would get
python -m tools.slip_sheet FILE --level more --proof --seed N    every crossing of the whole document, one tile each
```

### Writing that shows through the paper

In a notebook written on both sides, the writing on the back of a leaf is seen faintly from the
front: mirrored, grey, soft. Window: tick **Paper: writing shows through from the other side of
the leaf**. Command line: `--show-through`. It is **off unless you ask for it** (off: the pages
are exactly the pages of before), and with it on the writing of every page itself is the same
writing - only what is behind it is added, under the ink.

Where: the two sides are laid on each other by their red margin lines (printed at the same
place on both sides of a leaf), so what begins a cell after the line on its own page begins a
cell before the line seen from the other side.

Which pages: a leaf has a right-hand page in front and a left-hand page behind. Give the photos
in the order of a notebook - left, right, left, right ... (or right, left, right ...) - and
every right-hand page shows the left-hand page after it, and that page shows the right-hand page
before it. A first left-hand page has nothing behind it that belongs to the text, and neither
has a last right-hand page. Photos in another order: only a right-hand page that is directly
followed by a left-hand page is taken as one leaf; two left-hand or two right-hand pages in a
row cannot be the two sides of anything, nothing shows through between them, and the report
says which pages those are.

How it looks was measured on the author's photos: a homework page whose back is written and
shows through all over it, and the back of the leaf of a template page seen in the photo of the
next one. There the other side is a neutral grey - also under the blue pen - at 4-7 %
of the density of the ink, firm strokes more than light ones, in patches.

### The camera filter (experimental)

A phone does not store what its sensor saw: it sharpens the picture and makes its colours a
little fuller. The paper of your page photos has been through that; the ink the program lays on
them has not. Measured in the pixels of the author's photos (written template pages against
rendered pages, same notebook, pen and phone), rendered ink had softer edges, no deep darks in
the middle of the strokes and a greyer blue than real ink.

Window: tick **Filter: camera filter**. Command line: `--filter`. With it the added ink gets
what the phone would have done to it: its edges are sharpened at the scale of a pixel, its
colour is made fuller, and the paper right beside a stroke comes out a touch brighter, as it is
beside real strokes. Afterwards the numbers that were measured come out within the range of the
real pages (of that phone - yours may treat a picture differently). **Off unless you ask for it** (off: the pages are exactly the pages of before);
on, what is written, where, and every stroke of it are the same - only how the ink is laid into
the photo differs, and pixels that no ink comes near are the photo bit for bit.

It is an experiment: one switch, no settings. If it is not liked it can be taken out without
touching anything else (`handwriter/camera.py`, one argument of `render.composite`).

### No two the same

Your library holds a handful of instances of every letter and one or two of most words, and a
word that has to be put together is put together from the same pieces whenever the same choice
comes up. So the same word twice in a paragraph, or the same letter right under itself on the
next line, can come out identical to the pixel - which no hand does.

Window: tick **Letters: no two the same** and set the slider beside it (0.25 = slight, 1 =
usual, 1.5 = strong, 2 = very strong). Command line: `--deform` (strength 1) or `--deform 0.5`, `--deform 1.6` ...
With it every glyph - a word, a letter, a digit, a sign - is bent a little each time it is
written, never twice the same way: a little wider here and narrower there along its length,
leaning a little more here and less there (so a letter is also squeezed more at its top than
at its foot, or the other way round), a little taller or lower measured from the line it
stands on, its upper part stretched a little more or less than its lower part. Each letter of
a word and each piece of an assembled word gets a deformation of its own.

- **Joins stay whole.** The bending is one smooth, continuous field over the whole glyph, not
  a separate push for every letter: two strokes that meet before meet after, wherever they
  meet, and a dot stays over its letter. A word keeps its length and stands on its line.
- **The ink stays ink.** A glyph is put on the page by one resampling anyway; the bending
  rides in that same step, so the strokes are exactly as crisp as without it (measured: edges
  0.97-1.03 times as steep).
- **Your library is not touched**, and what is written where is the page without the option:
  the same glyphs are chosen and the same layout made (the option has a random generator of
  its own). The same seed and strength give the same page again.
- **Off unless you ask for it**, and off means off: the pages are exactly the pages of before.
- Not bent: drawings, underlines, fraction bars and brackets stretched to fit, long strokes -
  they have to end where they end.

How much is right is a matter of taste - that is what the slider is for. At 0.5 two copies no longer coincide
anywhere but side by side you tell them apart only when you look for it; at 1 the differences
in slant, spacing and height are there to see; at 1.5 to 2 they show at a glance. All of it is
inside what a writer's own instances of a letter differ by (about a fifth in width, several
degrees in lean, measured on the author's pages), and two fresh readers found nothing wrong with any copy at
0.5 or at 1. Whatever the slider says, no part of a glyph is stretched by more than a fifth or
leant by more than about six degrees - beyond that the grain of a stroke shows as streaks and
tall letters look pulled.

```
python -m tools.deform_sheet телевізорів Відповідь 5      the stored glyph, five bent copies, two of them laid on each other (out/sheets/deform_<name>.png)
python -m tools.deform_sheet --strength 1.5 --copies 3 менша
```

### The room between words

How much room stands between two words is the writer's habit. When a library is built, the
room between the words of its pages of running text is measured, and a render draws every
space from those measurements: no two alike, one line a little closer as a whole, the next a
little wider. The word lists of the template are not counted - there you are asked to leave
about a cell, which says nothing about your habit. So a library made from the template pages
alone holds no word spaces of its own, and the program takes usual ones: between 0.5 and 1.3
cells (a cell is 5 mm), most of them a little under one cell, spread the same way. The report
says so when it happens.

Window: **Spaces** - the slider makes every space wider or narrower: 100 % is the room as the
library gives it (or the usual room), 130 % every space wider by three tenths, 80 % narrower by
a fifth; from 50 to 200 %. Command line: `--word-space 130`. It changes every space that is
typed in a line of text - between words, after a comma or a colon, before and after a formula
inside a sentence - and nothing else: not the room inside a formula, not the letters of a word.
**At 100 % the pages are exactly the pages of before.** At any other setting the lines end at
other words, so the whole text is laid out anew. The report names the setting when it is not
100 %.

### The report

After every render (and in `<name>.report.txt`):

- **synthesized symbols** — symbols that do not exist in your handwriting and were built from
  your strokes by a recipe. They are my guess at how you would write them.
- **words and names assembled from pieces** — words you never wrote as a whole.
- **symbols taken from the other size** — an index-size symbol made from a full-size one or the
  other way round (redrawn with the same pen width).
- **strokes stretched to fit** — bars, brackets, root signs lengthened along themselves.
- **slips of the pen** — only if you asked for them: how many, then each of them with its line.
- **writing shows through the paper on pages …** — only if you asked for it: which pages were
  taken as the two sides of a leaf (and which could not be).
- **camera filter** — only if it was on.
- **not enough page photos** — the text took more pages than photos were given and the photos
  were used again from the first.
- **DID NOT FIT** — what could not be written at all; **problem** — anything else you should look at.

## Inside a library

Everything above is done from the window. This part is for looking closer, and for the tools the
author's own library was made with; they all work on the library that is in use (`--library NAME`
for another).

A library is the folder `libraries/<name>/`:

```
library.json     its name, when it was made
photos.txt       which photo is which written page;  photos/  the photos
harvest/         what is written where on every page (<page>.txt: symbol@pieces of ink) and every
                 correction: hints/ (rows as really written, rows left out), exclude.txt (glyphs
                 not to be used), badletters.txt (letters not to be reused), wordcuts.txt (where
                 words are cut into letters), cuts.txt (touching ink separated by hand), edits/
                 (the ink of a glyph edited in the window: its picture now and as written)
cache/           the prepared pages (ink, numbered pieces): the numbers in harvest/ refer to them
library/         the built library the renderer loads: index.json, ink.npz (and edited.npz once
                 the ink of a glyph was edited in the window)
```

The built library is always made anew from the photos and the files in `harvest/`:

```
python -m handwriter build        rebuild the library from its harvest/ files (the window: Build library)
python -m handwriter sheets       contact sheets -> out/sheets/
```

- `out/sheets/harvest_NN.png` — every harvested glyph by symbol, with its id.
- `out/sheets/words_NN.png` — every harvested word; `out/sheets/cuts_NN.png` (from
  `python -m tools.word_sheets`) — where each word is cut into letters.
- `out/sheets/synth_NN.png` — every synthesized symbol next to real glyphs of yours.
- `python -m tools.try_words слово ще-одне` → `out/sheets/try_words.png`: how words that you
  never wrote come out, with the pieces each was assembled from (`--real` adds your own
  writing of a word where there is one).
- `python -m tools.word_pieces слово` → `out/sheets/word_pieces.png`: which ink of a written
  word the program takes for which letter, and how neighbouring letters meet (joined, pen lifted).

Sources have a fixed priority: **template > harvested from sample pages > synthesized**. A symbol
that exists from a better source is never taken from a worse one, so glyphs from the handwritten
template will replace the synthesized and harvested ones as soon as they exist.

### Removing a bad glyph

Find its id on a contact sheet, then

```
python -m tools.exclude 1234 -m "reads as a bracket"
python -m handwriter build
```

This adds the glyph (by where it came from, which is stable) to the library's
`harvest/exclude.txt` - what *Do not use* in the window does.

### Mending the ink of a glyph

A glyph that came out of its page damaged - a tail cut off where two rows touched, a stroke of
the next letter hanging on, a speck - is mended in the window: *Libraries...*, tab *Glyphs*, pick
the glyph (or, from a rendered page: *Inspect*, click it, *Show it among the glyphs*). Its picture
on the right can be zoomed with the wheel and moved (right button, or the left one with the tool
*Move*).

- *Draw ink*: the left button draws. What is drawn is not a line of a paint program: it is
  made of the glyph's own strokes (clean stretches of them, laid along the way of the mouse),
  so it is as wide, as dark and as grainy as the ink beside it. A stroke that begins on ink goes
  on from it without a blob; one that begins on paper begins like a pen put down. A glyph with
  too little stroke of its own - a dot, a comma - borrows from the glyphs written next to it on
  its page, then from the long strokes of the library. The slider makes the pen thinner or thicker.
- *Erase ink*: the left button rubs ink out; the slider sets the size of the eraser.
- The picture changes under the mouse. *Undo* / *Redo* (Ctrl+Z, Ctrl+Y) go back and forward step
  by step; *As written* is the glyph as its page gave it.
- *Save* (Ctrl+S) records the ink in `harvest/edits/` of the library and puts it into the built
  library at once - no *Build library*; the next render writes with it. A later build applies
  the same edit again (if the page was analysed anew and the glyph is cut out of it differently,
  the build says that the edit no longer fits).

The box of the glyph follows its ink: a letter from which a neighbour's stroke was erased is as
wide as its own ink, a tail drawn under the line reaches under the line. A written word whose ink
was edited goes on being chosen for other words exactly as before - the library keeps its ink as
written beside the edited one -, so a page rendered again with the same seed is written from the
same pieces, with the mended ink. (Ink that was erased with a version before 2026-12-13 is still
applied by every build; *As written* takes it back, and that one counts from the next build.)

### Correcting letter cuts in a word

A word that comes out wrong is usually assembled from a piece that was cut badly. The report
(and `tools.try_words`) names the pieces; `python -m tools.word_sheets слово` draws the written
word upright with its cuts and a ruler (`--flag` draws only words in which a letter looks unlike
the other instances of that letter). In the window the same is done with the mouse: tab *Glyphs*, *words*, the word,
*Letters...* - drag a line, *Save* (or, from a word of a rendered page: *Inspect*, click the word,
*Its letters...*). That counts from the next render on. By hand: to move the cuts of a word add a line to
the library's `harvest/wordcuts.txt` and rebuild:

```
sample-7/L1/0: 143 223 279 371 434 539 696 807 891 1032
```

(one position fewer than the word has letters, apostrophes not counted, in pixels from the left
end of the ink), or `: -1` to use the word only as a whole. (In the author's library every word
was checked this way and its cuts are frozen in that file; a library made in the window uses the
cuts the program finds until you move them in *Letters...*. A line the window writes begins with
the word `exact`: its cuts stand exactly where you put them and change that word only; the line
it replaced is kept above it as `#was# ...` and comes back with *Take my cuts back*.)

A cut moved in the window changes the ink that is taken for a letter, never which pieces a word
is written from. Which pieces are taken depends on how every written word is cut (how well a
letter matches its other instances, how the stroke runs at the cut), so a mended cut used to make
the next render pick other pieces - for that word and often for others on the page - and the
mended one was nowhere to be seen. The window therefore also keeps the cuts the word had before
(`#seen# ...` above the line): by those it goes on being chosen, with the same seed the same
pieces are taken, and only the ink is cut at the new place. The other side of it: a piece the
program avoided because of the old cut stays avoided after the cut is mended. *Take my cuts back*
removes both lines. Save writes the cut into the built library itself (`library/index.json`);
only a word that had no cuts there (it was only written whole) waits for *Build library*, and
the window says so.

### A word that comes out wrong

The report of a render (and `python -m tools.try_words слово`) names the written words every
assembled word was pieced together from, for example `взяв: вказує[0:1]+Розглянемо[2:3]+…` —
letters 2 to 3 (counted from 0) of your «Розглянемо». If one of those letters is badly formed in
that word (you simplified it, it is smeared, it is not really that letter), strike it off - in
the window with *Inspect* or *Letters...*, or by hand in the library's `harvest/badletters.txt`:

```
W3/L2/3: 2 3   # Розглянемо: the з is written like an х, the г is a mere wave
```

The word itself is still used when the text contains it; only its struck-off letters are no
longer reused elsewhere. No rebuild is needed: the next render takes it into account.
(`python -m tools.word_sheets Розглянемо` shows the name of the word, here `W3/L2/3`.)

### Adding handwriting

- **More template pages, or a page written again:** in the window (Libraries... > *Pages*: add
  the photo, analyse, build). The template itself is `template/manifest.txt`; the pictures of
  its pages for the window are made by `python -m tools.guide_pages`, `TEMPLATE.md` by
  `python -m tools.build_template`.
- **A page of real writing whose text is known** (the author's library also holds eight such
  pages): this is done by hand with the command-line tools - put the photo into `input/samples/`,
  `python -m tools.harvest_cli prep <name>`, write `harvest/<name>.txt` of the library as
  described in [docs/alignment-format.md](docs/alignment-format.md), check it with
  `python -m tools.harvest_cli check <name>`, rebuild.
- **Working on a template page by hand** (what the window does, step by step, with sheets to
  look at):

  ```
  python -m tools.harvest_cli prep W3            grid, ink, rows, numbered blobs
  (harvest/hints/W3.txt: the rows as written, ~ for a crossed-out word)
  python -m tools.template_align propose W3      blobs -> words and marks: harvest/W3.txt   (pages of words)
  python -m tools.template_math propose A3       ... of symbols and formulas, from the manifest
  python -m tools.template_align sheet W3        look at the sheets, correct W3.txt by hand
  python -m tools.harvest_cli check W3
  python -m handwriter build
  python -m tools.word_sheets --page W3          the letter cuts of its words
  ```

  Two things that touch on the page and belong to different rows or words are separated by
  lines in `harvest/cuts.txt` (`python -m tools.seam_audit W3`, `tools.seam_zoom`, `tools.reprep`).

## Checking realism

Developer tools; `sample-7`, `W1` and the like are pages of the author's library.

```
python -m tools.compare sample-7 out/renders/x.jpg blank-1                real page next to a render of the same text
python -m tools.measure_page real:sample-7 render:out/renders/x.jpg=blank-1    the same measurements on both
python -m tools.blind_set                                                    shuffled real / rendered crops for a blind test
python -m tools.blind_set prose                                              the same for running text (page W1 against a rendered story)
python -m tools.holdout W1 input/solutions/w1-text.txt --blank blank-2       write the text of a real page WITHOUT using that page, next to the page
```

## Tests

```
python -m tools.quicktest                       the tests that what you changed can reach (since the last commit)
python -m tools.quicktest --since origin/main   ... and what was committed since then
python -m tools.quicktest --all                 every test, the test files side by side
python -m pytest tests -q                       every test, one after the other
```

Parser, block format, layout logic, the template manifest, the separation of rows on a template
page, libraries as folders, making and correcting a library, the window, and every example of
`FORMAT.md` and `CONVERTER_PROMPT.md`. The tests that look at real handwriting (letter cuts, word
assembly, examples checked against a library) were written against the author's own library and
are skipped when it is not there - on a fresh clone about a quarter of the tests are skipped.

`tools.quicktest` reads from the imports which test files reach a changed module (a change of
the window does not ask for the tests of the word assembly) and runs them at the same time,
each in a process of its own; `--list` only says which.

## Layout of the project

```
handwriter/            the package: pipeline.render (text -> pages), gui (the window), gui_library and
                       gui_review (Libraries...), making / fixing / review (a library from photos,
                       corrections, pictures for the review), places / libraries (libraries as folders),
                       guide/ (pictures of the template pages)
libraries/<name>/      your libraries (not in git)
input/                 solution texts (examples in input/solutions/); your photos (not in git)
out/                   renders, sheets, caches, window settings (not in git)
template/manifest.txt  the template, row by row
tools/                 the tools the author's library was made and checked with
docs/                  the format of the alignment files
tests/
```

`FORMAT.md` is the format of a solution text, `CONVERTER_PROMPT.md` a prompt that makes any AI
model write one. `DESIGN.md` describes how each stage works.

## License

MIT - see [LICENSE](LICENSE). The program contains nobody's handwriting: the ink it writes with
comes from the photos you give it, and your libraries stay on your computer (`libraries/` is not
part of the repository).
