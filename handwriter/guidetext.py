"""What a person has to know to make a library of their own handwriting - shown in the window
where it is needed (``handwriter/gui_library.py``).  Plain text with a little markup the window
understands: a line beginning with ``# `` is a heading, ``- `` a bullet, ``**bold**``.

The pictures of the template pages themselves are in ``handwriter/guide/`` (made by
``tools/guide_pages.py`` from ``template/manifest.txt``).
"""
from __future__ import annotations

OVERVIEW = """\
# What a library is
The program writes in YOUR hand. For that it needs your handwriting: you copy a set of template pages by hand, \
photograph them, and the program cuts your letters, words and symbols out of the photos. That collection is a \
library. Making one takes about an hour and a half of writing; after that any text can be written with it.

# The steps
- **1. Write.** Open the tab *Pages*, pick a page and copy what the picture shows into a squared notebook. \
Read *How to write* below first.
- **2. Photograph** every page (see *How to photograph*) and give each photo to its page with *Add photo*.
- **3. Analyse.** The program finds the rows and the pieces of ink on every photo and works out which ink is \
which letter. It tells you which rows it is not sure of.
- **4. Look at the doubtful rows** (tab *Rows*): say what is really written there, or leave the row out.
- **5. Build the library** and write something with it. If a letter looks wrong on a rendered page, click it \
there (*Inspect* on the Result tab) or find it in the tab *Glyphs*, and tell the program not to use it.

You do not have to write everything at once: the pages W1-W5 (letters and words) are enough for ordinary \
text; the pages A1-A8, F1, F2 add digits, Latin and Greek letters, signs and formulas. Add pages later and \
build again.

# How to write
- **Write as you write a page you hand in:** your normal speed and size, joined as usual. Do not make it \
neater than your real pages and do not copy the printed shapes on the screen - they only say WHICH letter to \
write. The rendered pages will look exactly as careful or as hurried as these pages.
- **Pen and paper:** the pen you normally use and a squared notebook (5 mm cells).
- **One side of the sheet only.** Leave the back of every page empty: ink shows through the paper and would \
end up inside the letters.
- **Top line: the page code** (W1, W2, ... A1 ...), on the second grid line from the top.
- **Pages of words (W2-W5):** one numbered row is one line in the notebook, on every second grid line. Start \
each row where you normally start a line. Between words leave your normal gap, about one cell, not narrower: \
the gaps are how the program tells the words apart. Single letters (the first rows of W2): each on its own, \
about one empty cell between them.
- **W1 is running text:** copy it as you would write it in your notebook, with your own line breaks.
- **Pages of symbols and formulas (A1-A8, F1, F2):** start every row 3 lines below the previous one (two \
empty rows of cells between rows); where a row is marked with a down arrow and a number, start it that many \
lines lower - it is a tall one. Rows must never touch each other. In a row of several items leave about one \
empty cell between the items (two where the row says so); inside one item write with your normal spacing.
- If a row does not fit the width of the page, do not squeeze it: continue on the next line.

# If you make a mistake
- A letter that came out ugly, but the way it sometimes does when you write: leave it.
- A wrong or missing letter or word on a page of words: cross the word out with one line and write it again \
right after it. On a page of symbols: cross out the whole row with one long line and write the row again on \
the next free line. Do not repair a letter by writing over it.
- The program will notice most such places by itself and show you the row; there you tell it what the row \
really holds, or that it is to be left out.
- A page that went badly wrong: write it again and photograph only the good one.

# How to photograph
- Your phone, the ordinary photo mode, main camera (1x). **No flash, no zoom, no filters, no "scan document" \
mode.**
- **One page per photo,** the phone upright and roughly parallel to the page, the whole page in the frame \
with a little margin on all four sides.
- **Even light and no shadow** of your hand or the phone on the page. Daylight by a window is best.
- Lay the notebook flat and put a clean white sheet of paper under the page you are shooting, so that \
nothing shows through from the pages below.
- Tap the page to focus and hold still. Zoomed in, the printed grid should look sharp in the corners too.
- Do not crop, rotate or edit the photos, and copy the ORIGINAL files to the computer (a cable or a cloud \
drive keep the original; a messenger usually shrinks it).
- **Blank pages to write on:** photograph empty pages of the same notebook in the same way - those are the \
photos you give the program on the tab *Pages* of the main window when you render.

# How good will it be
The program was tuned on one person's joined, right-leaning handwriting. The closer your writing is to that \
- joined letters, a normal size of about one cell for a small letter - the better the first result. Printed \
or very upright writing, or very large letters, will need more looking after in the tabs *Rows* and *Glyphs*.
"""

ROWS_HELP = """\
Each row of your page is shown as the program understands it: every piece of ink has the colour of the \
letter, word or symbol it was given to (named under the row). Red ink belongs to nothing; light grey ink was \
taken for a speck or a crossed-out bit - and so are the lines of a table: they are not taken from your page \
(a table is ruled anew for every page that is written). A name like sin, cos, lim is ONE thing with all its \
ink: its letters are written in one go and are not parted.
- A row the program is not sure of is orange, and the line over the picture says what it doubts (a "4" written \
in two strokes, an index that stands high ...). You looked and every piece of ink has the right colour? Press \
*This row is right*: the row is no longer doubted. Nothing else changes - a doubt is only advice, a doubted row \
is used like any other - and the same button, now *Take that back*, makes it a row to look at again.
- If the row holds something else than the template (you crossed a word out, wrote "10" for a word, skipped \
something): type what is REALLY written, word for word, into the field and press *Analyse again*. Write ~ \
for a crossed-out bit.
- If the row is a mess, press *Leave this row out*. Nothing of it will be used. Changed your mind? Pick the \
row again - the same button now says *Use this row again*.
- On a page of symbols the field takes a number instead: if this row of your page is another row of the \
template than the program took it for (you wrote a row again further down), type the number of that template \
row and press *Analyse again*.
- A piece of ink in the wrong colour: click the letter or symbol it belongs to (it turns black), then hold \
Ctrl and click the piece - that adds it (or takes it away again). *Not writing* marks a clicked piece as a speck. \
A click on white paper (or Esc) lets go of what you picked.
- A letter or symbol that got no ink at all has no place in the picture: click its NAME in the strip under \
the picture (names without ink stand on red), then Ctrl+click the piece of ink that is it.
- Two things that touch are ONE piece of ink - the dot of an i from the row below sitting on a letter of this \
row, two words that ran into each other: press *Cut ink* and draw a line through the ink where they touch, \
from white paper to white paper - or draw once around the part that is to come off. Zoom in first (mouse \
wheel). After a quarter of a minute the part cut off is a piece of its own, red until you give it to its \
letter. *Undo cut* takes the last cut back.
"""

GLYPHS_HELP = """\
All your letters, symbols and written words as they went into the library. Look for the ones that are not \
what they should be: half a letter, two letters in one, a neighbour's stroke hanging on, a blot.
- **The ink of a glyph can be mended** in its picture on the right. *Draw ink*: draw what is missing with \
the left button - a tail that was cut off, a stroke that broke. The ink is the glyph's own (taken from its \
other strokes), so it is as wide, as dark and as grainy as the rest; the slider makes the pen thinner or \
thicker. *Erase ink*: rub out what does not belong to the glyph (a stroke of the next letter, a speck); the \
slider sets the size of the eraser. The picture changes under the mouse. The wheel zooms, the right button \
moves the picture (with *Move* the left one does). *Undo* / *Redo* (Ctrl+Z, Ctrl+Y) take steps back and \
forward; *As written* brings the glyph back as your page gave it. **Save** (Ctrl+S) keeps the ink and puts \
it into the library at once: the next render writes with it.
- *Do not use*: the glyph is left out of the library (the others of its kind are used instead) - from the \
next *Build library* on.
- For a written word, *Letters...* shows how it is taken apart: every letter's ink in its own colour, and \
the places where it is cut as lines. A word that was not in your template is written from such letters, so a \
letter that carries a piece of its neighbour, or lost a piece to it, shows up in other words. **Drag a line** \
to move a cut - the colours show what each letter gets; tick a letter to keep it out of other words \
altogether. The word itself is always written whole, as you wrote it. Moving the cuts of one word changes \
nothing about any other word; *Take my cuts back* undoes it. Saved cuts count from the next render on, and \
a page rendered again with the same number (seed) is written from the same pieces as before, only with the \
letter cut where you put it. If you came here from a word of a rendered page (*Inspect*, *Its letters...*), \
that window shows the word with the new cut as soon as you save.
Saved ink, cuts of letters and forbidden letters work at once; *Do not use* takes effect when the library \
is built again (*Build library* - the line beside the button says when something waits for it). (Only a \
word the library holds no cuts of yet waits for *Build library* with its cuts: the window says so.)
"""
