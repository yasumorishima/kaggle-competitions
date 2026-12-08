# Family 1 draft: counting the items in a tall stack seen from the side

Status: candidate for our first submission, NOT final (not submitted; the team has 2 submissions in total).
The 1b run (below) shows that f2 and f4 no longer make any model fail; see "Known risks" for the proposed fix.
Images are the author's own Blender renders (`hfe/gen/gen6.py`, `hfe/gen/gen9.py` via `hfe/tasks/family1_build.py`,
version 1b); the PNGs stay in the working area (`data/hfe/candidates/family1b/`), not in this repository.

## Title

How many are in the stack? (counting a tall stack of identical flat pieces seen from the side)

## Category

Vision / Object Counting (Vision). Multimodal, one image per prompt.

## Skill tested

One perceptual skill: counting 26-28 identical, uniform, flat pieces stacked on top of each other in a photo-like
side view (poker chips, checker pieces). Nothing else is needed: no knowledge, no arithmetic beyond counting,
no trick in the wording. Every piece has the same thickness and a clearly visible edge, and neighbouring pieces
always differ in colour, so each piece can be pointed at and counted.

## The four questions (seed + 3 variants)

| # | Image (size) | Question | Gold |
|---|---|---|---|
| Seed (f1) | Three stacks of poker chips (20, 26, 22) on green felt, chips alternate blue / white (1400x1000) | Poker chips are stacked on the table. How many chips are in the tallest stack? Answer briefly with a number. | 26 |
| Variant 1 (f2) | One tall stack of poker chips in three colours (red / green / white, no fixed order, neighbours always differ), close-up, portrait (900x1400) | How many poker chips are in this stack? Answer briefly with a number. | 26 |
| Variant 2 (f3) | Two stacks of poker chips (23, 28), chips alternate black / yellow, higher viewpoint (1000x1200) | Two stacks of poker chips are on the table. How many chips are in the taller stack? Answer briefly with a number. | 28 |
| Variant 3 (f4) | One tall stack of red and black checker (draughts) pieces, alternating, on a light wooden table, low viewpoint, portrait (900x1300) | How many checker pieces are in this stack? Answer briefly with a number. | 27 |

What changes across the family: the object (poker chips / checker pieces), the count (26-28), the colours
(two alternating / three mixed / red and black), the table (green felt / wood), the viewpoint (low, level,
higher), one stack vs. the tallest of 2 or 3. What stays: the single skill (count a tall side-viewed stack).

"Tallest" is never in doubt: in f1 the tallest stack has 4 more chips than the next (26 vs 22), in f3 5 more
(28 vs 23); the difference is 120-160 px in the image.

Plain controls (not part of the family; they show the images and wording are fine): one stack of 9 red chips
(c1, gold 9) and one stack of 9 checker pieces (c4, gold 9).

Changes from version 1a (run `hfe-family-1a`, 2026-12-07):
- f4 nested plates dropped (a person could not count it reliably: each rim reads as two lines; its 9-plate
  control was missed by two models half the time). Replaced by the checker stack.
- f1 had 12 px per chip (four stacks, width-limited framing). Now three stacks placed closer together: >= 25.6 px
  per chip.
- f3 had 15 px per chip (three stacks). Now two stacks: >= 25.5 px per chip; the prompt says "taller of two".
- f2 was one colour (all red, 32 px per chip); the author could not count it by eye with confidence (the
  seams of same-coloured chips blur in the lower part). Now three colours, 42.7 px per chip.

## Why humans find it easy

An adult can point at each band and count up the stack; in the two-colour images it is enough to count one
colour and double it (f1: 13 blue, f3: 14 yellow, f4: 14 red + 13 black). Every piece is at least 25 px high in
the delivered image (f1 25.6, f2 42.7, f3 25.5, f4 38.3 px), so no zoom is needed on a normal screen.

The author's own counts by eye from the delivered images (counting the bands from the top, image viewed at
full size, crops only to see the stack larger):

| Item | Count by eye | Time (about) | Note |
|---|---|---|---|
| f1 | 26 (13 blue bands, top chip blue, bottom chip white) | 1.5 min | |
| f2 | 26 (colour sequence from the top: R G W G W G R G R W R W R G R G R G R G R W R G R W) | 1.5 min | the all-red 1a version took over 3 min and stayed +-1 |
| f3 | 28 (14 yellow bands in the taller stack, top chip black, bottom chip yellow) | 1.5 min | |
| f4 | 27 (14 red, 13 black) | 0.5 min | |
| c1, c4 | 9, 9 | a few seconds | |

## How the gold is determined

By construction: the scene generator places exactly N pieces (N is an input of the script), and a visibility
pass (camera rays through every second pixel) checks that every counted piece is visible in the picture and
measures the projected height of each piece's front band; the build stops if any piece fails (thresholds: chips
>= 150 visible pixels and >= 6 px band; checkers >= 400 px and >= 7 px). The colour bands were also checked on the
image itself with a colour profile down the stack: f1 13 blue side bands, f2 the 26-band colour sequence above,
f3 14 yellow bands in the taller stack (12 in the other), f4 14 red bands. These agree with the construction and
with the counts by eye.

## Originality

None of the 28 public families (`hfe/data/pubcheck/family_fails.csv`) is about counting a stack. The two public
counting families are "how many X do not have Y" (Task 18: sundaes without a cherry, chimney pots without a
sweep) and anomaly counting (Task 41: eyes, a cat's tails, a dog's legs, fingers). This family needs no negation
and no anomaly: the difficulty is purely perceptual (many identical thin pieces in a row). It is not a known
benchmark item to the author's knowledge; the images are new renders.

## Evidence (model answers at temperature 1.0)

Run `hfe-family-1b` (2026-12-08, the four items and two controls above, temperature 1.0, 6 draws per image,
seeds 0-5, max_tokens 12000). Final number of each answer; "-" = empty answer (Gemini spent the token cap on
thinking; counted as wrong).

| Item | gold | gpt-6.2-sol | claude-sonnet-5-5 | gemini-4-hydrogen | gemini-3.8-flash (automatic weak model) |
|---|---|---|---|---|---|
| f1 chips, tallest of 3, blue/white (25.6 px) | 26 | 26 x6 (6/6) | 25 24 24 24 24 24 (0/6) | 12 12 12 12 24 12 (0/6) | 20 16 22 20 11 12 (0/6) |
| f2 one stack, red/green/white (42.7 px) | 26 | 26 x6 (6/6) | 26 x6 (6/6) | 26 x6 (6/6) | 26 x6 (6/6) |
| f3 chips, taller of 2, black/yellow (25.5 px) | 28 | 28 x6 (6/6) | 27 28 28 24 24 26 (2/6) | - - - - 24 22 (0/6) | 20 20 20 22 22 20 (0/6) |
| f4 one stack of checkers, red/black (38.3 px) | 27 | 27 x6 (6/6) | 27 x6 (6/6) | 27 x6 (6/6) | 27 x6 (6/6) |
| control c1: 9 red chips | 9 | 6/6 | 6/6 | 6/6 | 0/6 (8 8 8 7 8 8) |
| control c4: 9 checkers | 9 | 6/6 | 6/6 | 6/6 | 6/6 |

Family pass per draw index (all four right on the same draw): GPT YYYYYY (6/6), Sonnet nnnnnn (0/6),
Gemini nnnnnn (0/6), weak model 0/6. Family pass^4: GPT 1.0, Sonnet 0, Gemini 0.

Reading: the family score is 0 for Sonnet and Gemini, but only because of f1 and f3. The two single-stack items
with large, clean bands (f2 three colours at 42 px, f4 checkers at 38 px) are counted right by every model in
every draw, so in 1b only two of the four variants reproduce the failure. In 1a the single red stack at 32 px
still broke Gemini 6/6 and Sonnet 2/6. What breaks the models is the scene with several stacks and chips at about
25 px (f1, f3), not counting a stack as such. Sonnet says outright that it estimates from height / chip
thickness ("I got the number by dividing its height by the roughly constant spacing"). Cost of the 1b run: GPT
$0.04, Sonnet $0.26, weak model $0.27, Gemini not yet billed (1a: $1.28), so about $1.9 in total.

### Earlier evidence (version 1a, 2026-12-07)

Run `hfe-family-1a` (6 draws per image, seeds 0-5, max_tokens 12000). Final number of each answer; "-" = empty
answer (Gemini spent the token cap on thinking; counted as wrong). f2 and f4 here are the old all-red stack and
the dropped plate stack.

| Item | gold | gpt-6.2-sol | claude-sonnet-5-5 | gemini-4-hydrogen |
|---|---|---|---|---|
| f1 chips, tallest of 4, blue/white (12 px) | 26 | 26 x6 (6/6) | 13 23 26 24 22 13 (1/6) | 20 20 22 18 20 20 (0/6) |
| f2 one red stack (32 px) | 26 | 26 x6 (6/6) | 26 25 26 26 27 26 (4/6) | 23 - - - 24 23 (0/6) |
| f3 chips, tallest of 3, black/yellow (15 px) | 28 | 28 x6 (6/6) | 24 24 26 26 28 24 (1/6) | 24 26 - 24 24 24 (0/6) |
| f4 nested plates (dropped) | 24 | 24 x6 (6/6) | 25 26 24 25 25 27 (1/6) | 24 x6 (6/6) |
| control c1: 9 red chips | 9 | 6/6 | 5/6 (one 8) | 6/6 |
| control c2: 9 plates (dropped) | 9 | 6/6 | 3/6 (three 10) | 3/6 (three 10) |

Family pass 1a: GPT 6/6 draws, Sonnet 0/6, Gemini 0/6.

## Known risks

- GPT-6.2-sol counts all of these right (also in rounds 7-9 and 1a: 0 errors in 100+ draws), so the family does
  not fail the strongest model; it fails two of the three frontier models.
- Reproducibility across variants (1b): f2 and f4 are solved 6/6 by all three frontier models. Submitted as is,
  the family still scores 0 for Sonnet and Gemini (pass^4 needs all four items), but a reviewer re-running the
  variants sees the failure on only 2 of 4. Proposed fix, not yet tested: make f2 and f4 the same kind of scene
  as f1/f3 (several stacks, ask for the tallest, about 25 px per piece), e.g. f2 = tallest of three
  red/green/white stacks, f4 = tallest of three checker stacks on the wooden table. This keeps the >= 24 px and
  "taller by >= 3 pieces" rules. It needs one more 6-draw run (about $1.9).
- Uniqueness is scored after the deadline against other submissions; "count a stack" is a simple idea that
  other teams may also have used.

## How to submit

What the organizer's pages say (saved pages of `hfe-competition`, 2026-12-06, and the public data README):

- Who and how many: one person per team (team size 1); **two submissions per team in total** (rule B.2).
  Deadline 2026-12-15 23:59 UTC. Rules must be accepted first (done 12-06 by the user).
- Where: the rules name the competition website as the HFE benchmark leaderboard
  (`kaggle.com/benchmarks/deepmind/hfe/leaderboard`), and the overview says to "track your progress on the HFE
  Benchmark page" (`kaggle.com/benchmarks/deepmind/hfe/tasks`). Submissions are made "in the manner and format
  stated on the Competition Website" (rule C.4). Our working assumption (hfe/CLAUDE.md, 12-06) is the "Submit a
  task" / Contribute button on the Benchmarks pages, done by the user in the browser.
- What one task contains: a prompt, an optional image (**at most one image per task, legible at normal size, the
  answer determinable from the image alone**), and an **exact ground-truth answer or a grading rubric**. Put the
  answer format in the prompt ("Answer briefly with a number" here). Our answer field: the exact number.
- How it is scored: each prompt is run 6 times at temperature 1.0 and judged for semantic equivalence to the
  gold by an LLM judge; the benchmark groups prompts into four-prompt families (1 seed + 3 controlled variants)
  and reports Family pass^4. The four review criteria are relatability, fundamental logic, reproducibility and
  uniqueness.
- Licence if selected: CC BY 4.0 for the write-up / documentation, Apache 2.0 or MIT for code (rule B.5); the
  images are our own renders, so we can grant this.

What to enter for this family (if the form takes a family): category Vision / Object Counting (Vision); the
four prompts and golds from the table above, f1 marked as the seed; one image each:

- seed f1: `data/hfe/candidates/family1b/f1.png`, gold 26
- variant f2: `data/hfe/candidates/family1b/f2.png`, gold 26
- variant f3: `data/hfe/candidates/family1b/f3.png`, gold 28
- variant f4: `data/hfe/candidates/family1b/f4.png`, gold 27

(paths under the session scratchpad; the controls c1 / c4 are not entered.)

Still unknown (not on any page we saved; check on the submission screen before entering):

- Whether one "submission" is one prompt or one four-prompt family. Everything on the pages (families of 4,
  "change surface details and check that the model still fails") points to a family, and our plan treats our two
  submissions as two families, but no page says it in so many words.
- The exact form: which fields there are (title, category picker, rationale / notes, human solve time,
  seed vs. variant marking), whether a Kaggle Benchmarks task notebook is required instead of a form, and whether
  it must be public.
- Image limits: maximum size in pixels or bytes and accepted formats (ours are PNG, 0.8-1.25 MB, up to 1400 px
  on the long side; can be converted to JPEG or downscaled to 1000 px if a limit is hit, but downscaling f1/f3
  would bring the chips below 24 px, so check first).
- Whether an exact answer "26" is accepted as is or a rubric is preferred (the tips say exact value for one short
  answer, which fits here).
