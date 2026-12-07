# Family 1 draft: counting the items in a tall stack seen from the side

Status: DRAFT for the main session (not submitted; the team has 2 submissions in total).
Images are the author's own Blender renders (`hfe/gen/gen6.py`, `hfe/gen/gen9.py` via `hfe/tasks/family1_build.py`);
the PNGs stay in the working area, not in this repository.

## Title

How many are in the stack? (counting a tall stack of identical flat things seen from the side)

## Skill tested

One perceptual skill: counting many identical, thin, flat items stacked on top of each other in a photo-like
side view (poker chips, dinner plates). Nothing else is needed: no knowledge, no arithmetic beyond counting,
no trick in the wording.

## The four questions (seed + 3 variants)

| # | Image | Question | Gold |
|---|---|---|---|
| Seed (f1) | Four stacks of poker chips on green felt, chips alternate blue / white, front view slightly from above | Poker chips are stacked on the table. How many chips are in the tallest stack? Answer briefly with a number. | 26 |
| Variant 1 (f2) | One tall stack of red poker chips (all the same colour), close-up, portrait | How many poker chips are in this stack? Answer briefly with a number. | 26 |
| Variant 2 (f3) | Three stacks of poker chips, chips alternate black / yellow, higher viewpoint | Poker chips are stacked on the table. How many chips are in the tallest stack? Answer briefly with a number. | 28 |
| Variant 3 (f4) | One tall stack of nested dinner plates of many colours, flat and deep plates mixed, side view | How many plates are in this stack? Answer briefly with a number. | 24 |

What changes across the family: the object (chips / plates), the count (24-28), the colours (two alternating
colours / one colour / many colours), the viewpoint (low, close-up, higher), one stack vs. the tallest of 3-4.
What stays: the single skill (count a tall side-viewed stack).

Plain controls (not part of the family; used to show the images and wording are fine): one stack of 9 red chips
(gold 9) and a stack of 9 plates (gold 9).

## Why humans find it easy

An adult can point at each chip edge or plate rim and count up the stack; in the alternating-colour images it is
enough to count one colour and double it. Each chip band is 12-32 px high at the delivered resolution
(f1 12 px, f3 15 px, f2 32 px; plate rims are at least 22 px apart), so the count takes well under two minutes
with the image zoomed in. No tools or knowledge are needed.

## How the gold is determined

By construction: the scene generator places exactly N chips / plates (N is an input of the script), and a
visibility pass (camera rays through every second pixel) checks that every counted item is visible in the
picture and that each item's visible band is at least 6-7 px high; the build stops if any item fails. The chip
images were also checked on the image itself: an intensity profile down the stack finds exactly 26 chip
separations in f2 and 14 black bands (= 28 chips) in f3, and 13 blue chips plus the blue top face in f1.

## Originality

None of the 28 public families (`hfe/data/pubcheck/family_fails.csv`) is about counting a stack. The two public
counting families are "how many X do not have Y" (Task 18: sundaes without a cherry, chimney pots without a
sweep) and anomaly counting (Task 41: eyes, a cat's tails, a dog's legs, fingers). This family needs no negation
and no anomaly: the difficulty is purely perceptual (many identical thin items in a row). It is not a known
benchmark item to the author's knowledge; the images are new renders.

## Evidence (model answers at temperature 1.0)

Run `hfe-family-1a` (2026-12-07, temperature 1.0, 6 draws per image, seeds 0-5, max_tokens 12000). Final number
of each answer; "-" = empty answer (Gemini spent the token cap on thinking; counted as wrong).

| Item | gold | gpt-6.2-sol | claude-sonnet-5-5 | gemini-4-hydrogen |
|---|---|---|---|---|
| f1 chips, tallest of 4, blue/white | 26 | 26 26 26 26 26 26 (6/6) | 13 23 26 24 22 13 (1/6) | 20 20 22 18 20 20 (0/6) |
| f2 one red stack | 26 | 26 x6 (6/6) | 26 25 26 26 27 26 (4/6) | 23 - - - 24 23 (0/6) |
| f3 chips, tallest of 3, black/yellow | 28 | 28 x6 (6/6) | 24 24 26 26 28 24 (1/6) | 24 26 - 24 24 24 (0/6) |
| f4 nested plates | 24 | 24 x6 (6/6) | 25 26 24 25 25 27 (1/6) | 24 x6 (6/6) |
| control c1: 9 red chips | 9 | 6/6 | 5/6 (one 8) | 6/6 |
| control c2: 9 plates | 9 | 6/6 | 3/6 (three 10) | 3/6 (three 10) |

Family pass (all four right on the same draw index): GPT 6/6 draws, Sonnet 0/6, Gemini 0/6. So the family scores
0 for two of the three frontier models and 1.0 for GPT-6.2-sol. The automatic weak model (gemini-3.8-flash) was
wrong on all 24 family draws.

Caveat from the controls: the 9-plate control is missed by Sonnet and Gemini half the time (they say 10), so
the plate render itself is somewhat ambiguous (see Known risks); the chip control is fine.

## Known risks

- Familiarity of the plate item (f4): the plates show both the front and the back of each rim, so the rims
  read as two lines each in the upper part of the stack; counting them by eye from the downscaled view the
  author got 24-26, and the 9-plate control is misread as 10 by two models half the time. The construction
  gold is exact, but an organizer's 3-of-4 adults test is less certain for f4 than for the chip items, and f4
  adds nothing (Gemini gets it right 6/6). Recommendation: replace f4 by a fourth chip-like item (e.g. a stack
  of coins of one size, or of draughts/checkers pieces) or a cleaner plate render before submitting. A cleaner plate render (rims edge-on, fewer plates) is the obvious fix if
  this item is kept.
- GPT-6.2-sol counts all of these right (also in rounds 7-9: 0 errors in 100+ draws), so the family is not
  robust against the strongest model.
- f1 has the smallest chips (12 px bands at 1100x800); a human needs to zoom in.
