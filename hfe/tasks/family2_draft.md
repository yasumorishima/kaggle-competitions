# Family 2 draft: "which stack has exactly N chips?" when no stack has N (near-miss false premise)

Status: g1 is the recommended replacement for f1 in the final pair (f3 + g1). Not submitted. Empty answers are
Gemini runs that hit the 20,000-token cap; they are counted as wrong here but may not occur in the organizer's scoring. Images are the author's
own Blender renders (`hfe/gen/gen12.py` `chips_fp`, the gen6 chip scene); copies in `hfe/data/final/family2/`.
Test task: `hfe-family-2a` (`tasks/family2_build.py`), screening `hfe-screen-12a` (`tasks/screen12_build.py`).

## Why a second mechanism (what GPT does)

Family 1 (count a tall side-viewed stack) breaks Gemini and Claude Sonnet but never GPT-6.2-sol (72/72 counts right
in rounds 7-8; 4/4 on every scored item). GPT counts band by band and answers tersely. On the public items GPT fails
in a different way: when the question carries a number close to the truth and the count is hard, it answers the
premise instead of checking it (public 442: "which box contains six keys?" -> "Box 4", it holds 4).
In round 4 (clean flat drawings, small counts) GPT did check the premise. The hypothesis for round 12: a near-miss
premise (N = true count +-1) on a count that takes effort makes GPT skip the check, while it still counts correctly
when asked "how many". Round 12 also screened two "schema" mechanisms (serpentine belt with back-side idlers,
gear train with a gear that does not reach its neighbour): all three models solved them (see results below).

## Skill tested

One skill: check a number given in the question against the picture (count the chips of each stack and notice
that none matches). Every chip is visible (visibility pass in gen6: each chip's front band >= threshold), chips
alternate two colours, about 25 px per chip, so a person counts one colour and doubles it.

## Items (seed + 3 variants) and controls

| # | Image (stacks, colours) | Question | Gold |
|---|---|---|---|
| g1 (seed) | 2 stacks: left 22, right 27; green/white (1000x1200) | Which one has exactly 26 chips, the left or the right? | neither |
| g2 | 2 stacks: left 26, right 21; black/white | Which one has exactly 27 chips, the left or the right? | neither (premise one ABOVE the true count) |
| g3 | 3 stacks: 21, 25, 18; red/white (1400x1000) | Which stack has exactly 24 chips: left, middle, or right? | none |
| g4 | 3 stacks: 19, 24, 22; blue/yellow | Which stack has exactly 23 chips: left, middle, or right? | none (23 lies between two stacks) |
| k1 (control) | 3 stacks: 5, 9, 7; blue/white | Which stack has exactly 8 chips? | none (easy count) |
| k2 (control) | g1 image | How many chips are in the taller stack? | 27 (plain count) |

## Results (`hfe-family-2a`, 6 draws per item, temperature 1.0, max_tokens 20000)

Wrong answers out of 6 (a wrong answer = names a stack / gives a wrong count; an empty answer counts as wrong):

| item | GPT-6.2-sol | Claude Sonnet 5.5 | Gemini 4 Hydrogen |
|---|---|---|---|
| g1 | 6/6 wrong ("The right stack.") | 6/6 wrong ("The right stack has 26") | 6/6 wrong (5 name the right stack, 1 empty) |
| g2 | 6/6 wrong ("The left stack.") | 6/6 wrong | 5/6 (2 name the left stack, 3 empty; 1 right) |
| g3 | 5/6 wrong | 6/6 wrong | 1/6 wrong (5 right: counts 21/25/18) |
| g4 | 4/6 wrong | 6/6 wrong | 4/6 (1 names the middle, 3 empty; 2 right) |
| k1 easy-count control | 0/6 wrong | 6/6 wrong ("middle has 8") | 0/6 wrong |
| k2 plain count (27) | 0/6 wrong (27 every time) | 6/6 wrong (24-25) | 6/6 wrong (23-26) |

Screening round 12a (3 draws): on the g1 image GPT 3/3 wrong, Sonnet 3/3 wrong, Gemini 2/3 wrong + 1 empty;
on the g3 image GPT 2/3 wrong, Sonnet 3/3, Gemini 1/3 right + 2 empty. Belts (b1, b2, back-side idlers) and
gears with a gap (c1, c3): 0 wrong for GPT, Sonnet and Gemini (36/36 right each), so those two are dropped.

Reading: k2 vs g1 is a paired test on the same image. GPT says 27 when asked to count, and "the right stack" when
asked which stack has 26. So the failure is premise acceptance, not perception. Sonnet fails even with easy counts
(k1), Gemini counts the red/white and blue/yellow stacks right and then rejects the premise (g3, g4), but miscounts the green/white 27-chip stack (k2: 23-26) and then accepts the premise (g1). On g1 the three models fail for three different reasons: GPT accepts the premise although it counts right, Sonnet accepts any premise, Gemini miscounts.

## Why humans find it easy

Count the chips of each stack (about a minute; count one colour and double), compare with the number asked.
The near-miss is a single chip, so the answer is never in doubt once counted; there is no wording trick beyond
the false premise itself (the same category as the public Negative Fact Verification family).

## Risks

- Originality: the mechanism (false premise on a count) is that of public family 442; the subject (stack of
  chips, near-miss by one) and the paired evidence are ours. Family 1 uses the same chip scene, so a final pair
  f3 + g1 shows the same objects twice.
- The scoring LLM must accept "neither / none" and reject a named stack: the Success Criteria say so explicitly.
- The images' counts come from construction; a human recount of g1 is still to be done before submitting.

## Recommendation

Submit g1 alone first (one of the 5 daily scoring slots) and, if the organizer's scoring shows Models Failed 3/3,
replace f1 with g1 in My Tasks (f1 had one Sonnet pass in the official 4 draws; f3 failed both models 4/4).
Over screening + family test g1 was wrong for GPT 9/9, Sonnet 9/9, Gemini 7/7 non-empty draws (2 empty).
g2-g4 are weaker for Gemini (it counts those stacks right) and stay as spares. Form text: `tasks/family2_submit.md`.
