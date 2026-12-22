# Run the Hoop, Win the Snap: a Combine drill that carries into NFL get-off and pressure

**In short.** (1) A rookie defensive lineman's tracked hoop time predicts his game get-off beyond the stopwatch drills and draft slot, also on a draft class the model never saw. (2) Quicker get-off wins snaps, and fast-hoop rookies pressure the quarterback more. (3) Elsewhere, what carries from the Combine into games is tracked 40-yard speed, but its edge over the stopwatch is not yet confirmed on a new class.

## The question

Every spring, defensive linemen run the "hoop" at the Combine: a figure-eight around two rings, bent low, as fast as they can. Scouts time it with a stopwatch and move on. Nobody asks the obvious follow-up: does the movement the drill measures show up on Sundays?

Tracking data now lets us ask. The Combine drills are now recorded at 10 Hz, and so is every snap of the rookies' first seasons. Our claim: a rookie defensive lineman's tracked hoop time predicts how quickly he gets off the ball in games, the link survives the situations he is used in and holds on a draft class the model never saw, and the same rookies pressure the quarterback more often. **Figure 1** puts the main result in one picture.

For a team, the hoop sets a get-off expectation before a rookie's first snap; we also test how long it stays useful.

## Data and definitions

We use 106 defensive-line rookies from the 2023–2025 drafts who have both a tracked hoop rep and in-game get-off; 118 DL rookies were tracked in all, 115 of them with get-off. Pressure needs 20 pass rushes: 113 players, 104 with a hoop rep.

**Hoop duration** is the time from the first to the last tracked frame of the circuit. **Figure 2** shows what it contains: the paths and speed traces of the three fastest rookies (6.3–6.6 s, all edge rushers) and the three slowest (8.4–9.2 s, all interior tackles) of 109 DL with a hoop rep. At the same moment of the run (4.0–5.5 s after the start), the fast group moves at 3.6–3.9 yd/s and the slow group at 2.4–2.9 yd/s: the drill rewards keeping speed while bending, as a rusher does when he turns the corner. The slow group also runs wider loops: hoop time mixes speed with how tight a line the player holds. The groups differ by position too, so the figure shows what the drill measures, not the effect size; every estimate below adjusts for position.

**Get-off** is the per-play `player_get_off`. At the player level we use a shrunken mean from a mixed model with a position fixed effect and a player random intercept. One snap says little about a player (intraclass correlation 0.060), so small samples must be pulled toward the mean. **Figure 3** shows it: the median player keeps 94% of his raw deviation, those with fewer than 30 plays 63%.

Hoop duration came from a screen of 30 drill features (six drills, five traits each), where it was the strongest. A max-statistic permutation test over all 30 gives p = 0.008.

**Reading the numbers.** The text gives point estimates; intervals sit in the figures, or in the text where a result has no figure: player bootstrap or model-based, 95% unless marked 90% (cross-validated gains and forward checks). The public notebook recomputes every number.

## Result 1: the drill predicts game get-off

In **Figure 1**, the fastest fifth on the hoop gets off 0.06 s quicker than the slowest. The step sits between the third and fourth fifth: a slow hoop is a warning more than a fast one is a bonus. The rank correlation with shrunken get-off is +0.37: +0.52 in the 2024 class, +0.37 in 2025, but only +0.07 in 2023 (see Robustness). It holds for interior linemen (+0.56) and edge rushers (+0.30) taken separately.

Against what teams already have, in nested cross-validation, the stopwatch drills and draft slot explain almost nothing out of sample (R² +0.015), while hoop time alone reaches +0.096. Added to that base, it gains +0.036 R², with the interval above zero.

The same test on a new class: fitted on the 2023–24 classes only (65 players), hoop time ranks the 41 rookies of 2025 at ρ +0.38, above the bar of 0.2 we fixed before running it, and adds +0.069 R² to the base on that class. Both intervals sit above zero.

At the play level, a mixed model with the nine base covariates gives 0.021 s quicker get-off per standard deviation of hoop time (0.446 s), p = 0.01.

Is it speed or line? Both. Hoop time still predicts get-off among players with equal path length (partial correlation +0.23), while average speed through the hoop alone is a weaker signal (−0.17, interval touching zero). Time the whole rep, not the top speed.

## Result 2: it is not just usage

An obvious objection is that fast-hoop players are simply used differently. They are. Faster rookies line up more often as edge rushers (correlation −0.37 between hoop time and edge share), on third and fourth down (−0.32) and against shotgun (−0.25): all situations in which get-off is quicker anyway.

Adjusting for situation absorbs part of the effect. The play-level estimate falls to 0.013 s (p = 0.09), and 96% of player-cluster bootstraps stay positive.

The cleaner test is to look inside each situation (**Figure 4**). The correlation is +0.34 on pass plays, +0.25 on runs, +0.27 on shotgun passes, +0.32 on first and second down and +0.36 on third and fourth down, and all five intervals sit above zero. Usage explains part of the link, not the link.

## Result 3: quicker get-off wins snaps, and the hoop predicts pressure

Get-off matters only if it changes what happens next. On 32,821 pass-rush snaps of 113 DL rookies, a snap on which a player gets off quicker than his own average ends in pressure more often: the odds rise 1.30 times per 0.25 s quicker, with position and situation held fixed. **Figure 5** (left): 13.1% pressure on snaps 0.15 s or more quicker than his average, 7.3% on snaps that much slower. Comparing each player with himself rules out talent. Quick throws do not explain it: on snaps where the passer held the ball 2.5 s or longer, the odds still rise 1.29 times. Stunts and read-first calls are not labelled in the data, so part of the gap may be assignment.

The hoop reaches the same outcome directly. For the 104 rookies with a hoop rep, each standard deviation of faster hoop raises the odds of pressure 1.13 times (p = 0.0008) beyond position, the stopwatch drills and draft slot, and 1.11 times with situation controls. It holds when whole players are resampled (98% positive) and in each class (1.31, 1.17, 1.08, position only). The hoop was chosen on get-off, so pressure is a fresh outcome. In Figure 5 (right), the fastest third of each position pressures 1.15 times as often as the slowest, given position and situation. One SD faster hoop lifts a 10.5% pressure rate to about 11.7%, roughly five more pressures per 400 rushes.

Get-off carries only a small part of it: adding the player's own get-off moves the odds ratio from 1.13 to 1.11. The bend the drill rewards seems to win snaps after the first step too.

## Result 4: what else carries over, and does it hold for the next class?

Beyond the hoop, we measured drills and games with the same code and, after exploring the same classes, fixed one drill-to-game pair per position before the final run.

**The first second of the 40.** The tracked speed 1.0 s after the start of the 40-yard dash, its first second, is not the stopwatch 10-yard split. **Figure 6**: players with the same split can differ widely in the first second. It tracks game burst for cornerbacks (ρ +0.41) and defensive tackles (+0.44), and still does after the split and weight (+0.37 and +0.32).

**Interior pressure.** For 41 DT/NT rookies on 10,600 pass-rush snaps, a pre-registered logistic model clustered by player, adjusted for position, the stopwatch drills and draft slot, gives an odds ratio of 1.16 per SD of first-second speed (95% 1.03–1.30, coefficient +0.146, p = 0.017). It holds with the full base, with situation controls and as a mixed model. Pressure rates rise across thirds of first-second speed from 0.060 to 0.067 to 0.081, 1.35 times from bottom to top.

The weaker side: 92% of whole-player resamples stay positive, and it does not hold for all defensive linemen (p = 0.13). The 2025 class runs the other way (−0.21, 14 players), mostly through one player (Warren Brinson; without him +0.00). The classes do not differ significantly (p = 0.14), so we report the pooled estimate.

**The whole map.** **Figure 7** maps every tracked drill trait against every game trait in seven position groups: 112 pairs. Ten survive a Benjamini–Hochberg false discovery rate of 10%. One (WR acceleration, −0.31) falls to −0.01 with ranks inside each draft class, a shift between classes; the other nine are positive and all start in the 40-yard dash. The fixed pairs fail for safeties (+0.03), edge rushers (+0.02) and the offensive line (−0.05), though edge rushers' first second predicts their game top speed (+0.47).

**The next class.** All of this was found on the same three classes. As a team would use it, we fitted the seven fixed pairs on the 2023–24 classes and predicted the 2025 class, with the pass rule (ρ of at least 0.2, interval above zero) fixed first. It passes: over 103 rookies the model with the drill, the stopwatch and weight ranks game ability at ρ +0.44.

**Figure 8** shows the honest limit. A model with only the stopwatch and weight does as well (+0.43), so the gain over the stopwatch is +0.00 in the new class. Two positions remain candidates, with intervals crossing zero on about a dozen players each: cornerbacks on their fixed pair (+0.24) and edge rushers on the secondary pair from the map, first second to game top speed (+0.29; +0.06 on their fixed pair).

So the tracked 40 predicts the same ability in the next class, but its edge over the stopwatch is not yet confirmed there; the hoop's is (Result 1).

## Robustness and limits

The 2023 class is the weak year for get-off: +0.07 with 31 players, an interval that crosses zero (Figure 4). Nine outside linebackers correlate at −0.43, and removing three with fast hoops and slow get-off gives +0.23; play counts, the drill setup and usage do not explain it. The classes do not differ significantly (p = 0.16).

The sample is capped by design: only DL rookies with a tracked hoop qualify.

Opponents are not tracked, so get-off measures the player's own first movement; pressure (Results 3 and 4) is the outcome that includes the blocker.

## How a team would use it

- **Draft board.** Use tracked hoop time as a get-off and pressure prior for defensive linemen. It adds what the stopwatch drills and draft slot miss, including on an unseen class.
- **In season.** Lean on the drill until the snaps arrive. After a rookie's first 50 snaps, the gap to his expectation (**Figure 9**) predicts the rest of his season (ρ +0.48, 63 rookies; season to season +0.55), but by then the drill is worth about one extra snap, and an early gap did not predict later pressure (+0.01).
- **Which drill to trust.** Trust the tracked 40 as a game-speed prior for receivers, corners, edge rushers and tackles, not composite, safety or offensive-line drill scores (Figure 7).
- **Interior rushers.** For defensive tackles, the tracked first second of the 40 is a tentative pressure prior (top third 1.35 times the bottom third) that the 2025 class did not repeat.

## Code

A public notebook reproduces every number above from the competition files.
