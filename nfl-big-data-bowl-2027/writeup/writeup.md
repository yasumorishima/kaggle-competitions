# Run the Hoop, Win the Snap: a Combine drill that carries into NFL get-off and pressure

**In short.** (1) A rookie defensive lineman's tracked hoop time predicts his game get-off beyond the stopwatch drills and draft slot, also on a draft class the model never saw. (2) Quicker get-off wins snaps, and fast-hoop rookies pressure the quarterback more. (3) Elsewhere, what carries from the Combine into games is tracked 40-yard speed, but its edge over the stopwatch is not yet confirmed on a new class.

## The question

Every spring, defensive linemen run the "hoop" at the Combine: a figure-eight around two rings, bent low, as fast as they can. Scouts time it with a stopwatch and move on. Nobody asks the obvious follow-up: does the movement the drill measures show up on Sundays?

Tracking data lets us ask it for the first time. The Combine drills are now recorded at 10 Hz, and so is every snap of the rookies' first seasons. Our claim: a rookie defensive lineman's tracked hoop time predicts how quickly he gets off the ball in games, the link survives the situations he is used in and holds on a draft class the model never saw, and the same rookies pressure the quarterback more often. **Figure 1** puts the main result in one picture.

For a team this means two things. Before the draft, the hoop gives a get-off expectation for players with no college tracking. During the season, a rookie's observed get-off can be compared with what his drill predicted, which separates athleticism from assignment.

## Data and definitions

We use 106 defensive-line rookies from the 2023–2025 drafts who have both a tracked hoop rep and in-game get-off; 118 DL rookies were tracked in all, 115 of them with get-off.

**Hoop duration** is the time from the first to the last tracked frame of the circuit. **Figure 2** shows what it contains: the paths and speed traces of the three fastest rookies (6.3–6.6 s, all edge rushers) and the three slowest (8.4–9.2 s, all interior tackles) of 109 DL with a hoop rep. At the same moment of the run (4.0–5.5 s after the start), the fast group moves at 3.6–3.9 yd/s and the slow group at 2.4–2.9 yd/s: the drill rewards keeping speed while bending, as a rusher does when he turns the corner. The groups also differ by position, so the figure shows what the drill measures, not the effect size; every estimate below adjusts for position.

**Get-off** is the per-play `player_get_off`. At the player level we use a shrunken mean from a mixed model with a position fixed effect and a player random intercept. The intraclass correlation is small (0.060), so shrinkage matters. **Figure 3** shows it: the median player keeps 94% of his raw deviation (shrink factor 0.94), and only those with fewer than about 30 plays are pulled strongly toward the mean (factor 0.63).

Hoop duration came from a screen of 30 drill features (six drills, five traits each), where it was the strongest. A max-statistic permutation test over all 30 gives p = 0.008.

**Reading the numbers.** The text gives point estimates; intervals sit in the figures, or in the text where a result has no figure: player bootstrap or model-based, 95% unless marked 90% (cross-validated gains and forward checks). The public notebook recomputes each number next to the value printed here.

## Result 1: the drill predicts game get-off

**Figure 1** plots hoop time against shrunken get-off. The rank correlation is +0.37 and positive in every draft class: +0.07 in 2023, +0.52 in 2024 and +0.37 in 2025 (+0.10, +0.49 and +0.33 on the raw mean of the 103 players with 30 or more plays).

Against what teams already have, in nested cross-validation, the stopwatch drills and draft slot explain almost nothing out of sample (R² +0.015), while hoop time alone reaches +0.096. Added to that base, it gains +0.036 R², with the interval above zero. The raw target tells the same story (base −0.006, hoop alone +0.082).

The same test on a new class: fitted on the 2023–24 classes only (65 players), hoop time ranks the 41 rookies of 2025 at ρ +0.38, above the bar of 0.2 we fixed before running it, and adds +0.069 R² to the base on that class. Both intervals sit above zero.

At the play level, a mixed model with the nine base covariates gives 0.021 s quicker get-off per standard deviation of hoop time (0.446 s), p = 0.01.

## Result 2: it is not just usage

An obvious objection is that fast-hoop players are simply used differently. They are. Faster rookies line up more often as edge rushers (correlation −0.37 between hoop time and edge share), on third and fourth down (−0.32) and against shotgun (−0.25): all situations in which get-off is quicker anyway.

Adjusting for situation absorbs part of the effect. The play-level estimate falls to 0.013 s (p = 0.09), and 96% of player-cluster bootstraps stay positive.

The cleaner test is to look inside each situation (**Figure 4**). The correlation is +0.34 on pass plays, +0.25 on runs, +0.27 on shotgun passes, +0.32 on first and second down and +0.36 on third and fourth down, and all five intervals sit above zero. Usage explains some of the link but not the link itself.

## Result 3: quicker get-off wins snaps, and the hoop predicts pressure

Get-off matters only if it changes what happens next. On 32,821 pass-rush snaps of 113 DL rookies, a snap on which a player gets off quicker than his own average ends in pressure more often: the odds rise 1.30 times per 0.25 s quicker, with position and situation held fixed. **Figure 5** (left): 13.1% pressure on snaps 0.15 s or more quicker than his average, 7.3% on snaps that much slower. Comparing each player with himself rules out talent.

The hoop reaches the same outcome directly. For the 104 rookies with a hoop rep, each standard deviation of faster hoop raises the odds of pressure 1.13 times (p = 0.0008) beyond position, the stopwatch drills and draft slot, and 1.11 times with situation controls. It holds when whole players are resampled (98% positive) and in each class (1.31, 1.17, 1.08, position only). The hoop was chosen on get-off, so pressure is a fresh outcome. In Figure 5 (right), the fastest third of each position pressures 15% more than position and situation predict. Plainly, one SD faster hoop lifts a 10.5% pressure rate to about 11.7%, roughly five more pressures per 400 rushes.

Get-off carries only a small part of it: adding the player's own get-off moves the odds ratio from 1.13 to 1.11. The bend the drill rewards seems to win snaps after the first step too.

## Result 4: what else carries over, and does it hold for the next class?

Beyond the hoop, we measured drills and games with the same code and fixed one drill-to-game pair per position before looking.

**The first second of the 40.** The tracked speed 1.0 s after the start of the 40-yard dash, its first second, is not the stopwatch 10-yard split. **Figure 6**: players with the same split can differ widely in the first second. It tracks game burst for cornerbacks (ρ +0.41) and defensive tackles (+0.44), and still does after the split and weight (+0.37 and +0.32).

**Interior pressure.** For 41 DT/NT rookies on 10,600 pass-rush snaps, a pre-registered logistic model clustered by player, adjusted for position, the stopwatch drills and draft slot, gives an odds ratio of 1.16 per SD of first-second speed (95% 1.03–1.30, coefficient +0.146, p = 0.017). It holds with the full base (+0.154), with situation controls (+0.157) and as a mixed model (+0.145). Pressure rates rise across thirds of first-second speed from 0.060 to 0.067 to 0.081, 1.35 times from bottom to top.

The weaker side: 92% of whole-player resamples stay positive, and for all defensive linemen the effect is +0.075 (p = 0.13), so this is a defensive-tackle result. The 2025 class runs the other way (−0.21, 14 players), mostly through one player (Warren Brinson; without him +0.00). The classes do not differ significantly (Wald p = 0.14), so we report the pooled estimate.

**The whole map.** **Figure 7** maps every tracked drill trait against every game trait in seven position groups: 112 pairs. Ten survive a Benjamini–Hochberg false discovery rate of 10%. One (WR acceleration, −0.31) falls to −0.01 with ranks inside each draft class, a shift between classes; the other nine are positive and all start in the 40-yard dash. The fixed pairs fail for safeties (+0.03), edge rushers (+0.02) and the offensive line (−0.05), though edge rushers' first second predicts their game top speed (+0.47).

**The next class.** All of this was found on the same three classes. As a team would use it, we fitted the seven fixed pairs on the 2023–24 classes and predicted the 2025 class, with the pass rule (pooled rank correlation of at least 0.2, interval above zero) fixed in the script first. It passes: over 103 rookies the model with the drill, the stopwatch and weight ranks game ability at ρ +0.44, while fits on shuffled targets give +0.00.

**Figure 8** shows the honest limit. A model with only the stopwatch and weight does as well (+0.43), so the gain over the stopwatch is +0.00 in the new class. Two positions remain candidates, with intervals crossing zero on about a dozen players each: cornerbacks on their fixed pair (+0.24) and edge rushers on the secondary pair from the map, first second to game top speed (+0.29; +0.06 on their fixed pair).

So the tracked 40 predicts the same ability in the next class, but its edge over the stopwatch is not yet confirmed there; the hoop's is (Result 1).

## Robustness and limits

The 2023 class is the weak year for get-off: +0.07 with 31 players, an interval that crosses zero (Figure 4). Nine outside linebackers correlate at −0.43, and removing three with fast hoops and slow get-off gives +0.23; play counts, the drill setup and usage do not explain it. Heterogeneity across years is not significant (Cochran's Q p=0.16; Fisher-pooled +0.34).

The sample is capped by design: only DL rookies with a tracked hoop qualify.

Opponents are not tracked, so get-off measures the player's own first movement; pressure (Results 3 and 4) is the outcome that includes the blocker.

## How a team would use it

- **Draft board.** Use tracked hoop time as a get-off and pressure prior for defensive linemen. It adds what the stopwatch drills and draft slot miss, including on an unseen class.
- **In season.** Compare a rookie's observed get-off with the expectation from his drill (**Figure 9**: the 2025 class). The gap is stable: with situations held fixed, season-one gaps predict season-two gaps (ρ +0.55, 55 rookies).
- **Which drill to trust.** Trust the tracked 40 as a game-speed prior for receivers, corners, edge rushers and tackles, not composite, safety or offensive-line drill scores (Figure 7).
- **Interior rushers.** For defensive tackles, the tracked first second of the 40 is a tentative pressure prior (top third 1.35 times the bottom third) that the 2025 class did not repeat.

## Figures

1. Rookies who run the hoop faster get off the ball faster, and the stopwatch drills miss it. (`figs/fig1_hoop_getoff.png`)
2. The hoop rewards keeping speed through the bend. (`figs/fig2_hoop_paths.png`)
3. Shrinkage only bites below about 30 plays. (`figs/fig3_getoff_shrink.png`)
4. Faster through the hoop, quicker off the ball, inside every situation. (`figs/fig4_within_forest.png`)
5. Quicker get-off wins snaps, and fast-hoop rookies pressure more. (`figs/fig5_getoff_pressure.png`)
6. Same 10-yard split, different first second, and the first second shows up in games. (`figs/fig6_forty_curve.png`)
7. What carries into games is 40-yard speed. (`figs/fig7_translation_map.png`)
8. The drill predicts the next class, but not yet beyond the stopwatch. (`figs/fig8_forward_check.png`)
9. Each rookie's hoop sets a get-off expectation; the gap is the coaching question. (`figs/fig9_player_card.png`)

## Code

A public notebook reproduces every number above from the competition files.
