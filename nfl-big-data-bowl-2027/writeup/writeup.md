# Run the Hoop, Win the Snap: a Combine drill that carries into NFL get-off

## The question

Every spring, defensive linemen run the "hoop" at the Combine: a figure-eight around two rings, bent low, as fast as they can. Scouts time it with a stopwatch and move on. Nobody asks the obvious follow-up: does the movement the drill measures show up on Sundays?

Tracking data lets us ask it for the first time. The Combine drills are now recorded at 10 Hz, and so is every snap of the rookies' first seasons. Our claim is simple. A rookie defensive lineman's tracked hoop time predicts how quickly he gets off the ball in games, and that link survives the situations he is used in. A second drill, the first second of a defensive tackle's 40-yard dash, predicts how often he pressures the quarterback. **Figure 1** puts the main result in one picture.

For a team this means two things. Before the draft, the hoop gives a get-off expectation for players with no college tracking. During the season, a rookie's observed get-off can be compared with what his drill predicted, which separates athleticism from assignment.

## Data and definitions

We use 106 defensive-line rookies from the 2023–2025 drafts who have both a tracked hoop rep and in-game get-off; 118 DL rookies were tracked in all, 115 of them with get-off.

**Hoop duration** is the time from the first to the last tracked frame of the circuit. **Figure 2** shows what this number contains. It overlays the tracked paths and speed traces of the three fastest rookies (6.3–6.6 s, all edge rushers) and the three slowest (8.4–9.2 s, all interior tackles) among 109 DL with a hoop rep. At the same moment of the run (4.0–5.5 s after the start, when the fast group is in its second loop), the fast group moves at 3.6–3.9 yd/s and the slow group at 2.4–2.9 yd/s. The drill rewards keeping speed while bending, which is what a rusher does when he turns the corner. The two groups also differ by position, so the figure shows what the drill measures, not the effect size; every estimate below adjusts for position.

**Get-off** is the per-play `player_get_off`. At the player level we use a shrunken mean from a mixed model with a position fixed effect and a player random intercept. The intraclass correlation is small (0.060), so shrinkage matters. **Figure 3** shows it: most players keep 94% of their raw deviation (median shrink factor 0.94), and only those with fewer than about 30 plays are pulled strongly toward the mean (factor 0.63). Low-play players therefore cannot drive the result.

Hoop duration came from a screen of 30 drill features (six drills, five traits each), where it was the strongest. A max-statistic permutation test over all 30 gives p = 0.008.

## Result 1: the drill predicts game get-off

**Figure 1** plots hoop time against shrunken get-off by draft year, with cross-validated R² beside it. The rank correlation is positive in all three years: +0.07 in 2023 (n=31), +0.52 in 2024 (34) and +0.37 in 2025 (41) on the shrunken target, and +0.10, +0.49 and +0.33 on the raw mean of players with 30 or more plays (n=30, 34, 39).

To test whether the hoop adds anything to what teams already have, we compare models in nested cross-validation. A base model with the stopwatch drills and draft slot explains almost nothing out of sample (R² −0.006 on the raw target, +0.015 on the shrunken one). Hoop time alone reaches +0.082 on the raw target and +0.096 on the shrunken one. Added to the base, it gains +0.036 R², with a 90% bootstrap interval of [+0.007, +0.062] (95%: [+0.001, +0.066]).

At the play level, a mixed model with the nine base covariates gives +0.021 s of faster get-off per standard deviation of hoop time (0.446 s), with an interval of [+0.005, +0.037] and p=0.01.

## Result 2: it is not just usage

An obvious objection is that fast-hoop players are simply used differently. They are. Faster rookies line up more often as edge rushers (correlation −0.37 between hoop time and edge share), on third and fourth down (−0.32) and against shotgun (−0.25). These are all situations in which get-off is quicker anyway.

Adjusting for situation does absorb part of the effect. The play-level estimate falls to +0.013 s [−0.002, +0.027] (p=0.09), and 96% of player-cluster bootstraps stay positive.

The cleaner test is to look inside each situation. **Figure 4** shows the within-situation rank correlations with their intervals, and **Figure 5** shows the scatter for each. Overall the correlation is +0.37 [+0.20, +0.51]. It is +0.34 on pass plays, +0.25 on runs, +0.27 on shotgun passes, +0.32 on first and second down and +0.36 on third and fourth down. All five 95% intervals sit above zero. Usage explains some of the link but not the link itself.

## Result 3: a second drill, a second outcome

If drills carry into games, the pattern should repeat elsewhere. We fixed a second feature in advance: the tracked speed 1.0 s after the start of the 40-yard dash (v10). This is not the stopwatch 10-yard split. **Figure 6** shows why the difference matters. Players with the same split can differ widely in the first second. Across positions, v10 tracks game burst (cornerbacks ρ +0.41, defensive tackles +0.44) and adds to the split (+0.37 and +0.32 beyond it).

For interior rushers we link v10 to pressure. The sample is 41 DT/NT rookies on 10,600 pass-rush snaps, and the outcome is a pressure on the snap (a hurry, a sack or a recorded time to pressure). In the pre-registered model, a logistic GEE clustered by player with position, the stopwatch and draft-slot base and z(v10), the coefficient is +0.146 per SD, an odds ratio of 1.16 [1.03, 1.30] (coefficient interval [+0.026, +0.265]), p=0.017. It holds with the full base (+0.154), with situation controls (+0.157) and as a mixed model with a player intercept (+0.145).

**Figure 7** gives the plain view. By tercile of v10, pressure rates are 0.060 [0.045, 0.069] for the low group, 0.067 [0.041, 0.083] for the middle and 0.081 [0.065, 0.091] for the high. That is 1.35 times as many pressures per rush from low to high, and the rise is monotone.

We report the weaker side as it is. Resampling whole players gives 92% positive, with an interval of [−0.04, +0.30]. For all defensive linemen the effect is +0.075 (p=0.13), so this is a defensive-tackle result. The 2025 class runs the other way (−0.21 [−0.51, +0.10], 14 players). That class has no nose tackles, half the rush snaps and a narrow v10 range, and removing one player (Warren Brinson) moves it to +0.00. A random group of 14 players is that low 3.2% of the time, and the difference between years is not significant (Wald p=0.14). We therefore report the pooled estimate.

## Result 4: what carries over, and does it hold for the next class?

First, which drills carry over at all? **Figure 8** maps every tracked drill trait against every game trait in seven position groups: 112 pairs, one per position fixed in advance. Ten survive a Benjamini–Hochberg false discovery rate of 10%. One, a WR acceleration pair at −0.31, falls to −0.01 with ranks inside each draft class: a shift between classes, not players. The other nine are positive and all start in the 40-yard dash; the all-drill composites carry nothing. The fixed pairs fail for safeties (+0.03), edge rushers (+0.02) and the offensive line (−0.05), though edge rushers' first second predicts their game top speed (+0.47).

All of the above was found on the same three classes. To test it as a team would use it, we fitted only on the 2023–24 draft classes and predicted the 2025 class, whose players the fit never saw. The seven fixed pairs and the pass rule were written into the script before it ran: a pooled rank correlation of at least 0.2 with an interval above zero.

It passes. Pooled over the 103 rookies of 2025, the model with the drill, the stopwatch and weight ranks game ability at ρ +0.44 [+0.28, +0.58]; fits on shuffled targets give +0.00 (mean of 200 shuffles per position, range −0.02 to +0.01). **Figure 9** shows the honest limit. A model with only the stopwatch and weight does as well (+0.43), so the gain over the stopwatch is +0.00 [−0.09, +0.09] in the new class. Two positions remain candidates, both with wide intervals: cornerbacks on their fixed pair (v10, +0.24 [−0.38, +0.88], 13 players) and edge rushers on a secondary pair from the map (v10 to game top speed, +0.29 [−0.02, +0.67], 14 players; on their fixed pair the gain is +0.06).

We therefore make two separate claims. The tracked drill predicts the same ability in the next class. Its edge over the stopwatch is real inside the 2023–25 sample (Results 1–3) but not yet confirmed on a new class.

## Robustness and limits

The 2023 class is the weak year for the hoop: +0.07 [−0.27, +0.42] with 31 players. The cause is the position mix in a small year. Nine outside linebackers correlate at −0.43, and removing three of them with fast hoops and slow get-off gives +0.23. Play counts, the range of hoop times, the drill setup and usage do not explain it. Heterogeneity across years is not significant (Cochran's Q p=0.16), and the pooled correlation is +0.34.

The sample size is capped by design: only DL rookies with a tracked hoop qualify. We show an interval for every estimate.

Opponents are not tracked, so get-off measures the player's own first movement, not a win against a blocker. Pressure in Result 3 is the outcome that includes the blocker.

## How a team would use it

- **Draft board.** Use tracked hoop time as a get-off prior for defensive linemen with no college tracking. It adds out-of-sample R² that the stopwatch drills and draft slot do not have.
- **In season.** Compare a rookie's observed get-off with the expectation from his drill. A gap that persists inside the same situations points to technique or assignment, not athleticism.
- **Which drill to trust.** Trust the tracked 40 as a game-speed prior for receivers, corners, edge rushers and tackles, not composite, safety or offensive-line drill scores (Figure 8).
- **Interior rushers.** For defensive tackles, the tracked first second of the 40, not the split, is a pressure prior: the top third pressures 1.35 times as often as the bottom third.

## Figures

1. Rookies who run the hoop faster get off the ball faster, and the stopwatch drills miss it. Hoop time against shrunken get-off (n=106), and out-of-sample R² with and without the hoop. (`figs/fig1_hoop_getoff.png`)
2. The hoop rewards keeping speed through the bend. Paths and speed traces of the three fastest and three slowest of 109 DL rookies. (`figs/fig2_hoop_paths.png`)
3. Shrinkage only bites below about 30 plays. Raw and shrunken get-off against plays for 115 players. (`figs/fig3_getoff_shrink.png`)
4. Faster through the hoop, quicker off the ball, inside every situation. Rank correlations by situation and class, with 95% intervals. (`figs/fig4_within_forest.png`)
5. The same slope on every kind of play. Hoop time against get-off in each of the five situations. (`figs/fig5_within_multiples.png`)
6. Same 10-yard split, different first second, and the first second shows up in games. Two matched pairs (CB, DT) and drill against game speed at 1.0 s. (`figs/fig6_forty_curve.png`)
7. Interior rushers with a faster first second in the 40 pressure more often. Pressure rate by third of v10 with player-bootstrap intervals, and each rookie's shrunken rate. (`figs/fig7_dt_pressure_tercile.png`)
8. What carries into games is 40-yard speed. All 112 drill-to-game pairs, fixed pairs boxed, survivors marked. (`figs/fig8_translation_map.png`)
9. The drill predicts the next class, but not yet beyond the stopwatch. 2025 rookies scored by a fit on 2023–24, with and without the drill. (`figs/fig9_forward_check.png`)

## Code

A public notebook reproduces every number above from the competition files.
