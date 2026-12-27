# Protocol: do the results hold in other places?

Written and committed before any controller was scored outside the centre of Milan. Results are added under "Results" and nothing
above that heading is changed afterwards; any departure from the plan is listed there.

## Why

Every controller was developed on 25 cells in the centre of Milan and tested on 32 blocks around them. Those blocks are unseen, but
they are the same busy centre, they touch each other, and their traffic is similar. One city centre is the largest gap in the evidence.

## Places

| Name | Cells | When |
|---|---|---|
| `outer` | Milan outside the central 30x30 cells (9,100 cells) | now |
| `trentino` | The province of Trentino, same operator, same 62 days, cells of 1 km instead of 235 m | as soon as Harvard Dataverse serves files again (it is offline; doi:10.7910/DVN/QLCABU and doi:10.7910/DVN/FZRVSX) |

`outer` is a new place in the same city. The controllers have not seen it, but the traffic forecaster was trained on all of Milan.
`trentino` is new to everything.

**Blocks.** The grid is cut into 5x5 tiles; tiles with a missing cell, and in `outer` the central 36, are dropped. The 32 tiles with the
highest mean traffic on the training days 0-40 are the blocks. One ring of neighbouring cells is simulated as well, so that the edges
of a block see interference; it is not scored.

**Two settings.** Most places carry far less traffic than the centre.

- `same`: the same carrier and the same Mbps per unit of activity as in the centre.
- `sized`: the operator gives each place a carrier that fits. Per slice, a block's traffic is multiplied by one constant, so that its 95th
  percentile over the first five days equals that of the 25 training cells. Load is then as in the centre, while the daily rhythm, the
  burstiness, the mix over the day and the differences between cells are the place's own.

## What stays fixed

Everything else: the twin; the original packet-level network; the controllers and their weights (ten seeds each); the horizon, margins and
residual quantiles of the stochastic MPC, taken from Milan's centre; the 24 chosen points and three draws of the corrected twin; the rule,
memory and noise of the self-correcting twin (three seeds); the forecaster's weights. The forecaster's scale per cell comes from the
place's own training days by the same rule. Test days 45-51 (week) and 52-60 (holiday). The code is `src/unified/other_region.py`; before it is
used it has to reproduce published scores of Milan's centre exactly (`rehearse`).

## Questions and how they are decided

The unit is the block (32), the test a two-sided Wilcoxon signed-rank test, the main window the held-out week.

1. **Correction by measurement.** Does the stochastic MPC on the twin corrected with 24 chosen points beat the same MPC on the plain twin?
   *Holds* in a setting if the mean difference is positive, p < 0.05 after Holm's correction over the two settings, and at least half of the
   informed MPC's gain is recovered.
2. **Correction in operation.** The same question, with the same criterion, for the self-correcting twin.
3. **Is there anything to repair?** If the informed MPC gains less than 0.001 over the plain one in a setting, that setting cannot answer
   questions 1 and 2. It counts neither for nor against. We expect this in `same`, where loads are lower.
4. **Harm.** Is a corrected twin worse than the plain one on average anywhere, in either window?
5. **Ranking.** In the centre MAPPO was ahead of the three controllers refined on the twin (`res`, `mixft`, `one`), and within 0.001 of the
   plain stochastic MPC. Does the order hold, and does MAPPO stay ahead of the tuned rule and the plain MPC?
6. **The learner on the corrected twin** (`cal`). Is it ahead of MAPPO, and how far behind the corrected MPC?

Blocks can be close to each other. Every comparison is therefore repeated with the blocks merged into the 10x10 squares of the grid they lie in.
All answers are reported, whichever way they come out. The verdicts for `outer` and `trentino` are given separately.

## Known before writing this

The mean traffic of all 5x5 tiles of Milan over the first five days (median 4 Mbps per cell, 37 in the training block). An earlier plan
in `robust_twin.py outer` used the four corners of the grid. It was never run; the corners turned out to be nearly idle (0.9 to 8.4 Mbps per
cell), so it is replaced by the rule above, which also fits Trentino.

---

## Results: `outer` (27 December 2026)

Source: `reports/unified/other_region_outer.json`. The 32 blocks carry 12 to 55 Mbps per cell (training block: 37) and lie in 17 squares of 10x10 cells.

### Departures from the plan

- None in the design.
- The scoring stopped twice for technical reasons (the machine ran out of memory after 17 of 124 runs; then a finished file could not be replaced because it
  was still open). Finished runs had been saved, were not repeated, and nobody looked at a score before all 124 were done.

### Check before use

The code reproduced the published scores of Milan's centre: exactly for the plain, informed and corrected MPC, MAPPO and the combined actor, and to 3e-7 for
the self-correcting twin. Its forecasts equal those of the city code to rounding, except at the edges of the strips in which the old code processed the city.

### Answers

Mean difference in reward, blocks (of 32) in which the first is ahead, Wilcoxon p (Holm-corrected in rows 1 and 2), held-out week.

| | `same` | `sized` |
|---|---|---|
| 1. Corrected (24 chosen) minus plain twin | +0.0017, 17/32, p 0.42 | **+0.0090, 31/32, p <0.001** |
| Share of the informed gain | 104% | 96% |
| 2. Self-correcting minus plain twin | +0.0016, 14/32, p 0.96 | **+0.0093, 30/32, p <0.001** |
| Share of the informed gain | 100% | 99% |
| 3. Informed minus plain MPC | +0.0016, 13/32 | +0.0094, 30/32 |
| 5. MAPPO minus residual / distilled / combined | +0.0013 / +0.0019 / +0.0015 | +0.0018 / +0.0029 / +0.0026 |
| MAPPO minus plain stochastic MPC | -0.0002, 5/32, p 0.007 | +0.0018, 22/32, p 0.011 |
| MAPPO minus plain MPC | +0.0010, 11/32, p 0.89 | +0.0057, 28/32, p <0.001 |
| MAPPO minus tuned rule | +0.170, 32/32 | +0.118, 32/32 |
| 6. MAPPO trained on the corrected twin minus MAPPO | +0.0013, 23/32, p <0.001 | +0.0059, 32/32, p <0.001 |
| The same minus corrected MPC | -0.0006, 1/32 | -0.0013, 4/32 |

1. **Correction by measurement: holds in `sized`, does not hold in `same`.** In `same` the mean gain and the share are there, but not the consistency over blocks.
2. **Correction in operation: the same verdict.**
3. **Anything to repair?** We expected too little in `same`. That was wrong: the informed MPC gains 0.0016 on average, above the mark of 0.001, so the setting counts, and it
   counts against questions 1 and 2. The informed MPC itself is ahead in only 13 of 32 blocks there, so no correction could have passed.
4. **Harm: none.** In both settings and both windows both corrected twins are at least as good as the plain one on average.
5. **Ranking: holds on the week, not on the holiday window.** On the week MAPPO is ahead of all three refined controllers in both settings (they win at most 2 of 32 blocks).
   On the holiday window that is so in `same`; in `sized` the combined actor is ahead of MAPPO (+0.0011, 23/32, p 0.003) and the other two are level. MAPPO is ahead of the tuned rule everywhere.
   Against the plain MPC it is ahead in `sized` (on the holiday window not significantly: +0.0014, 19/32, p 0.11), level in `same` on the week and behind there on the holiday window (-0.0009, 4/32). It is within 0.001 of the plain stochastic
   MPC in `same`, and 0.0018 ahead in `sized`; on the holiday window it is behind in both (-0.0017 and -0.0028).
6. **The learner on the corrected twin** is ahead of MAPPO in both settings and windows, and behind the corrected MPC in all of them (0.0006 to 0.0022).

With the blocks merged into 17 squares the answers to questions 1 to 6 stay the same.

### Not planned: where the gain in `same` comes from

Looking for the reason afterwards, we split the blocks by load. The eight busiest (25 Mbps per cell and more) gain +0.0068 from the 24 points and +0.0070 from the
self-correcting twin, in 8 of 8 blocks each. The other 24 gain nothing (less than 0.0001 and -0.0002). This agrees with the centre, where the gain also came from the busier half,
but the split was chosen after seeing the scores.

## Results: `trentino`

Not run. Harvard Dataverse was offline on 27 December 2026.
