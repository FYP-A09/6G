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
