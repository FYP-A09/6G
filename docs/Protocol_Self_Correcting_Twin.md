# Protocol: can the twin correct itself in operation?

Written and committed before any controller of this study was run on a test block or test day. Results are added under "Results" and
nothing above that heading is changed afterwards; any departure from the plan is listed there.

## Why

Correcting the twin with 24 packet-level measurements works on four networks (`robust_twin.py`, `other_networks.py`), but the
measurements are made on purpose, and they go stale: points from the original network did harm under bursty traffic. A network in
operation shows the controller all the time which loads meet the delay target. Can the twin be corrected from that alone, and does it
then follow a change of the network?

## Method (`src/unified/self_correcting.py`)

- The one-step stochastic MPC starts with the plain twin. After every ten-minute interval it sees, per cell and slice, the number of
  resource blocks, their load and whether the 95th-percentile delay met the target.
- The published correction, a load factor and a small-partition penalty per slice, is refitted after every interval to the last 144
  intervals (one day). Fewest wrong verdicts wins, and among equals the model closest to the twin. Every 5x5 block learns alone, from its 25 cells.
- Observed delays carry log-normal noise with a standard deviation of 0.2, about the largest mean spread between simulation runs of one point.
  Scores are noise-free, as in all earlier tables.
- **`careful` (main arm)** is the above. Two arms explore: `bold` breaks ties towards the model that allows the most load; `canary` does so in one cell
  of the block at a time and is careful in the other 24.

## Design runs, and what is known

The rule and the window were looked at on the 25 training cells, training days 20 to 33, original network. The three arms and three
windows (half a day, one day, three days) all came within 0.0012 of the informed MPC (first week 0.9509 to 0.9518; informed 0.9518, plain twin 0.9430). The simplest
arm was made the main one; one day of memory was kept. Nothing was run on the test blocks, on a test day or on another network.
The scores of all controllers that do not learn are known from the earlier studies.

## Test

The 32 blocks without training cells, days 45 to 60, the four networks (`base`, `burst`, `slot`, `maxci`). `careful` runs with three noise seeds,
`bold` and `canary` with one. Learning starts on day 45 and its cost is included in every score.

**Change of the network.** On day 48 at noon, in the middle of the week and of the day, the original network becomes `burst`, `slot` or `maxci`. The
learner continues with what it learned on days 45 to 47 and is not told. Scored: noon of day 48 to the end of day 51. Compared with
the plain twin, with a twin corrected by 24 points of the original network (`stale`), and with two controllers that are told at once: a twin corrected by 24 points of the new
network (`fresh`) and the MPC with the new packet-level model.

## Questions and how they are decided

Unit: the block (32); two-sided Wilcoxon signed-rank test; main window: the held-out week.

1. **Main question.** Does `careful` beat the MPC on the plain twin? *Yes* on a network if the mean difference on the week is positive, p < 0.05
   after Holm's correction over the four networks, and at least half of the informed MPC's gain is recovered.
2. **Against measurements made on purpose.** Is `careful` at least as good on average as the twin corrected with 24 chosen points?
3. **Change.** Does the learner beat `stale` after the change on all three networks (Holm, p < 0.05)? How far is it from `fresh`?
4. **Harm.** Is `careful` worse than the plain twin on average in either window or on the first day, on any network? What is the worst block?
5. **Exploration.** Do `bold` or `canary` beat `careful`? We expect a careful learner to miss gains where traffic is light, because it never sees
   the loads that would tell it.

All answers are reported, whichever way they come out.

## Results

Run on 25 December 2026, all jobs as planned, no departures. File: `reports/unified/self_correcting.json`. Rewards are means over the 32 blocks;
"share" is the part of the informed MPC's gain over the plain-twin MPC.

| Network, held-out week | Plain twin | `careful` | Share | Blocks above plain | p (Holm) | 24 chosen points | Informed |
|---|---|---|---|---|---|---|---|
| base | 0.9738 | 0.9776 | 99% | 20/32 | 0.005 | 0.9774 (94%) | 0.9776 |
| burst | 0.9719 | 0.9745 | 96% | 23/32 | 0.001 | 0.9740 (78%) | 0.9746 |
| slot | 0.9057 | 0.9648 | 92% | 29/32 | <0.001 | 0.9671 (95%) | 0.9701 |
| maxci | 0.9731 | 0.9761 | 94% | 20/32 | 0.005 | 0.9757 (82%) | 0.9763 |

1. **Main question: yes on all four networks.** The gain is +0.0038, +0.0026, +0.0591 and +0.0030.
2. **Against 24 chosen points: at least as good on three networks, not on the fourth.** Better under `burst` (+0.0005, 27 of 32 blocks, p < 0.001), level
   on `base` (+0.0002, p = 0.33) and `maxci` (+0.0004, p = 0.27), worse on `slot` (-0.0023, above in 6 of 32 blocks, p < 0.001).
3. **Change: yes on all three.** Against `stale`: +0.0044 to `burst` (Holm p < 0.001), +0.0286 to `slot` (p < 0.001), +0.0009 to `maxci` (p = 0.040, 20 of 32 blocks, the weakest
   of the three). Against `fresh`, which is told at once: -0.0004, -0.0105 and -0.0000.
4. **Harm: never on average**, in neither window nor on the first day, on any network. On the holiday window the gain is significant only on `slot`. The worst block loses 0.0007 on the week and 0.0009 on the first day.
5. **Exploration: no, except with long slots.** `bold` is worse than `careful` on three networks (at most 0.0001 on the week) and better on `slot` (+0.0006, p = 0.04); `canary` is level on three and better on `slot`
   (+0.0005, p = 0.03). These p-values are not corrected. Our expectation was wrong: `careful` loses nothing in the quiet blocks, and what it misses on `slot` it misses in the busy ones.

Seen in the data, not among the questions: in the first four hours after the change to `burst` the learner does worse than the plain twin (first hour -0.018), because its memory still holds a day of the old network.
On the afternoon of the change it recovers -18%, 25% and 86% of the informed gain (`burst`, `slot`, `maxci`), on the next day 91%, 86% and 95%.

Limits: the verdicts the learner sees come from the same packet-level surfaces that score it, with noise added; the network changes at once and stays; the delay of every slice in
every interval is assumed to be observed.
