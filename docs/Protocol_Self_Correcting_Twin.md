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
