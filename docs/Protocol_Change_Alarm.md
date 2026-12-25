# Protocol: can the self-correcting twin notice a change and forget what is no longer true?

Written and committed before any controller of this study was run on a test block or test day. Results are added under "Results" and
nothing above that heading is changed afterwards; any departure from the plan is listed there.

## Why

The self-correcting twin ([Protocol_Self_Correcting_Twin.md](Protocol_Self_Correcting_Twin.md)) refits two numbers per slice to one day of met/missed delay targets.
After a sudden change that day is wrong: when bursts began, the learner was worse than the uncorrected twin for four hours.

## Method (`src/unified/change_alarm.py`)

- **`memory`**: the published learner, one day (144 intervals) of verdicts.
- **`alarm`** (main arm): the same, plus a test after every interval. For the last h = 1, 3, 6 and 18 intervals it counts how many more wrong verdicts the model in use makes than the
  best model for those intervals alone. If the excess is at least 5, everything older than h is dropped, for that block and slice only; the shortest such h is used.
- **`short`**: no alarm, a memory of 18 intervals (three hours). This is the simple alternative an engineer would try first.

Noise on the observed delays, stochastic MPC and one learner per 5x5 block are unchanged.

## Design runs, and what is known

25 training cells, training days 20 to 33, original network and *synthetic* changes (the original surface read at 1.35 times or 0.75 times the load, or at different factors per slice). None of the three other networks was used.
The threshold is the smallest without a false alarm in 14 days without change (3: 17 alarms, 4: 2, 5: none). 18 is the best of the memories 72, 36, 18 and 6 when the network changes.
In these runs (days 22 to 33, four changes) the reward was 0.9496 with the alarm, 0.9457 with a day of memory, 0.9485 with the short one, 0.9510 informed and 0.9381 for the plain twin. In the four hours after a change: 0.8734, 0.8269, 0.8717, 0.8861 and 0.8715.
So the alarm is expected to help mostly by being safe, and to be only slightly ahead of the short memory.

Known from the earlier study: the behaviour of `memory` on these blocks and days, in stable operation and after the changes from the original network. The reverse changes and slow drift have never been run.

## Test

The 32 blocks without training cells. All learners start on day 45 on the network they will leave, each with its own memory. One noise seed.

- **Six sudden changes** at noon of day 48, not announced: original to `burst`, `slot`, `maxci`, and each of these to the original. Scored: the first four hours (`first_4h`), and noon of day 48 to the end of day 50 (`all`).
- **Three slow drifts** from the original network to each other one, over days 48 and 49, delays interpolated on a log scale. Scored: days 48 to 50.
- **No change**: the held-out week (days 45 to 51) on all four networks.

References: the MPC with the plain twin and the MPC that knows the packet-level network of the moment (`informed`).

## Questions and how they are decided

Unit: the block (32); two-sided Wilcoxon signed-rank test; Holm's correction over the changes of one kind.

1. **Main question.** Does `alarm` beat `memory` in the first four hours after a sudden change? Decided per change: mean difference > 0 and Holm p < 0.05 over the six. The remedy *works* if this holds for at least four of the six and `alarm` is on average worse than `memory` in none.
2. **Is the harm gone?** Is `alarm` on average at least as good as the plain twin in the first four hours of every sudden change, the one to bursts in particular?
3. **Its price.** Without a change, does `alarm` keep at least 95% of the reward gain that `memory` has over the plain twin, on every network? How many false alarms are there per block and day?
4. **Is an alarm needed?** Does `alarm` beat `short` (a) over the six sudden changes (`all`), (b) without a change?
5. **Slow drift.** Does `alarm` beat `memory` and the plain twin? The alarm is made for jumps, so we expect little.

All answers are reported, whichever way they come out.

## Results
