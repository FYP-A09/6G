# Protocol: does correcting the twin work on other networks?

Written and committed before any surface of the three networks below was simulated. Results are added under "Results" and
nothing above that heading is changed afterwards; any departure from the plan is listed there.

## Why

`robust_twin.py` corrects the twin with 24 chosen Simu5G measurements and recovers 94% of what the full packet-level model is
worth to the stochastic MPC. That test has a weakness: the form of the correction (a load factor and a small-partition penalty
per slice) was chosen after we had seen the packet-level surface, and the same surface supplied the measurements and the
verdict. Here the same method, with nothing re-tuned, meets networks it was not designed on.

## Networks

Each is the single-cell slice-partition model of `slicesurface.ini`, with one thing changed (`slice_surface.sh`, `VARIANT`).

| Name | Change |
|---|---|
| `burst` | Packets arrive in bursts with a mean length of 20 ms at twice the mean rate, not as a Poisson stream |
| `slot` | 15 kHz subcarriers: 1 ms slots instead of 0.5 ms, half the rate per block. Load stays relative to what a block carries |
| `maxci` | Maximum-C/I scheduler instead of proportional fair |

Per network: the runs of the original surface (partition size, load, slice, three seeds). That is 750 runs, and 822 on `slot`, where the
ceiling on the simulated data rate (`packet_surface.CLASSES`) admits larger partitions because a block carries half.

## What stays fixed

The twin, the controllers and their weights, the correction family and its grids, the budgets (6, 12, 24), the rule that
chooses points, three draws per budget, the SLA (95th-percentile delay of 50 / 5 / 100 ms and 99% carried), the 32 city blocks
without training cells, the 16 test days. The code is `other_networks.py`. It is first run on the original network, where it has to
reproduce `robust_measure.json`.

## Questions and how they are decided

The unit is the city block (32), the test a two-sided Wilcoxon signed-rank test, the main window the held-out week.

1. **Main question.** Does the stochastic MPC on a twin corrected with 24 chosen points of the network beat the same MPC on the
   plain twin? *Replicated* on a network if the mean difference is positive, p < 0.05 after Holm's correction over the three
   networks, and at least half of the informed MPC's gain is recovered.
2. **Is there anything to repair?** If the informed MPC gains less than 0.001 over the plain one on a network, that network cannot
   answer question 1. It is reported as such and counts neither for nor against.
3. **Harm.** Is the corrected twin worse than the plain one on average anywhere, in either window?
4. **Chosen or random points.** 24 chosen against 24 random points, and both against the same solver with no measurement at all
   (whole blocks only), so that a gain from the solver is not credited to the measurements.
5. **Old measurements.** 24 points measured on the original network, used on the new one. We expect them to be worth less than the
   network's own.
6. **Cheaper measurements.** 24 points of one simulation run each instead of three. We expect to lose less than 20 percentage points of the gain.
7. **Ranking.** On the original network MAPPO was ahead of the three controllers refined on the twin (`res`, `mixft`, `one`) and
   level with the stochastic MPC. Does that order hold?
8. **The learner.** On `slot` only, for reasons of computing time: MAPPO trained for 4,000 more episodes on a twin corrected with 24 of
   that network's points, ten seeds, against MAPPO.

All answers are reported, whichever way they come out.

## Known before writing this

A handful of runs were made to check that each variant works: what a saturated block carries, and one or two mid-load points for
the slices. They showed half the rate per block on `slot`, and that the burst source had to have its pauses lengthened to keep the
mean load. No surface was built, no correction fitted and no controller scored.

## Results

### Departures from the plan

- The learner (question 8) is trained on all three networks, not only on `slot`: a seed takes five minutes, less than assumed.
  Decided after the surfaces were built and before any controller was scored on them.
- The simulations stopped once, when the disk ran low. The missing runs of `slot` and `maxci` were done afterwards with the same seeds; no run was repeated or dropped.
