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

### Check before use

On the original network the scoring code reproduces the published scores block by block for every controller except the informed MPC,
where ties in the solver move single blocks by at most 0.00014 (`other_networks_base.json`).

### Answers

Mean difference in reward, blocks (of 32) in which the first is ahead, Wilcoxon p (uncorrected unless stated).

| | `burst` | `slot` | `maxci` |
|---|---|---|---|
| 1. Corrected (24 chosen) minus plain twin, week | +0.0021, 19/32, p 0.015 | +0.0614, 30/32, p <0.001 | +0.0026, 21/32, p 0.001 |
| ... p after Holm | 0.015 | <0.001 | 0.003 |
| ... share of the informed gain, week | 78% | 95% | 82% |
| ... **verdict** | **replicated** | **replicated** | **replicated** |
| 2. Informed minus plain, week | +0.0027, 22/32, p <0.001 | +0.0644, 29/32, p <0.001 | +0.0032, 20/32, p 0.003 |
| 3. Corrected minus plain, holiday | +0.0002, 11/32, p 0.97 | +0.0228, 27/32, p <0.001 | +0.0004, 14/32, p 0.25 |
| ... informed minus plain, holiday | +0.0005, 16/32, p 0.049 | +0.0235, 27/32, p <0.001 | +0.0006, 14/32, p 0.19 |
| 4. Chosen minus random, week | +0.0005, 12/32, p 0.25 | +0.0160, 28/32, p <0.001 | +0.0003, 14/32, p 0.034 |
| ... chosen minus random, holiday | -0.0002, 7/32, p 0.006 | +0.0049, 26/32, p <0.001 | -0.0001, 6/32, p 0.003 |
| ... chosen minus no measurement, week | +0.0015, 18/32, p 0.030 | +0.0531, 29/32, p <0.001 | +0.0022, 20/32, p 0.005 |
| ... random minus no measurement (share of gain), week | 58% against 23% | 70% against 13% | 72% against 14% |
| 5. Old points: share of the gain, week | -191% | 29% | 34% |
| ... own points minus old points, week | +0.0073, 27/32, p <0.001 | +0.0430, 27/32, p <0.001 | +0.0015, 23/32, p <0.001 |
| 6. Single runs: share of the gain, week | 68% | 91% | 70% |
| 7. MAPPO minus stochastic MPC, week | -0.0048, 3/32, p <0.001 | -0.0816, 0/32, p <0.001 | -0.0013, 5/32, p 0.001 |
| ... `res` minus MAPPO, week | +0.0014, 12/32, p 0.54 | -0.0484, 7/32, p <0.001 | -0.0008, 8/32, p 0.009 |
| ... `mixft` minus MAPPO, week | +0.0020, 15/32, p 0.56 | +0.0425, 32/32, p <0.001 | -0.0003, 8/32, p 0.13 |
| ... `one` minus MAPPO, week | +0.0029, 16/32, p 0.11 | +0.0136, 20/32, p 0.10 | -0.0002, 11/32, p 0.30 |
| 8. MAPPO on the corrected twin minus MAPPO, week | +0.0049, 29/32, p <0.001 | +0.1324, 32/32, p <0.001 | +0.0016, 27/32, p <0.001 |
| ... the same, holiday | +0.0024, 32/32, p <0.001 | +0.0919, 32/32, p <0.001 | +0.0011, 32/32, p <0.001 |
| ... minus the corrected MPC, week | -0.0021, 10/32, p 0.001 | -0.0107, 0/32, p <0.001 | -0.0023, 2/32, p <0.001 |

1. **Replicated on all three networks.**
2. On the week the informed MPC gains more than 0.001 on every network, so all three can answer question 1. On the holiday window only `slot` could.
3. **No harm on average** on any network in either window. On the holiday window the gain on `burst` and `maxci` is not significant.
4. **Choosing helps clearly on `slot` only.** On the other two, chosen points are ahead of random ones by at most 0.0005 on the week and slightly behind on the
   holiday window. The gain is owed to the measurements: without any, whole blocks alone recover 13 to 23%. On the holiday window of `burst` and `maxci`, however,
   the corrected twin is not distinguishable from whole blocks alone. Twelve chosen points do as well as 24 on `burst` and `maxci`; six are unreliable.
5. **As expected, old measurements are worth less, and under bursts they do harm**: there the MPC scores below the one on the plain twin.
6. **As expected on the week**: single runs lose between 4 and 12 points. On the holiday window the loss is 32 points on `burst` and 20 on `maxci`, of a very small gain.
7. **The order does not hold.** Every learner falls behind the stochastic MPC on every network. `mixft` and `one`, which lost to MAPPO on the original network, do not lose to
   it significantly on any of the three, and on `slot` `mixft` is ahead in every block. `res` is still behind on `slot` and `maxci`.
8. **The learner gains on every network and in both windows**, but stays behind the MPC on the corrected twin.

Files: `other_networks_{base,burst,slot,maxci}.json`, `packet_surface_{burst,slot,maxci}.json`.
