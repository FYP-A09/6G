# Digital Twin Assisted Dynamic Network Slicing for AI-Native 6G Networks

Final-year project: a Digital Twin sandbox that combines **Self-Supervised
Learning (SSL)**, a **Temporal Graph Neural Network (TGNN)**, and **Multi-Agent
Reinforcement Learning (MARL)** to move eMBB/URLLC/mMTC network slicing from
reactive to predictive.

Pipeline: raw telemetry → SSL pretraining (learn representations from
unlabelled traffic) → TGNN (predict future per-node/per-slice traffic &
topology state) → MARL agents (allocate resources per slice against the
predicted state) → Digital Twin (safe sandbox to test allocation policies
before touching the physical network).

**New here?** [docs/guide/guide.pdf](docs/guide/guide.pdf) explains the whole project from the beginning: data, models, every experiment, both papers, what failed, and likely viva questions.

## Interactive demo

`demo/index.html` is an interactive digital twin of the project on real Milan traffic, built for the viva and the project expo:

- **City view:** an hourly heatmap of all 10,000 cells for one slice. It switches between real demand, the TGNN's 10-minute forecast and the forecast error.
- **Control view:** the 25-cell network replayed decision by decision (144 per day). The controllers are equal split, the expert rule with and without the forecast, the MPC, MAPPO, MAPPO behind the digital-twin gate, and perfect foresight. For any cell you can see the allocation bars, the SLA outcome per slice, the gate's fallbacks, and forecast, demand, allocation and p95 latency.
- **Days:** a weekday (18 Dec 2013) and Christmas Day.
- **Charts and tables:** hourly reward per controller, the day's SLA table, city-wide demand against the forecast, and the headline results.

To open it:

```
python src/unified/demo_export.py                         # writes demo/twin_data.js from the twin and the trained models
python -m http.server 8765 --directory demo               # or simply open demo/index.html in a browser
```

A second page, `demo/self_twin/index.html` (online: <https://fyp-a09.github.io/6G/self-twin/>), shows the twin correcting itself while the network changes under it: gain over the uncorrected twin, and what it believes against what is true, every ten minutes. `python src/unified/self_demo_export.py` regenerates its data.

## Reproduce everything

```
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python reproduce.py --list      # every stage, its cost, and whether its outputs exist
python reproduce.py             # rebuild all results, tables, figures, the demo and both PDFs from the trained models
python reproduce.py --train     # also retrain every model (several CPU-days)
```

GitHub Actions (`.github/workflows/tests.yml`) runs the unit tests and compiles both papers on every push.

## Repo layout

```
data/raw/               Source datasets (small ones committed; large ones gitignored — see data/raw/README.md)
data/processed/         Cleaned/aligned data derived from raw (gitignored)
src/data/               Dataset download & preprocessing scripts
src/ssl/                SSL encoders (5G-NIDD, Milan, NeversNet5G) + embedding evaluation
src/tgnn/               Graph construction, TGNNPredictor, Milan forecast training
src/marl/               B5G slicing environment, MADDPG, evaluation, tuning
src/digital_twin/       Orchestrator closed loop, telemetry replay, Simu5G scenarios and scheduler patch, result figures
src/unified/            City-scale twin, forecasters, rules, MPC, learners, gate, packet-level evaluation, paper numbers
reports/                Real outputs of the runs described below (metrics, evaluations, small checkpoints)
docs/architecture/      Module interface contracts, system diagram, graph schema draft
docs/team/<person>/     Per-person requirements / design / tasks (the tasks.md files hold the detailed evidence)
notebooks/              Exploration notebooks
papers/                 Technical paper (technical/: full version, tnsm/: 10-page submission), survey
site/, demo/, app/      Website, interactive twin demo, Slice Twin monitor
thesis/                 Thesis as submitted in October 2026, with an addendum
docs/                   Literature review notes and meeting minutes
```

## Current status

Everything below was run on real data; numbers come from `reports/` and the
`docs/team/*/tasks.md` files. Open items are listed honestly at the end.

| Module | What exists | Result |
|---|---|---|
| SSL (5G-NIDD) | Masked-reconstruction and contrastive (SCARF) encoders, 64-D embeddings; de-duplicated data (408,655 unique flows of 1.2M), identifier columns removed, 50 to all labels | Raw features reach macro-F1 0.926 (0.936 with LightGBM); **pretraining gives no reliable gain over raw features at any label budget** (fine-tuned 0.929 with all labels). The earlier 0.708 came from leakage and duplicate flows. See [`docs/Unified_Data_and_MARL.md`](docs/Unified_Data_and_MARL.md) section 5 |
| SSL (Milan) | Masked-reconstruction encoder on the full-scale release | Trains; embeddings feed the TGNN |
| TGNN | GraphSAGE + GRU; first version on 400 cells over one day, then the city-wide `forecast_city_v2.py` (39 days, 10,000 cells, held-out week) | City-wide: **+18% / +33% / +31% over persistence** (eMBB / URLLC / mMTC); the same model trained on 5 days was worse than persistence on eMBB. The first one-day result (14% over persistence; raw features = SSL embeddings) is in `docs/team/thrishala_sn/tasks.md` |
| MARL | B5G environment, MADDPG, train/validate/test tuning search | Trained actor 0.447 vs heuristic 0.372 vs equal-split 0.312 on a fresh test block; the reward is nearly trivial (B5G has no latency/loss data), so treat as a working pipeline, not a strong policy |
| Digital Twin | Orchestrator: B5G sample → TGNN → MARL action → twin approve/reject gate | Runs end to end; approves 0 actions because B5G lacks the telemetry the SLA check needs |
| Unified environment (`src/unified/`) | Real Milan traffic + real grid adjacency, QoS calibrated on the 6G RAN telemetry dataset, load-coupled interference; one record per cell per 10 min | Answers the 12 Oct review: no public dataset unifies traffic, topology, slices, actions and SLA, so we built one — see [`docs/Unified_Data_and_MARL.md`](docs/Unified_Data_and_MARL.md) |
| MARL vs single agent | Shared-actor MADDPG vs centralised DDPG (two learning rates), 9 / 25 / 100 cells, held-out week 16-22 Dec | Single agent **0.44 / 0.34 / 0.28**; MARL **0.93 / 0.83 / 0.86** with a constant 19k-parameter actor (1,000 episodes). Trained 4,000 episodes with validation-selected checkpoints, MARL scores **0.90 (ensemble 0.904) at 25 cells, +0.026 over a grid-tuned expert rule (7 of 7 days)**; it does not beat a hand-tuned rule when the traffic mix changes |
| TGNN forecast value | Value of the v2 forecast to the expert slicing rules, held-out week | **+0.03 reward** at every size (positive on 7 of 7 days, about 20% of the gap to a perfect forecast); "same time yesterday" as a forecast is worse than current demand. For MARL, 0.881 with the forecast vs 0.851 without (3 seeds, overlapping) |
| City-wide forecaster | Patch-trained, per-cell-scaled TGNN (`forecast_city_v2.py`); the 100-cell-trained version failed on quiet cells (10.8x persistence's error) | See the TGNN row; figures in `docs/figures/unified_forecast_city.png` |
| Digital Twin dataset | `src/unified/twin_dataset.py`: core year (400 cells x 364 days x 6 scenarios) + full city (10,000 cells x 62 days x 3 scenarios) | 393.6 million rows x 122 columns on the project drive; datasheet [`docs/Unified_Twin_Dataset.md`](docs/Unified_Twin_Dataset.md) |
| Simulator | OMNeT++ 6.4.0 + INET 4.7.0 + Simu5G 1.7.0 built in WSL2; real NR VoIP run | 28,092 events, MOS 4.41/5, 0 loss — the project's own 19-gNodeB scenario is **not** wired in yet. Since December: 750 slice-partition runs used as an independent check of every controller |

### Final results (supersede the rows above where they differ)

Held-out week 16-22 Dec 2013 unless stated, plus an unseen holiday window 23-31 Dec; checkpoints and rule targets chosen on validation days 41-44;
every number is in `reports/unified/` (`paper_stats.json` for the 25-cell comparison). Intervals are Student-t 95% CIs over training seeds.

- **Which controllers survive outside the twin** (`packet_surface.py`; `packet_surface.json`, `packet_control.json`, `packet_centre.json`, `packet_gate.json`).
  Everything below this item is scored by the twin's own QoS surrogate, which is also the model inside the MPC and the gate. Here only the network's
  answer is replaced, by 750 packet-level Simu5G runs of slice partitions (delay depends on partition size as well as load); no controller is changed.
  - Week, 25 cells: **MAPPO 0.9506 leads everything designed on the twin on the block it was trained on**: residual actor 0.9490, combined actor 0.9467, stochastic MPC 0.9457,
    actor distilled on random mixes 0.9457, MPC 0.9420. Same order at the top under random events (0.9411); on the holiday window the stochastic MPC
    is ahead (0.9931 vs 0.9919). The actors that were best on the twin lose that lead: it was knowledge of the surrogate.
  - Why: the twin is mostly too pessimistic about partitions of more than a few blocks. The stochastic MPC reserves about 9 blocks each for URLLC and mMTC, MAPPO 7 and 4, and the capacity
    MAPPO leaves to eMBB turns out to be a gain (`packet_why.json`). The lead therefore depends on the direction of the twin's error; it is not a general property of learners.
  - The tuned rule collapses (0.8403) because small shares round to zero resource blocks; one reserved block per slice gives 0.9183, re-tuning on the packet-level network 0.9405.
  - With the packet-level model the MPC scores 0.9529 and the stochastic MPC 0.9607; MAPPO fine-tuned on the packet-level training days 0.9611 (10/10 seeds above MAPPO);
    perfect information 0.9733. On the holiday window and under events the informed stochastic MPC stays ahead of the fine-tuned actor.
  - **Replication on 32 city blocks (5x5) that no controller was trained on.** The refined actors' loss is general: against MAPPO they lose ground in 32/32 blocks on both windows, and their
    average lead on the twin (about +0.004) becomes a deficit (about -0.001). **MAPPO's lead over the stochastic MPC is not**: on these blocks the MPC is level on the week (0.9738 vs 0.9732, MAPPO above in 8/32)
    and ahead on the holiday window (0.9933 vs 0.9914, 32/32). A correct model is worth +0.008 to the MPC in the busier half of the blocks and nothing in the quieter half.
  - **A twin corrected with 24 measurements is nearly as good as the full packet-level model** (`robust_twin.py`; `robust_block.json`, `robust_centre.json`, `robust_measure.json`).
    Two numbers per slice are fitted to operating points measured in Simu5G, each chosen where the candidate models disagree most. On the 32 unseen blocks the stochastic MPC then
    scores 0.9774 on the week, 94% of the gain of the full model (70% from 12 points, 52% from 24 random ones), and beats MAPPO in 32/32 blocks.
    MAPPO trained further on such a twin scores 0.9595 on the training block (10/10 seeds above MAPPO) and beats MAPPO in 27/32 unseen blocks.
  - **The correction was then tested on three other packet-level networks under a protocol published before they were simulated** ([docs/Protocol_Other_Networks.md](docs/Protocol_Other_Networks.md);
    `other_networks.py`; 2,322 further Simu5G runs). It is replicated on all three: 78% of the full model's gain with bursty traffic, 95% with 1 ms slots, 82% with a maximum-C/I scheduler.
    Measurements have to come from the network at hand: points from the original network recover 29% and 34% on two networks and are worse than none under bursts. Single simulation runs are good enough.
    **The ranking of the learners is not replicated**: all of them fall behind the stochastic MPC, and the combined and distilled actors no longer lose to MAPPO.
  - **A twin can correct itself from normal operation** (protocol published first: [docs/Protocol_Self_Correcting_Twin.md](docs/Protocol_Self_Correcting_Twin.md); `self_correcting.py`; `self_correcting.json`).
    Refitted after every interval to the last day of met/missed delay targets, with no measurement campaign, it gives the stochastic MPC 99%, 96%, 92% and 94% of the full model's gain on the four networks.
    After an unannounced change of network it beats a twin with outdated measurements on all three, but under bursts it is worse than the uncorrected twin for the first four hours. By the next day it recovers 86% to 95%.
    With 1 ms slots 24 chosen measurements remain better. The verdicts come from the simulated network that also scores it.
  - **Forgetting faster removes those bad hours; a clever alarm is hardly better than a short memory** (protocol published first: [docs/Protocol_Change_Alarm.md](docs/Protocol_Change_Alarm.md); `change_alarm.py`; `change_alarm.json`).
    An alarm that drops outdated verdicts beats the one-day memory significantly after three of six sudden changes; the pass mark was four, so **it failed its own test**. It is never worse than the uncorrected twin on average after a change.
    A plain three-hour memory does the same almost everywhere and costs 1 to 8 points of the gain in stable operation. The alarm is clearly ahead only when the network turns to 1 ms slots.
  - **Outside the city centre: one pass, one miss** (protocol published first: [docs/Protocol_Other_Regions.md](docs/Protocol_Other_Regions.md); `other_region.py`; `other_region_outer.json`).
    On the 32 busiest blocks outside the centre, with a carrier that fits each block's traffic, 24 chosen points recover 96% and operation alone 99% of the full model's gain (31 and 30 of 32 blocks ahead).
    With the centre's carrier, too large for most of these blocks, **both missed the mark**: the average gain equals the full model's, but only 17 and 14 blocks are ahead. It comes from the eight busiest blocks (a split made after seeing the scores).
    MAPPO is again ahead of the actors refined on the twin on the week; on the holiday window only with the centre's carrier.
  - **The twin must be told the whole verdict** (`full_verdict.py`; a follow-up prompted by the test results, not an independent test). It saw only whether the delay target was met, not whether the traffic was carried.
    With a maximum-C/I scheduler it therefore believed that the busiest area's mMTC slice is safe up to 93% load; the truth is 79%. Told both, it believes 80%. The reward barely changes (+0.00004, not significant), because slices are seldom loaded that far.
  - **Is the packet-level judge itself right?** (`surface_check.py`; pass marks fixed before the simulations) It interpolates between simulated points. On 270 random decisions of three controllers, simulated with new seeds, its verdict was right every time, but none was a hard case.
    Within 10% of the limit it was right in 86% of 96 decisions, a single simulator run in 94%, so **it missed its mark there**; it is mostly too strict. Such decisions are rare (0.5% to 1.7%), so this is worth about 0.0005 of reward. Do not read anything into packet-level differences that small.
  - **Hedging instead of measuring does not work.** MAPPO trained on ensembles of randomly perturbed twins loses 0.0043 to 0.0077 on the training block (0/10 seeds above MAPPO)
    and is level with it on the unseen blocks; an MPC that plans over an ensemble loses 0.0045.
  - The gate judged by packets: false approvals stay below 1% of decisions, but with poor proposals 27% of all decisions are wrong rejections (2% with the packet-level model).
  - **Simu5G 1.7.0 defect found and corrected** (`src/digital_twin/simu5g_scenario/header_fix.patch`): the downlink scheduler reserves 4 header bytes per grant, fewer than NR segment
    headers need, so the last byte of a packet can wait for the user's next packet. Delays at low load were inflated (78 ms instead of 2.8 ms in one case).
- **MARL (25 cells, ten seeds each):** rich tuned rule (36 targets) 0.899 on the week, 0.968 on the holiday window; oracle rule 0.920 / 0.987.
  - Off-policy shared MADDPG (4,000 episodes): 0.898 +/- 0.006, gain over the rich rule -0.001 +/- 0.006 (8/10 seeds above it), so level with
    the rule on the week; +0.009 +/- 0.003 on the holiday window (10/10). Ensemble of the ten actors: 0.905.
  - IPPO / MAPPO (8,000 episodes): 0.9077 / 0.9080 +/- 0.0003, +0.009 over the rich rule on every seed (Wilcoxon p = 0.001);
    +0.015 on the holiday window, every seed.
  - On the holiday window the untuned expert rules fall below the equal split (0.826 current, 0.871 forecast vs 0.887); tuning restores their lead.
- **9 / 100 cells (5 / 3 seeds):** shared MADDPG 0.927 +/- 0.006 / 0.884 +/- 0.021, level with the rich tuned rule (0.928 / 0.887) and above the
  two-target tuned rule (0.909 / 0.865); the ensembles gain +0.026 / +0.025 over the latter on 7/7 days.
- **Forecast value:** the forecast recovers 20% of the current-to-oracle gap for the rule at 9, 25 and 100 cells (+0.029 reward, 7/7 days), 28% on
  the holiday window (+0.045, 9/9 days); not shown to help the learned controllers.
- **Forecaster ablation** (`forecast_ablation.json`, one seed per variant, equal budget): removing the graph, the per-cell scale or the whole-city
  training each stays within a few points of the full TGNN city-wide (week +18/+33/+31% MSE reduction vs persistence for the full model). Either
  transfer remedy alone fixes the old centre-trained failure (10.8x persistence's error came from a model with neither); the graph helps only
  slightly on the holiday window.
- **Model-predictive control** (`mpc_baseline.json`): an MPC that optimises against the twin's QoS model with tuned safety margins scores
  0.898 on the week and 0.981 on the holiday window, with or without the forecast; MAPPO beats it by +0.010 on the week (10/10 seeds) but only
  +0.001 on the holiday window. With the true next demand the MPC reaches 0.928 / 0.990, above every controller (optimisation bound).
- **Forecast-quality sweep** (`forecast_quality.json`): scaling the TGNN's error from 0x to 2x moves the default rule from 0.920 to 0.755,
  the MPC from 0.901 to 0.875 and the learners only from 0.911 to 0.902: the forecast matters to the rule, hardly to the MPC or the learners.
- **Digital Twin gate** (`gate_eval.json`, ten seeds, both windows): recovers the fallback reward for poor proposals; for the trained actor
  it approves 74% of proposals with 2.8% false approvals and 2.0% false rejections of all decisions, and leaves the reward unchanged. A
  conformally calibrated gate (alpha 0.05) is too conservative to be useful.
- **Forecasting baselines** (`forecast_baselines.json`): city-wide MSE reduction vs persistence at 10/30/60 min. On the held-out week the TGNN
  leads at 10 min (18/33/31% for eMBB/URLLC/mMTC vs LightGBM 11/29/28%, STID 10/28/29%) and 30 min; LightGBM draws level at 60 min.
  On the holiday window ridge, LightGBM and STID fall to about persistence on eMBB while the TGNN keeps 15/21/23% at 10 min.
  Seasonal-naive and time-of-day predictors are far worse than persistence at every horizon.
- **Forecaster seeds and Graph WaveNet** (`forecast_seeds.json`, 3 seeds each): the seed spread is under one point on the week.
  Graph WaveNet trained under the same budget beats our TGNN at every horizon (week 29.6 vs 27.4% at 10 min, 56.7 vs 51.8% at 60 min;
  holiday 23.7 vs 19.7% and 27.6 vs 17.0%). The TGNN stays ahead of ridge, LightGBM and STID at 10 and 30 min.
- **Transformer forecasters** (`forecast_transformers.py`, PatchTST and iTransformer, ~75k parameters, same budget, 3 seeds):
  on the week both beat the TGNN at every horizon (iTransformer 29.6/41.2/54.4%, PatchTST 28.3/39.8/53.9% vs TGNN 27.4/37.8/51.8%)
  but not Graph WaveNet. On the holiday window the channel-independent PatchTST is no better than the TGNN (18.8 vs 19.7% at 10 min),
  while iTransformer, which attends across cells, stays near Graph WaveNet at 10 min (23.1 vs 23.7%) and is unstable at 60 min.
- **Graph WaveNet in the control loop** (`gwn_control.json`): the better forecast helps the controllers that use it directly
  (default rule +0.006 on the week, 7/7 days; +0.010 on the holiday window, 9/9), the tuned rule a little (+0.003/+0.007),
  and the MPC and the learners not at all.
- **Uncertainty-aware MPC** (`uq_mpc.json`): margins set from per-cell conformal quantiles keep demand coverage near its target
  (91-94% on the week, 95-97% on the holiday window) where fixed margins give 78-92% and the point forecast 52-63%, at equal reward
  (0.901 vs 0.902 on the week, 0.982 vs 0.982 on the holiday window).
- **City-scale zero-shot control** (`city_control.json`, 16 test days, all 10,000 cells): the IPPO and MAPPO actors trained on 25 cells,
  run unchanged on the whole city, beat every rule on every seed and in every region (MAPPO +0.011 over the best rule city-wide on the week,
  +0.036 in the loaded centre) and come within 0.001 of the MPC (0.9939 vs 0.9944), in about 12 s per seed against 6,324 s for the MPC.
  On the 25 training cells, now with loaded neighbours, they beat the MPC (0.907 vs 0.897 on the week).
- **What the learned policy looks at** (`policy_explain.json`, 10 seeds per family): hiding the forecast at run time costs MAPPO
  0.061 reward, more than any other input (current demand 0.028, previous action 0.015). Replacing the forecast with current demand
  costs only 0.001, and perfect foresight gains only 0.003. The policy uses the forecast as its measure of the demand level, not as
  news about the next interval. This is why better forecasts barely help it. Locally, time of day moves its shares most.
- **What-if stress tests** (`whatif.json`, central 900 cells, 18 Dec): a flash crowd, a site outage, a 40% capacity loss and an
  interference spike that no controller was trained for. In the affected cells the learners fall behind the best rule or MPC on every
  seed (by 0.03, 0.12, 0.14 and 0.02). Around the outage their URLLC SLA drops to 32% against 90% for the tuned rule, because the
  actor cannot see capacity. Running MAPPO behind the twin gate recovers most of the loss (within 0.001-0.02 of the best controller;
  it beats the MPC on 7/10 seeds when the flash crowd is planned). The demo has a What-if lab for all four events.
- **Capacity-aware actor** (`marl_v2_events.py`, `marl_v2_events.json`, 2 variants x 10 seeds): MAPPO with one extra input
  (the cell's effective capacity), trained with a random event in 60% of episodes (events differ from the test events).
  On the held-out week it matches the original on ordinary traffic (0.908) and beats it under random events (0.898 vs 0.893,
  every seed above every original seed). In the what-if tests it closes 40-90% of the gap to the best controller with no gate:
  capacity loss 0.656 vs 0.547 (URLLC SLA 87% vs 58%), interference 0.819 (within 0.002 of the tuned rule), flash crowd
  0.582 vs 0.563, outage 0.345 vs 0.298. Under overload (outage, flash crowd) the twin gate is still better. Training on events
  without the capacity input gives most of the gain except under capacity loss (0.600).
- **Residual and URLLC-constrained actors** (`marl_v2_safe.py`, `marl_v2_safe.json`, 4 variants x 10 seeds):
  a *residual* actor multiplies the tuned rule's split by softmax(z) (zero-initialised, so it starts at the rule);
  a *constrained* actor is Lagrangian MAPPO with a 99.5% URLLC target (dual ascent on the multiplier). The residual actor,
  trained on ordinary traffic only, matches MAPPO on the held-out week (0.908, URLLC 99.1% vs 92.3% for the tuned rule),
  scores 0.8994 under random events (0.8983 capacity-aware, 0.8932 MAPPO; worst-episode URLLC 98% vs 65%; only the combined actor below does better),
  and in the unseen what-if tests matches or beats the tuned rule everywhere (outage 0.414 vs 0.415 with URLLC 90%;
  capacity loss and interference better on 10/10 seeds). The constrained actor reaches 99.6% URLLC under random events
  but only 68% around the unseen outage. The constraint does protect the tail of its training distribution (worst 10% of
  cell-episodes miss URLLC 3.4% of the time vs 22.9% for MAPPO); the rehearsed outage loads its receiving cells to 2.9x
  capacity, against at most 1.6x in 705 sampled training outages (`event_severity.json`): it does not extrapolate.
- **Residual actor under traffic-mix shift** (`marl_v2_safe_shift.json`, no retraining): MAPPO loses to the rule
  (6G growth 0.734 vs 0.762), but the residual actor scores 0.787 on 6G growth and 0.750 on massive IoT, above the
  re-tuned rule (0.762, 0.735) and the actor trained on randomised mixes; placed on the rule re-tuned for massive IoT it
  scores 0.755 with 99.8% URLLC compliance.
- **Residual actor city-wide, zero-shot** (`city_safe.py`, `city_safe.json`): level with the MPC over all 10,000 cells on the
  week (0.9944) and better in the loaded centre (0.9561 vs 0.9526; MAPPO 0.9523), every seed above the MAPPO mean, at
  ~15 s per seed against 6,324 s for the MPC.
- **Residuals on other bases** (`residual_plus.py`, `residual_plus.json`, `residual_plus_city.json`, 2 variants x 10 seeds,
  no event or new mix seen in training or selection):
  - *The floor:* the residual's 1% share floor alone lifts the tuned rule from 0.8775 to 0.8921 (URLLC 92.3% -> 96.5%), about
    half of the residual's gain; the learned correction adds +0.016 on top in every test, 10/10 seeds.
  - *Residual on the MPC:* beats the MPC on every seed on the week (0.9036 vs 0.8979, 7/7 days) and under events (0.8939 vs
    0.8884), but stays below the residual on the rule (0.9080) and loses to the MPC under new mixes (massive IoT 0.752 vs
    0.776, 0/10 seeds above). A residual base should be systematically wrong in a learnable way, not merely strong.
  - *Residual on the energy rule* (u = 0.5, reward minus 0.1 x active): saves 13.0% of the power at service 0.906 on the
    week (energy MAPPO at the same price: 9.8% at 0.907) and 26.3% on the holiday window (15.9%); keeps the rule's robustness
    (events 0.897 vs 0.890, 6G growth 0.785 vs 0.730, massive IoT 0.749 vs 0.697). City-wide, zero-shot: 53.6% of the
    always-on energy saved at reward 0.9932 and 99.9% URLLC, against 25.5% at 0.9930 for energy MAPPO (always-on MAPPO 0.9939).
- **Stochastic multi-step MPC** (`smpc.py`, `smpc.json`, `smpc_city.json`): plans H steps ahead (exact DP over the 861
  candidates) for the expected reward over 8 conformal residual scenarios, normalised by the recent traffic level; H, the
  scenario scale and the interference price tuned on validation days. One step: 0.9069 on the week (MAPPO 0.9080, 9/10
  seeds above; the margin MPC 0.8979), 0.9840 on the holiday window (MAPPO 0.9823, 0/10 above), 0.8983 under
  random events (MAPPO 0.8932, residual actor 0.8994; tail miss 6.2%), and far ahead of the learners trained on ordinary traffic under both new mixes (6G growth 0.797, massive IoT 0.794). Three steps add
  nothing (0.9064), and even with perfect information a 4-step plan gains less than 0.0001 over one step: the horizon does not
  matter for this reward, the uncertainty treatment does.
  City-wide, zero-shot (quantiles pooled over the 25 training cells): 0.9948 on the week (MPC 0.9944, MAPPO 0.9939, all
  10 seeds below), 0.9560 in the loaded centre (residual actor 0.9561), at about 8x the MPC's computation (14 CPU-hours).
- **Distilling the stochastic MPC into the actor** (`smpc_distill.py`, `smpc_distill.json`, `smpc_distill_city.json`, 10 seeds):
  DAgger on the MPC's splits, then 4,000 MAPPO episodes on the reward. No controller scores higher on the week: 0.9091 (MAPPO 0.9080,
  teacher 0.9069; above MAPPO on 7/7 days, worst seed 0.9087 above MAPPO's best 0.9084), at an actor's cost instead of 59 ms
  per decision. The teacher makes the difference: MAPPO with the same extra input (recent traffic level) but no teacher scores
  0.9077. Only part of the teacher's robustness is inherited (6G growth 0.764 vs 0.797, massive IoT 0.715 vs 0.794), and the
  residual actor stays best under events. City-wide, zero-shot: level with MAPPO (0.9940) and 0.9542 in the loaded centre
  (MAPPO 0.9523, teacher 0.9560).
- **Teaching on random traffic mixes** (`smpc_mix.py`, `smpc_mix.json`, `smpc_mix_city.json`, 10 seeds + a no-teacher control):
  closes most of the robustness gap. 6G growth 0.796 (teacher 0.797, control 0.790, residual actor 0.787), massive IoT 0.781
  (0.794, 0.756, 0.750), with 0.9089 on the week and 0.9844 on the holiday window. The test mixes are new points inside the
  training range. The residual actor stays best under random events (0.8994 vs 0.8951).
  City-wide, the randomisation matters and the teacher does not: in the loaded centre the taught actor scores 0.9559 and the
  untaught control 0.9560, level with the stochastic MPC (0.9560; plain MAPPO 0.9523).
- **One actor with all three remedies** (`combined.py`, `combined.json`, `combined_city.json`, `whatif_combined.json`, 10 seeds
  x 3 variants): residual on the tuned rule, taught by the stochastic MPC, on random mixes and events. Best on the 25-cell week
  (0.9091), holiday (0.9848), random events (0.9008, tail miss 4.3%) and 6G growth; massive IoT 0.779 (MPC 0.794). **It fails
  around a severe site outage** (URLLC 72% vs the rule's 90%: 2.9x load vs 1.6x in training); the variant without the teacher
  does not (89%). The unchanged twin gate recovers it to 84% (unplanned) / 90% (planned) at a cost of at most 0.002 elsewhere.
- **Four times the training budget** (`budget.py`, `budget.json`, 10 seeds, paired): MAPPO for 32,000 instead of 8,000 episodes
  gains 0.0006 on the week (8/10 seeds), nothing on the holiday window or under events, and loses 0.008 under the 6G growth mix.
- **Energy-aware slicing** (`energy.py`, `energy.json`, `energy_city.json`): the idle share is switched-off capacity, and cell
  power follows the EARTH macro base-station model (1344 W on, 450 W asleep). MAPPO trained on reward minus beta x active
  fraction dominates the trade-off on the held-out week. At beta 0.1 it saves 9.8% of power at service reward 0.907 (always-on
  MAPPO 0.908); at beta 0.2 it saves 12.4% at 0.905. A muting MPC gives 14.5% at 0.881, and a muting rule 13.7% at 0.876.
  Run zero-shot on all 10,000 cells for a week, the beta 0.2 actors save 39% (885 of 2,258 MWh, about 46 GWh a year) at
  reward 0.993 vs 0.994 and an unchanged URLLC SLA (99.8%). The demo has an energy panel.
- **Statistics** (`stats_extra.json`): Holm-corrected Wilcoxon p = 0.006 for the PPO-family gains on both windows, Cohen's d_z about 20;
  the off-policy learner's bootstrap interval on the week includes zero. The shared actor takes 0.18 ms per decision for 25 cells and
  28 ms for 10,000 cells on one CPU thread.
- **Simu5G load sweep:** the surrogate agrees with the packet-level load sweep on ordering (rank correlation 0.90 on the corrected build, 0.93 before) but not on shape (knee at 68% vs 93% of capacity)
  (`simu5g_sweep.json`). On a Simu5G-shaped curve the learned controllers still lead (`marl_v2_simu5g.json`).
- **SSL:** no gain on 5G-NIDD or on the Milan forecaster (`ssl_milan_*.json`, two runs per variant): a negative result.
- **Thesis:** `thesis/` holds the document as submitted in October 2026, unchanged; later results are listed in `thesis/ADDENDUM.md`. LaTeX source and PDFs (`A09_Thesis_FULL.pdf`, plus `A09_Thesis_COLOR_pages.pdf` and `A09_Thesis_BW_pages.pdf` for printing).
- **Papers:** `papers/technical/` (which slicing controllers survive outside the twin; full version of 23 pages plus `supplement.tex`), `papers/tnsm/` (the same study cut to
  10 pages for IEEE TNSM; its supplement is assembled from the full version by `assemble.py`) and `papers/survey/` (DT-assisted slicing
  with SSL/TGNN/MARL, target IEEE COMST), all in the `ieeecolor` journal style. The technical paper's tables and numbers are generated
  from the result files by `src/unified/paper_numbers.py` (into `papers/technical/generated/`); do not type results into it by hand.

### Reproducing

Run the SSL scripts directly rather than importing them (`src/ssl` shadows
Python's standard-library `ssl` module):

```bash
python src/ssl/train_masked_reconstruction.py <5g_nidd Combined.csv> reports/nidd_ssl_full --epochs 10 --batch-size 512
python src/ssl/evaluate_embeddings.py <Combined.csv> reports/nidd_ssl_full/best_model.pt reports/nidd_ssl_full/evaluation_stratified.json
python src/ssl/milan_ssl.py <milan full-scale data dir> reports/milan_ssl_full --max-files 1 --max-rows 500000 --epochs 8
python src/tgnn/train_milan_forecast.py <milan data dir> reports/milan_ssl_full/best_milan_model.pt reports/tgnn_milan_forecast --max-files 1 --max-rows 500000
python src/marl/tune_maddpg.py          # needs the full B5G release; edit ROOT at the top
python src/unified/forecast_city_v2.py     # city-wide TGNN forecaster, trained on 39 days (see docs/Unified_Data_and_MARL.md for the full list)
python src/unified/forecast_value_v2.py && python src/unified/marl_v2_best.py train 0   # value of the forecast; the long-trained MARL
python src/unified/ssl_nidd.py           # SSL label-efficiency study on 5G-NIDD
python src/unified/figures.py
python src/unified/twin_dataset.py --block 20 --days 364    # Digital Twin dataset (needs the Milan files)
python -m pytest tests/ -q

# Papers (ten seeds per learner at 25 cells; a second, holiday test window 23-31 Dec)
python src/unified/marl_v2_best.py train <seed>          # seeds 0-9;  marl_v2_ppo.py train <ippo|mappo> <seed> likewise
python src/unified/forecast_ablation.py train <no_graph|global_scale|core_only> && python src/unified/forecast_ablation.py report
python src/unified/paper_stats.py         # every 25-cell checkpoint and rule on both test windows, CIs over seeds
python src/unified/mpc_baseline.py        # MPC on the twin model (current / forecast / oracle), tuned on training days
python src/unified/forecast_quality.py    # forecast-error sweep for rule, MPC, IPPO, MAPPO (after mpc_baseline.py)
python src/unified/gate_eval.py           # gate false-approval / false-rejection rates, conformal variant
python src/unified/forecast_baselines.py  # seasonal, ridge, LightGBM, STID and TGNN at 1/3/6 steps, MAE/RMSE/NRMSE
python src/unified/stats_extra.py         # IQM, bootstrap CIs, Cohen's d_z, Holm correction, actor inference time
python src/unified/packet_surface.py report 5   # packet-level re-scoring; also: finetune <seed>, centre 5, gate 5, why 3
python src/unified/robust_twin.py measure 4     # twin corrected with a few measurements; also: train <cont|ens|ens_s|cal> <seed>, block 4, centre 4
python src/unified/other_region.py score outer 4   # the same controllers in other places (first: data outer); fetch, data trentino, score trentino for the second region
python src/data/archive.py verify         # checks the git-ignored checkpoints and caches against data/MANIFEST.json
python src/unified/paper_numbers.py       # writes papers/technical/generated/*.tex and the paper figures
```

If the project drive is offline, copy `milan_full_grid_62d.npy` to a local folder and set `FYP_TWIN_BASE` to it.

### Known issues and open work

- B5G slice numbers repeat across slice types; the environment keys agents by
  slice-list position (a bug here once invalidated every MARL number — fixed, with a regression test).
- SLA thresholds are not calibrated (needs the Farreras et al. definition of `delta`); the reward's
  latency / packet-loss / SLA terms are inactive because B5G never populates those fields.
- SSL is trained per dataset; no joint NIDD + Milan representation yet.
- NeversNet5G UE identities cannot be linked across the four main parts (dataset limitation).
- `torch_geometric_temporal`'s `GConvGRU` does not install on Windows; it does build in WSL2 Ubuntu, but
  `TGNNPredictor` still uses a plain `GRUCell`.
- The orchestrator still uses placeholder SSL embeddings for B5G and an untrained TGNN.
- The twin's QoS is a calibrated surrogate, not a packet-level simulator. The packet-level check covers one partition at a time with static users and Poisson arrivals: no mobility,
  and interference only as a loss of capacity. A closed loop inside the simulator is still open.
- All studies reuse the same test weeks; the city-centre blocks, the blocks outside the centre and the packet-level network are the checks that were not used while developing the controllers. One city only: the test in Trentino
  is written and its protocol published ([docs/Protocol_Other_Regions.md](docs/Protocol_Other_Regions.md)), but Harvard Dataverse was offline when it was due.
- Ten seeds per learner only at 25 cells; 9 and 100 cells have 5 and 3 seeds (a 100-cell run takes about two hours on the CPU).
- Plain MAPPO loses to the tuned rule when the traffic mix changes without retraining; the residual, random-mix and combined actors do not, but they transfer less well to packet level.
- Around an outage heavier than any in training, learned controllers need the gate or a rule to fall back on.

## Getting started

```bash
python src/data/download_datasets.py all   # robertbotez + b5g + the 5 Kaggle datasets
```

See [`data/raw/README.md`](data/raw/README.md) for what each dataset contains,
what's deferred due to disk space (NeversNet5G full, Milan full), and which
pipeline stage (SSL / TGNN / MARL) each one is best suited for.

## Project docs

- [`docs/Literature_Review_Notes.md`](docs/Literature_Review_Notes.md) — 16 papers reviewed across Digital Twin, SSL, GNN/TGNN, and MARL/DRL for slicing.
- [`docs/Protocol_Other_Regions.md`](docs/Protocol_Other_Regions.md) — plan, committed before scoring, and results of the test in other places.
- [`data/simulations/`](data/simulations/) — the result of every single Simu5G run behind the packet-level tables.
- [`docs/Audit_2026-12.md`](docs/Audit_2026-12.md) — line-by-line audit of the evaluation code and of the paper's claims (27 December 2026).
- [`docs/Progress_Notes.md`](docs/Progress_Notes.md) — running log of meetings and progress against the 11 Jul 2026 kickoff action items.
- [`docs/Review1_Work_Split.md`](docs/Review1_Work_Split.md) — the 4-person work split for review 1, with per-person `docs/team/<person>/{requirements,design,tasks}.md`.
- [`docs/architecture/`](docs/architecture/) — module interface contracts, the end-to-end system diagram, and a draft graph schema.

## Novelty position

No surveyed paper combines all four pillars (SSL + TGNN + Digital Twin + MARL)
for 6G slicing; the recurring gap across Digital-Twin/DRL papers is that they
react to observed state rather than predicting it. This project's claimed
contribution is inserting an SSL→TGNN predictive stage ahead of the MARL
controller, validated inside a Digital Twin sandbox before any policy touches
a live network.
