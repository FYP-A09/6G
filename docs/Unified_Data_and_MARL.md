# Unified data, synthetic dataset, and why MARL

Response to the supervisor's review comments (12 Oct 2026):

1. Look for unified data that connects everything.
2. Why MARL, why not a single agent? (section 2)
3. If unified data is not available, create it synthetically.
4. Which datasets do the papers use?

**December 2026 results are in section 6**; sections 1 to 5 are the October study.

Numbers in this document come from `reports/unified/` and can be regenerated with
the commands at the end.

## 4. Which datasets do the papers use?

All 16 papers in `docs/Literature_Review_Notes.md`:

| # | Paper | Data used | Kind |
|---|---|---|---|
| 1 | Ali & Arslan (2025), AI-driven DTs for slicing with NTNs | Custom Python 5G simulator, 50 UEs, 20 MHz | Own simulator |
| 2 | Li et al. (2026), multi-agent learning for RAN slicing | NS-3 RAN slicing simulator | Own simulator |
| 3 | Chowdhury et al. (2025), semantic slicing framework | None (conceptual, Python/TensorFlow) | None |
| 4 | John (2026), GAN-enhanced DRL for semantic slicing | Custom 6G slicing simulator, GAN-generated traffic | Own simulator |
| 5 | MARL for vehicular slicing (2023) | Mininet emulator + Ryu SDN controller | Own emulator |
| 6 | Native network DT architecture for 6G (2025) | Operator-inspired signalling-storm scenario, no public data | Private |
| 7 | Attention to virtualization, slicing-aware DTs (2025) | Docker UPF measurements + extended OMNeT++ | Own testbed + simulator |
| 8 | GNN-based DT for slicing management (2022) | NSFNET (14 nodes), GEANT2 (24), synthetic 50-node topologies | Public topologies + synthetic |
| 9 | SSL for wireless networks, survey (2024) | None (survey) | None |
| 10 | Net2Net, SSL network representation (2025) | Cora, Citeseer, DBLP, PubMed, GitHub, Facebook, LastFM Asia, Twitch | Public graph benchmarks (not telecom) |
| 11 | Encrypted traffic classification with SSL (2022) | Self-generated SDN traffic (Mininet + D-ITG) | Own generated |
| 12 | Network slice mobility for 6G (2022) | Discrete-time simulation | Own simulator |
| 13 | Slicing for AI (2025) | Mobile-health dataset, 245,921 samples | Public, not telecom |
| 14 | Self-supervised spatiotemporal GNN for traffic (2023) | METR-LA, PEMS-BAY, PEMS03/04/07/08 | Public road traffic |
| 15 | DRL for end-to-end slicing (2023) | OpenAirInterface / FlexRAN testbed | Own testbed |
| 16 | Self-optimizing 6G via network DT intelligence (2026) | Telecom Italia Milan | Public cellular traffic |

Summary: 8 of 16 generate their data with their own simulator, emulator or
testbed, one more builds synthetic topologies, three use non-telecom benchmarks,
one uses private operator data, and two use none. Only one uses public cellular
traffic (Milan, which we also use). **No paper uses a public dataset that unifies
topology, per-slice traffic, QoS and allocation decisions**; generating the data
is the normal practice in this literature.

## 1. Is there unified data?

What "unified" needs, one record joining: network topology, per-cell traffic over
time, per-slice demand, QoS (latency, jitter, loss), SLA outcome, and the
allocation action with its reward.

| Dataset | Topology | Traffic over time | Slice types | QoS | Actions / reward |
|---|---|---|---|---|---|
| Telecom Italia Milan (we hold, 62 days) | Grid layout only | Yes, 10-min, 10,000 cells | Services (internet/call/SMS), not slices | No | No |
| NeversNet5G (we hold) | gNB/UE positions | Yes, per UE | No | SINR/CQI/throughput | No |
| B5G slicing, Farreras et al. 2024 (we hold) | Transport topologies | No (static samples) | eMBB/URLLC/mMTC | Recorded `delta` only; latency/jitter/loss null in 0 of 4,350 sampled slices | Admission scenarios, no action log |
| 5G-NIDD (we hold) | No | Flows | No | No | No |
| 6G RAN telemetry FL, Kaggle (we hold) | No | Yes, 200 clients x 150 windows | Slice mix proportions | PRB load, p50/p95 latency, SLA flag | Reward column, no actions |
| DeepSlice / Kaggle slicing sets (we hold) | No | Day/time fields | Slice label | Packet loss and delay budgets | No |
| Botez et al. 6G slicing (we hold) | No | No | 6G slice classes | Latency/jitter/loss budgets | No |
| O-RAN slicing traces (e.g. Colosseum/ORANSlice work) | Single-cell testbeds | Yes | eMBB/URLLC | PRB, throughput, latency | Release not confirmed |

Web search (Oct 2026) found nothing that combines all six. The closest public
sources are the Farreras B5G set, which is transport-only with no RL action
logs, and O-RAN slicing traces, which are single-cell with no confirmed data
release. So the answer to (1) is no, and we followed (3).

## 3. The synthetic unified dataset

We built one, grounded in real data wherever real data exists (`src/unified/`):

| Piece | Source |
|---|---|
| Traffic per cell, every 10 minutes | Real: Telecom Italia Milan |
| Topology | Real: the Milan grid's cell layout and geographic adjacency |
| Slice demand | Milan's three services mapped to slices: internet → eMBB, calls → URLLC, SMS → mMTC |
| Latency, jitter vs load | Calibrated: curves fitted to the public 6G RAN telemetry dataset (30,000 windows) |
| Loss, SLA | Rules from the same SLA targets as our B5G environment |
| Interference between cells | Modelled: capacity falls with neighbours' load |
| Actions, rewards | From an environment that can be run live or logged to disk |

Two products:

- **Short dataset for the experiments** (`src/unified/dataset.py`): 7 days x 100 cells,
  100,700 rows, with the TGNN forecast and a logged behaviour policy. Sample:
  `reports/unified/unified_dataset_sample.csv`.
- **Digital Twin dataset** (`src/unified/twin_dataset.py`), 393.6 million rows x 122 columns in two builds:
  - **Core year:** 364 days x 400 cells x 6 scenarios (baseline, events, 6G growth, energy saving, industrial URLLC, massive IoT).
  - **Full city:** all 10,000 Milan cells x 62 recorded days x 3 scenarios.

  It also carries injected events (flash crowds, outages, interference, URLLC bursts, mMTC storms,
  degradations), multi-horizon forecasting targets, 3GPP CQI/MCS, EARTH energy, and noisy
  telemetry with gaps. Datasheet: `docs/Unified_Twin_Dataset.md`.

**Is it realistic?** Two checks (`reports/unified/dataset_checks.json`):

- Traffic keeps Milan's real daily cycle (about 19 Mbps per cell at 5 am, about 51 Mbps
  in the afternoon), because it is Milan's traffic.
- eMBB SLA rate against load, compared with the reference dataset's own SLA label.
  With a deterministic latency model the match was poor (mean gap 0.086: SLA flipped
  from always met to never met at 68% load). Adding per-window latency variation
  (one parameter, σ = 0.21, fitted to that reference curve) brings the mean gap to
  **0.021** across 15 load bins, e.g. 0.934 vs 0.919 at 57% load and 0.231 vs 0.264 at
  77%. Because σ was fitted on this curve, this is a goodness-of-fit, not an independent
  test.

Limits: QoS is a calibrated model rather than a packet-level simulation; the
reference telemetry is itself simulated by its authors; the slice mapping and
interference coupling are assumptions, kept in one config (`ModelConfig`) so they
can be varied.

## 2. Why MARL and not a single agent?

Every number below is on a **held-out week** (16-22 Dec 2013, days 45-51), never used for training,
tuning or checkpoint choice; the unit is the mean reward of one day, 7 days per run. Controllers are trained
on days 1-40 and see the TGNN v2 forecast (section 5). Reward 1.0 means every SLA met and all demand served.
Code: `src/unified/marl_v2*.py`; results: `reports/unified/marl_v2_*.json`.

Two learners, the same reward and the same training budget:

- **Single agent:** one centralised actor sees every cell (state = N x 17) and outputs every cell's slice
  shares (N x 4). Run with two actor learning rates (1e-4 and 3e-4); the better is reported.
- **MARL:** one actor shared by all cells, each acting on its own 17 local features, with a critic that also
  sees the mean of its grid neighbours' observations and actions and a team reward mixing each cell's reward
  with its neighbours'.

And three non-learning references, because beating a badly tuned rule proves little:

- **Equal split.**
- **Expert rules:** URLLC and mMTC capacity sized to a target utilisation, the rest to eMBB. The *untuned* version
  uses hand-set targets (0.50 / 0.65). The *tuned* version has those two targets chosen by grid search on the training
  days (for 25 cells: 0.4 / 0.4), with the forecast or with current demand.
- **Expert rules on the true next demand** (an upper bound for this rule).

### 2.1 The single agent does not scale; MARL does

1,000 episodes for every learner, final checkpoint, 2 seeds (100 cells: 1 seed):

| Cells | MARL | Single agent (best of 2 rates) | Equal split | Expert, untuned + forecast | Expert, tuned + forecast | Actor parameters, MARL / single |
|---|---|---|---|---|---|---|
| 9 | **0.926** (0.929, 0.923) | 0.442 | 0.785 | 0.825 | 0.909 | 19,332 / 114,468 |
| 25 | **0.833** (0.894, 0.773) | 0.337 | 0.750 | 0.804 | 0.877 | 19,332 / 200,548 |
| 100 | **0.857** (0.857) | 0.284 | 0.735 | 0.794 | 0.865 | 19,332 / 604,048 |

- **The single agent is far worse at every size and gets worse as the network grows** (0.442 at 9 cells, 0.284 at 100),
  below even equal split. This is not a learning-rate effect: both rates give about the same result, and its training reward
  barely moves between episodes 500 and 1,000 at 25 and 100 cells (0.31 to 0.32; 0.28 to 0.28). Its input and output grow with the number of cells (400 outputs at 100 cells) and its actor with them.
- **MARL's actor stays at 19,332 parameters** at every size, because every cell's experience trains the same actor.
  It can be applied to a network of any size.
- **It matches how a RAN is run:** each cell decides from its own and its neighbours' measurements, with no central
  controller collecting the whole network's state every 10 minutes and no single point of failure.
- **With this short budget MARL is about level with the tuned expert rules** (better at 9 cells, worse at 25 and 100: 0.926 vs 0.909 at 9 cells, 0.833 vs 0.877 at 25,
  0.857 vs 0.865 at 100), and at 25 cells the two seeds disagree (0.894, 0.773). Section 2.2 shows what longer training does.

### 2.2 Trained long enough, MARL beats the tuned expert rules (25 cells)

The 1,000-episode runs were still improving. With **4,000 episodes and the checkpoint chosen on validation days 41-44**
(`marl_v2_best.py`), three seeds reach 0.899, 0.899, 0.903, and the average of the three actors is **0.904**.

| 25 cells, held-out week | Reward |
|---|---|
| Equal split | 0.750 |
| Expert rules, untuned, current demand | 0.775 |
| Expert rules, untuned, with forecast | 0.804 |
| Expert rules, tuned, current demand | 0.847 |
| Expert rules, tuned, with forecast | 0.877 |
| MARL, 2,000 episodes, final checkpoint, 3 seeds | 0.881 ± 0.021 |
| **MARL, 4,000 episodes, validation-selected, 3 seeds** | **0.900** (0.899, 0.899, 0.903) |
| **MARL, ensemble of those 3 actors** | **0.904** |
| Expert rules on the true next demand (upper bound for the rule) | 0.920 |

- **MARL beats the tuned expert with the forecast by +0.026 (95% CI +/-0.005) for the ensemble, positive on 7 of 7 days;**
  each seed alone gains +0.022, +0.022, +0.025, also on 7 of 7 days. Against the tuned expert on current demand it gains +0.057.
- **Where the gain comes from** (`marl_v2_diagnosis.json`): MARL reserves about twice the expert's capacity for URLLC and mMTC
  (23% / 9% of each cell against 11% / 4%),
  so those slices meet their SLA 99% / 100% of the time against 80% / 61%,
  and it gives up a little eMBB (68% against 72% SLA, 92.4% against 94.8% of demand served).
  That is the trade the reward asks for, found from data rather than set by hand. The grid-searched expert finds a similar
  trade with two numbers, which is why it is the right opponent.
- **Tricks that did not help.** Letting each actor see its neighbours' observations (0.899), starting from the tuned expert and learning a
  correction (0.894), or both (0.892), single seed each, add nothing measurable to plain MARL trained long (0.899-0.903).
  An expert-regularised actor loss (TD3+BC form) without the forecast reached 0.844 (3 seeds), no better than plain MARL.
- **Seed instability matters.** The final-checkpoint runs span 0.864-0.904; choosing the checkpoint on validation days removes most of that spread (0.899-0.903) and is what turns "ties the expert" into "beats it".

![MARL against references](figures/unified_marl_best.png)
![Reward against network size](figures/unified_marl_vs_single.png)

### 2.3 The forecast helps both controllers; a changed traffic mix does not favour MARL

- **Expert rules.** On the held-out week the TGNN forecast lifts the untuned expert by +0.029 reward (95% CI +/-0.006, positive on 7/7 days at 25 cells, similar at 9, 49 and 100),
  recovering about 20% of the gap to the true next demand; the tuned expert gains +0.030.
  "Same time yesterday" used as the forecast is *worse* than current demand (0.758 vs 0.775).
  The first study, on 2 test days, had shown +0.04 to +0.05.
- **MARL.** With the forecast MARL scores 0.881 ± 0.021 and without it 0.851 ± 0.077 (3 seeds each, 2,000 episodes, final checkpoint): a gain of
  +0.030, but the seeds overlap, so it is not established. The earlier "forecast does not help MARL" result (0.765 vs 0.778) came from a 300-episode run on 5 days and is superseded.
- **A changed traffic mix.** Trained and tuned on ordinary traffic and scored *without retraining* on a 6G-growth mix (eMBB x1.3, URLLC x2, mMTC x3) and a massive-IoT mix (mMTC x10):

| Held-out week | Equal split | Tuned expert + forecast | MARL + forecast | MARL, no forecast |
|---|---|---|---|---|
| Recorded traffic | 0.750 | 0.877 | 0.881 ± 0.021 | 0.851 ± 0.077 |
| 6G-growth mix | 0.615 | 0.762 | 0.724 ± 0.028 | 0.692 ± 0.062 |
| Massive-IoT mix | 0.666 | 0.725 | 0.672 ± 0.024 | 0.685 ± 0.015 |

  The trained controllers lose to the hand-tuned rule once the mix changes. So the case for MARL here is *finding the policy from data without hand
  tuning and scaling to any number of cells*, not robustness to shifts it was not trained on.

### 2.4 What this does and does not show

1. Against a single centralised agent, shared-parameter MARL is much better and scales; this is the answer to "why not a single agent".
2. Against a well-tuned rule, MARL is better by about 0.03 reward at 25 cells when trained long with checkpoint selection, and only equal to it with a short budget.
3. The result at 25 cells has not been repeated at 9 and 100 cells with the long protocol (4,000 episodes would take hours at 100 cells), 100 cells has one seed in the scaling table, and every number is one
   region, one week and a calibrated surrogate environment, not a packet-level simulator.
4. The expert baseline has two tuned numbers; a richer tuned baseline (per-hour targets, per-cell targets) might close part of the gap.
5. Decision time is not a differentiator at this size: both take about 0.1-0.2 ms per decision on a CPU.

The first study (`reports/unified/results.json`: 5 training days, 300 episodes, 2 test days) is **superseded** by everything above.
It under-trained both learners and is kept only for the record.

## 5. The forecaster (TGNN v2) and self-supervised learning

**Forecaster** (`src/unified/forecast_city_v2.py`; `reports/unified/forecast_city_v2.json`). The GraphSAGE + GRU model, trained on 39 real days (days 5 and 6 held out entirely),
random 32 x 32 patches of the grid, per-cell scaling, "same time yesterday" and time of day as inputs, a residual head with no ceiling, validation on days 41-44.
Test: the held-out week, every one of the 10,000 cells. Improvement in mean squared error over repeating the last value:

| Cells | Trained on 5 days (earlier) | Trained on 39 days (v2) |
|---|---|---|
| 100 block cells | -12% / +17% / +21% | **+21% / +36% / +35%** |
| 300 cells around | -49% / +8% / +7% | **+15% / +33% / +32%** |
| 9,600 outer cells | -34% / +9% / +5% | **+18% / +34% / +31%** |
| All 10,000 cells | -34% / +9% / +7% | **+18% / +33% / +31%** |

(eMBB / URLLC / mMTC.) Training length was the problem: the 5-day version of the same model is worse than persistence on eMBB in this week.
A first forecaster trained only on the 100 central cells over-predicted the quiet outer cells and was 10.8 times worse than persistence there, which is why the
city version uses per-cell scaling and patch training. Seasonal baselines are much worse than persistence at a 10-minute horizon
("same time yesterday": 7 to 8 times its eMBB error; 4.7 times in an independent check on raw data), so persistence is the baseline to beat.
![City forecaster](figures/unified_forecast_city.png)

**Self-supervised learning** (`src/unified/ssl_nidd.py`; `ssl_nidd.json`, `ssl_nidd_scarf.json`). The first 5G-NIDD evaluation was flawed:
807,235 of 1,215,890 flows (66%) are exact duplicates, so identical flows sat in both train and test, and row-index columns leaked identity.
After de-duplication (408,655 flows), dropping identifier columns, a stratified split, and nine attack classes, we tested masked-feature and contrastive (SCARF) pretraining with 50 to all labelled flows:

| Labelled flows | Raw features, LightGBM | Raw features, MLP | SSL embedding (masked), logistic regression | Fine-tuned encoder (contrastive) | Raw + contrastive embedding |
|---|---|---|---|---|---|
| 50 | 0.643 | 0.694 | 0.627 | 0.688 | 0.690 |
| 200 | 0.852 | 0.858 | 0.763 | 0.850 | 0.848 |
| 1,000 | 0.905 | 0.895 | 0.859 | 0.894 | 0.888 |
| 5,000 | 0.919 | 0.911 | 0.901 | 0.901 | 0.915 |
| 20,000 | 0.932 | 0.924 | 0.913 | 0.925 | 0.924 |
| all | 0.936 | 0.925 | 0.912 | 0.929 | 0.926 |

Macro-F1 on 81,731 unseen flows (5 label draws up to 5,000 labels, 2 above). Raw features reach 0.926 to 0.936, against the old 0.708, so most of the earlier gap was the leakage.
**Pretraining never gives a reliable advantage over raw features at any label budget**: it is no better than the best raw-feature model at any budget (at 50 labels LightGBM itself is the weakest, but a raw-feature MLP or logistic regression, 0.694 and 0.704, beats the fine-tuned encoder, 0.688), it ties with all labels, and it adds at most +0.014 to a linear model at 1,000 to 5,000 labels.
This is a negative result and is reported as one.
![SSL label efficiency](figures/unified_ssl_label_efficiency.png)

## 6. Update, 23 December 2026: what changed since October

Sections 1 to 5 are the October study. The points below supersede them where they differ; details and all numbers are in `README.md`
("Final results") and in `papers/technical/`.

- **Learners.** Ten seeds each. IPPO and MAPPO replaced the off-policy learner as the main one: 0.908 on the week against 0.899 for a rule with 36 tuned
  targets, better on every seed. The gain over a *well-tuned* rule is therefore about 0.01, not the 0.03 of section 2.4, which was measured against a rule with two targets.
- **Optimisers.** A model-predictive controller scores 0.898, a stochastic one that plans over conformal forecast scenarios 0.907. Looking further than one step ahead adds nothing.
- **Changed traffic mix.** No longer a loss: actors trained on random mixes, or built as a correction to the tuned rule, score 0.796 and 0.787 on the 6G-growth mix against 0.762 for the re-tuned rule.
- **Gate.** The unified pipeline has a one-step approve/reject gate, audited for false approvals and false rejections.
- **Forecasters.** Graph WaveNet and two transformers beat our TGNN on the held-out week (three seeds each). The controllers barely depend on this.
- **City scale.** The actor trained on 25 cells controls all 10,000 zero-shot, within 0.001 of the MPC.

### 6.1 Judged by packets instead of the twin's own formula

All rewards above come from the calibrated surrogate, which is also the model inside the MPC and inside the gate. `src/unified/packet_surface.py` replaces only the
network's answer by a surface of 750 Simu5G simulations: three traffic classes, eleven partition sizes, up to nine loads, three repetitions. The controllers stay as they were.

| Controller | Packet level, week | Holiday window | Random events |
|---|---|---|---|
| MAPPO (10 seeds) | **0.9506** | 0.9919 | **0.9411** |
| Residual on the tuned rule (10) | 0.9490 | 0.9902 | 0.9392 |
| Combined actor (10) | 0.9467 | 0.9918 | 0.9373 |
| Stochastic MPC | 0.9457 | **0.9931** | 0.9368 |
| Distilled on random mixes (10) | 0.9457 | 0.9911 | 0.9376 |
| MPC | 0.9420 | 0.9912 | 0.9332 |
| Tuned rule with one reserved block / as tuned on the twin | 0.9183 / 0.8403 | 0.9576 / 0.8665 | 0.9098 / 0.8346 |
| *Knows the packet-level network:* rule re-tuned | 0.9405 | 0.9825 | 0.9314 |
| *MPC / stochastic MPC with the packet-level model* | 0.9529 / 0.9607 | 0.9944 / 0.9952 | 0.9436 / 0.9509 |
| *MAPPO fine-tuned at packet level (10)* | 0.9611 | 0.9945 | 0.9458 |
| *Perfect information* | 0.9733 | 0.9977 | 0.9643 |

Three lessons. On this block MAPPO transfers best. The actors that were best on the twin had partly learned the twin's formula. And an optimiser is as good as its model.
MAPPO's lead has a specific cause: the twin is mostly too pessimistic about partitions of more than a few blocks, and MAPPO reserves less for URLLC and mMTC than the optimisers do (`packet_why.json`). With an optimistic twin the same policy could have lost.
Levels differ from the twin's rewards because the SLA test differs (95th-percentile delay and 99% carried; no jitter or 1e-5 loss test, which a short simulation cannot resolve), so only the order is comparable.

**Replication across the city.** The table is for the 25 cells the learners were trained on. The same controllers were then run unchanged on 32 other blocks of 25 cells.
Against MAPPO, the refined actors (combined, distilled, residual) lose ground in all 32 blocks, on both windows, and end up behind it on average. MAPPO's lead over the stochastic MPC does **not** repeat: there the MPC is level
on the week (0.9738 against 0.9732) and ahead on the holiday window (0.9933 against 0.9914). So the first lesson above holds against other learners, not against the optimiser.

**Can the twin's error be dealt with?** (`src/unified/robust_twin.py`) Two remedies, scored at packet level on the 32 unseen blocks, held-out week:

| Remedy | Reward | Share of the full model's gain |
|---|---|---|
| Stochastic MPC on the plain twin | 0.9738 | 0% |
| ... planning over eight perturbed twins | 0.9692 | worse |
| ... on a twin corrected with 12 / 24 chosen points | 0.9764 / **0.9774** | 70% / **94%** |
| ... on a twin corrected with 24 / 48 random points | 0.9757 / 0.9770 | 52% / 84% |
| ... with the full packet-level model | 0.9776 | 100% |
| MAPPO | 0.9732 | 0% |
| ... trained further on two ensembles of perturbed twins | 0.9730 / 0.9729 | none |
| ... trained further on a twin corrected with 24 points | **0.9753** | **78%** |
| ... trained further on the packet-level network | 0.9759 | 100% |

Random perturbations teach caution, and this twin is already too cautious. A few measurements tell the controller which way the twin is wrong. The gain comes from the busier half of the blocks; in quiet cells the twin's error hardly matters.
Limits: the measured points come from the same simulated network that judges the controllers, and real measurements would be noisy.

**Does it hold on other networks?** (`src/unified/other_networks.py`) The correction's form was chosen after we had seen that network. So the test was repeated on three networks it was not designed on, with the questions and
criteria committed before any of the 2,322 simulations ([Protocol_Other_Networks.md](Protocol_Other_Networks.md)). Stochastic MPC, 32 unseen blocks, held-out week, share of the full model's gain:

| The MPC plans with a twin corrected by | Bursty traffic | 1 ms slots | Maximum-C/I scheduler |
|---|---|---|---|
| 24 chosen points of this network | 78% | 95% | 82% |
| ... one simulation run each | 68% | 91% | 70% |
| 24 random points | 58% | 70% | 72% |
| 24 points of the original network | -191% | 29% | 34% |
| no measurement (whole blocks only) | 23% | 13% | 14% |

The correction is replicated on all three. Old measurements are worth little, and under bursts they are worse than none. The ranking of the learners is **not** replicated: every learner falls behind the stochastic MPC there, and the
combined and distilled actors no longer lose to MAPPO. Statements about which learner is best at packet level therefore hold for the original network only.

**Can the twin correct itself?** (`src/unified/self_correcting.py`) Instead of measuring on purpose, the MPC refits the same two numbers per slice after every interval to the last day of met/missed delay targets that it sees anyway.
Questions and code were committed before the test ([Protocol_Self_Correcting_Twin.md](Protocol_Self_Correcting_Twin.md)). 32 unseen blocks:

| | Original | Bursty traffic | 1 ms slots | Maximum-C/I scheduler |
|---|---|---|---|---|
| Self-correcting, share of the full model's gain, week | 99% | 96% | 92% | 94% |
| 24 chosen points, same | 94% | 78% | 95% | 82% |
| Afternoon after a sudden change to this network | | -18% | 25% | 86% |
| The next day | | 91% | 86% | 95% |

It is never worse than the plain twin on average while the network stays the same. After a change it pays for its memory: under bursts it is worse than the uncorrected twin for four hours. Exploring helps only with 1 ms slots.
Limits: the verdicts come from the surfaces that also score it (with noise added), and every slice's delay is assumed to be observed.

**Can it notice a change?** (`src/unified/change_alarm.py`, [Protocol_Change_Alarm.md](Protocol_Change_Alarm.md)) Two remedies for the bad hours, six sudden changes and three slow drifts. Gain over the uncorrected twin in the first four hours (10^-3):

| Change | One day of memory | Three hours of memory | Alarm | Informed |
|---|---|---|---|---|
| original to bursty | -7.3 | +2.2 | +1.1 | +4.3 |
| original to 1 ms slots | +14.5 | +46.9 | +85.0 | +104.7 |
| original to maximum-C/I | +4.3 | +5.5 | +5.0 | +6.4 |
| bursty to original | +5.0 | +5.9 | +5.1 | +8.8 |
| 1 ms slots to original | -7.5 | +1.2 | +1.0 | +8.3 |
| maximum-C/I to original | +7.0 | +7.1 | +7.0 | +8.7 |

The alarm failed its published pass mark (significantly better than one day of memory after three changes; four were required), but both remedies remove the harm on average. A three-hour memory is simpler and about as good. In stable operation it recovers
90% to 92% of the gain, one day of memory 92% to 99%.

**Is it told enough?** (`src/unified/full_verdict.py`, `full_verdict.json`) The learner sees only whether the delay target was met. The SLA also asks that 99% of the demand is carried. With a maximum-C/I scheduler the busiest block's learner believed that an mMTC slice of 13 blocks is safe up to 93% load; it stops carrying its demand at 79%.
Told both, it believes 80%, and models more than five points too bold fall from 24% to 1% of blocks and days. The share of the informed gain on the week goes from 99/96/92/94% to 99/96/92/96% (original, bursty, 1 ms slots, maximum-C/I): no loss, and no significant gain either (Holm p = 0.41).
The gap was found in the test results (on the demo page), so this is a follow-up, not an independent test.

**Is the judge right?** (`src/unified/surface_check.py`, pass marks written down before the simulations) Every packet-level score reads a table of simulated points and interpolates between them. We simulated partitions that the stochastic MPC on the plain twin, the same on the corrected twin and MAPPO had chosen on day 47 (original network, three new seeds each).

| Sample | Decisions | Table right | One simulator run right | Mark | Outcome |
|---|---|---|---|---|---|
| Random | 270 | 100% | 100% | 95% | met, but easy: no delay above 65% of its target |
| Load within 10% of the table's limit | 96 | 86% | 94% | at most 5 points behind a single run | **missed** |

Of the 13 wrong verdicts 11 are too strict, 9 of them for URLLC just above its limit. Decisions this close to the limit are 1.7% (eMBB), 0.5% (URLLC) and 0.5% (mMTC) of all, so 0.03% to 0.09% of the verdicts would change, worth about 0.0005 of reward.
Packet-level differences of that size or smaller should not be interpreted. Files: `surface_check.json`, `surface_check_edge.json`. The three other networks were not checked this way.

**A defect in Simu5G 1.7.0.** The downlink scheduler reserves four header bytes per grant, fewer than NR segment headers need, so the last byte of a segmented packet can be left waiting for the
user's next packet. This inflated delays at low load (eMBB on 8 blocks at 15% load: 78 ms instead of 2.8 ms). `src/digital_twin/simu5g_scenario/header_fix.patch` corrects it; all packet-level results use the corrected build.

## Regenerate

```bash
python src/unified/forecast_city_v2.py          # city forecaster v2 (about 45 min on CPU)
python src/unified/forecast_value_v2.py         # value of the forecast to the expert rules, held-out week
python src/unified/marl_v2.py refs              # reference policies; ddpg_fc / bc_fc / bc_nofc for the variants
python src/unified/marl_v2_tuned_expert.py      # expert rules tuned on the training days
python src/unified/marl_v2_scaling.py 3         # also 5 and 10; then marl_v2_scaling_refs.py
python src/unified/marl_v2_best.py train 0      # also 1 and 2; then: marl_v2_best.py report
python src/unified/marl_v2_plus.py comm 0       # also res, comm_res; then: marl_v2_plus.py report
python src/unified/marl_v2_shift.py ddpg_fc     # also ddpg_nofc, experts
python src/unified/marl_v2_diagnose.py
python src/unified/ssl_nidd.py ; python src/unified/ssl_nidd.py scarf
python src/unified/figures.py
python reproduce.py --list                       # every December study, with its command and outputs
```
