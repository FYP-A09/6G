# reports/unified: which files are current

**Current (use these):**

| Topic | Files |
|---|---|
| City forecaster v2 | `forecast_city_v2.json` (accuracy by region against persistence and seasonal baselines), `forecast_value_v2.json` (value to the slicing controllers) |
| MARL vs single agent, held-out week | `marl_v2_scaling_{9,25,100}.json`, `marl_v2_scaling_refs.json` |
| Best MARL, tuned expert, variants | `marl_v2_best.json`, `marl_v2_tuned_expert.json`, `marl_v2_plus.json`, `marl_v2_{ddpg_fc,bc_fc,bc_nofc,refs}.json`, `marl_v2_diagnosis.json` |
| Changed traffic mix | `marl_v2_shift_{experts,ddpg_fc,ddpg_nofc}.json` |
| SSL on 5G-NIDD | `ssl_nidd.json` (masked pretraining), `ssl_nidd_scarf.json` (contrastive) |
| Monitor app data | `showcase_summary.json`, `showcase_city_summary.json` (both use forecaster v2) |
| Dataset and QoS calibration | `dataset_checks.json`, `unified_dataset_sample.csv` |

| Final additions | `marl_v2_best_{9,100}.json`, `marl_v2_tuned_expert_rich.json`, `marl_v2_richobs.json`, `marl_v2_ppo.json`, `marl_v2_ppo_simu5g.json`, `marl_v2_robust.json`, `marl_v2_gate.json`, `marl_v2_simu5g.json`, `simu5g_sweep.json`, `ssl_milan_*.json` |

**December 2026** (one line per study in the main `README.md`, "Final results"):

| Topic | Files |
|---|---|
| Remedies for the twin's error: ensembles of twins, and a twin corrected with a few measurements | `robust_block.json` (training block), `robust_centre.json` and `robust_measure.json` (32 unseen blocks) |
| The correction on three other packet-level networks (`docs/Protocol_Other_Networks.md`) | `packet_surface_{burst,slot,maxci}.json` (surfaces), `other_networks_{base,burst,slot,maxci}.json` (scores; `base` is the check on the original network) |
| The twin that corrects itself in operation (`docs/Protocol_Self_Correcting_Twin.md`) | `self_correcting.json` (`stay`: four networks, 16 days; `change`: a new network from noon of day 48) |
| An alarm or a shorter memory for that twin (`docs/Protocol_Change_Alarm.md`) | `change_alarm.json` (`stay`: no change; `change`: six sudden changes and three drifts) |
| The same twin told the whole SLA verdict, delay and carried traffic (`full_verdict.py`, follow-up) | `full_verdict.json` |
| The packet-level table checked on 270 decisions of the controllers (`surface_check.py`) | `surface_check.json`; near the limit: `surface_check_edge.json`; the decisions: `surface_check*_points.json` |
| Packet-level network and re-scoring of every controller | `packet_surface.json`, `packet_control.json`, `packet_centre.json`, `packet_gate.json`, `packet_why.json`; `simu5g_sweep.json` (`rows_header_fix` = corrected simulator build) |
| Ten-seed comparison and statistics | `paper_stats.json`, `stats_extra.json`, `budget.json` |
| Optimisers | `mpc_baseline.json`, `uq_mpc.json`, `smpc.json`, `smpc_city.json` |
| Residual, constrained, distilled and combined actors | `marl_v2_safe*.json`, `residual_plus*.json`, `smpc_distill*.json`, `smpc_mix*.json`, `combined*.json`, `whatif_combined.json` |
| Gate, events, what-if, explanation | `gate_eval.json`, `marl_v2_events.json`, `event_severity.json`, `whatif.json`, `policy_explain.json` |
| City scale and energy | `city_control.json`, `city_safe.json`, `energy.json`, `energy_city.json` |
| Forecasters | `forecast_ablation.json`, `forecast_baselines.json`, `forecast_seeds.json`, `forecast_quality.json`, `gwn_control.json` |

**Superseded, kept for the record:**

- `results.json`, `single_agent_sweep.json`, `forecast_city.json`: the first unified study (5 training days, 300 episodes, 2 test days) and the
  5-day city forecaster. They under-trained every learner. `forecast_city.json` is still the source of the "10.8x worse than persistence" figure for the
  forecaster trained on 100 cells only.
