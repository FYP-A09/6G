# Results of the single Simu5G runs

One line per simulation run (JSON): slice class `cls`, resource blocks `n`, random seed, simulated seconds and in `r` the offered and carried
load, the number of packets and the delay quantiles. These files are the evidence behind the packet-level network; the tables in
`reports/unified/packet_surface*.json` and `surface_check*.json` are rebuilt from them exactly by `tests/test_simulations.py`.

| File | Runs | What |
|---|---|---|
| `surface_base.jsonl` | 750 | The packet-level network: 3 classes, 11 partition sizes, 9 loads, 3 seeds (corrected scheduler) |
| `surface_burst.jsonl`, `surface_slot.jsonl`, `surface_maxci.jsonl` | 750, 822, 750 | The three other networks (`docs/Protocol_Other_Networks.md`) |
| `check_random.jsonl`, `check_edge.jsonl` | 810, 288 | New seeds on partitions that controllers really chose: 270 random ones, 96 near the limit |
| `loadsweep_both_builds.jsonl` | 66 | One cell with 50 blocks swept over the load, with and without the scheduler correction |
| `header_defect_before.jsonl`, `header_defect_after.jsonl` | 8, 8 | The scheduler defect and its correction at low load |
| `capacity_pilot.jsonl` | 12 | Carried rate per block at saturation |

Scenario, scripts and the correction of the scheduler: `src/digital_twin/simu5g_scenario/`.
