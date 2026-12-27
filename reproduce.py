"""Rebuild every result, table, figure and PDF of the papers with one command.

    python reproduce.py --list              # the stages, what each writes, and whether it is up to date
    python reproduce.py                     # analysis stages only (uses the trained checkpoints), then the papers
    python reproduce.py --train             # also retrain every model (days of CPU time; see the estimates)
    python reproduce.py --only mpc,numbers  # just these stages
    python reproduce.py --from stats        # this stage and every later one
    python reproduce.py --force             # rerun stages whose outputs already exist
    python reproduce.py --dry-run           # print the commands without running them

Stages run in order and stop at the first failure. A stage is skipped when all its outputs exist, unless --force.
The Milan grid (data/processed/unified_twin_local, or FYP_TWIN_BASE) must be present for every stage except
`papers` and `tests`; see data/raw/README.md for how to obtain it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
U = "src/unified/"
CK = "data/processed/unified/"
REP = "reports/unified/"


@dataclass
class Stage:
    name: str
    what: str
    cmds: list
    outs: list = field(default_factory=list)
    train: bool = False
    hours: float = 0.0


def py(script, *args):
    return [sys.executable, "-u", U + script, *map(str, args)]


SEEDS10 = range(10)
STAGES = [
    Stage("forecaster", "City TGNN forecaster on 39 training days", [py("forecast_city_v2.py")],
          [CK + "tgnn_city_forecaster_v2.pt", REP + "forecast_city_v2.json"], train=True, hours=1.0),
    Stage("ablation", "Forecaster ablation: no graph, global scale, core only",
          [py("forecast_ablation.py", "train", v) for v in ("no_graph", "global_scale", "core_only")] + [py("forecast_ablation.py", "report")],
          [REP + "forecast_ablation.json"], train=True, hours=2.0),
    Stage("value", "Value of the forecast to the expert rule at 9, 25 and 100 cells", [py("forecast_value_v2.py")],
          [REP + "forecast_value_v2.json"], hours=0.5),
    Stage("rules", "Rule baselines tuned on the training days", [py("marl_v2_tuned_expert.py"), py("marl_v2_tuned_expert_rich.py")],
          [REP + "marl_v2_tuned_expert.json", REP + "marl_v2_tuned_expert_rich.json"], hours=0.5),
    Stage("maddpg", "Shared MADDPG, 10 seeds, 25 cells", [py("marl_v2_best.py", "train", s) for s in SEEDS10] + [py("marl_v2_best.py", "report")],
          [CK + f"marl_v2_best_seed{s}.pt" for s in SEEDS10], train=True, hours=20.0),
    Stage("ppo", "IPPO and MAPPO, 10 seeds each, 25 cells",
          [py("marl_v2_ppo.py", "train", m, s) for m in ("ippo", "mappo") for s in SEEDS10] + [py("marl_v2_ppo.py", "report")],
          [CK + f"marl_v2_ppo_{m}_{s}.pt" for m in ("ippo", "mappo") for s in SEEDS10], train=True, hours=30.0),
    Stage("sizes", "Shared MADDPG at 9 cells (5 seeds) and 100 cells (3 seeds), with rule references",
          [py("marl_v2_scaling_refs.py")] + [py("marl_v2_best_size.py", "train", 3, s) for s in range(5)]
          + [py("marl_v2_best_size.py", "train", 10, s) for s in range(3)] + [py("marl_v2_best_size.py", "report", n) for n in (3, 10)],
          [REP + "marl_v2_best_9.json", REP + "marl_v2_best_100.json"], train=True, hours=30.0),
    Stage("gate", "Digital-twin gate (original evaluation)", [py("marl_v2_gate.py")], [REP + "marl_v2_gate.json"], hours=0.3),
    Stage("simu5g", "Surrogate vs Simu5G latency sweep", [py("simu5g_sweep.py")], [REP + "simu5g_sweep.json"], hours=0.1),
    Stage("stats", "Seed-level statistics of every controller and rule on both test windows", [py("paper_stats.py")],
          [REP + "paper_stats.json"], hours=1.0),
    Stage("mpc", "Model-predictive control baseline and optimisation bound", [py("mpc_baseline.py")], [REP + "mpc_baseline.json"], hours=1.0),
    Stage("fquality", "Forecast-error sweep for rule, MPC, IPPO and MAPPO", [py("forecast_quality.py")], [REP + "forecast_quality.json"], hours=1.5),
    Stage("gateeval", "Gate false-approval and false-rejection rates, conformal variant", [py("gate_eval.py")], [REP + "gate_eval.json"], hours=1.0),
    Stage("fbase", "Forecasting baselines at 10, 30 and 60 minutes", [py("forecast_baselines.py")], [REP + "forecast_baselines.json"], hours=1.5),
    Stage("fseeds", "Seeds 1-2 of every forecaster; Graph WaveNet, PatchTST and iTransformer (seeds 0-2)",
          [py("forecast_seeds.py", "train", k, s) for k, s in (("tgnn", 1), ("tgnn", 2), ("gwn", 0), ("gwn", 1), ("gwn", 2), ("stid", 1), ("stid", 2))]
          + [py("forecast_seeds.py", "train", k, s) for k in ("patchtst", "itrans") for s in (0, 1, 2)]
          + [py("forecast_seeds.py", "eval", k, s) for k, s in (("tabular", 1), ("tabular", 2), ("stid", 1), ("stid", 2), ("gwn", 0), ("gwn", 1), ("gwn", 2), ("tgnn", 1), ("tgnn", 2))]
          + [py("forecast_seeds.py", "eval", k, s) for k in ("patchtst", "itrans") for s in (0, 1, 2)]
          + [py("forecast_seeds.py", "summary")],
          [REP + "forecast_seeds.json"], train=True, hours=12.0),
    Stage("city", "Zero-shot control of all 10,000 cells on the 16 test days", [py("city_control.py")],
          [REP + "city_control.json", CK + "city_control_demo.npz"], hours=2.0),
    Stage("uqmpc", "Uncertainty-aware MPC with conformal quantiles of the forecast error", [py("uq_mpc.py")],
          [REP + "uq_mpc.json"], hours=0.5),
    Stage("gwnctl", "Controllers driven by the Graph WaveNet forecast", [py("gwn_control.py")],
          [REP + "gwn_control.json"], hours=0.5),
    Stage("events", "Capacity-aware MAPPO trained on random events (2 variants x 10 seeds)",
          [py("marl_v2_events.py", "train", v, str(s)) for v in ("cap_events", "events_only") for s in range(10)],
          [CK + f"marl_v2_events_{v}_{s}.pt" for v in ("cap_events", "events_only") for s in range(10)], train=True, hours=1.5),
    Stage("eventsrep", "Held-out week with and without random events for the event-trained actors",
          [py("marl_v2_events.py", "report")], [REP + "marl_v2_events.json"], hours=0.1),
    Stage("energy", "Energy-aware MAPPO over the power penalty (5 betas x 3 seeds)",
          [py("energy.py", "train", b, s) for b in (0.02, 0.05, 0.1, 0.2, 0.4) for s in range(3)],
          [CK + f"energy_mappo_{b}_{s}.pt" for b in (0.02, 0.05, 0.1, 0.2, 0.4) for s in range(3)], train=True, hours=1.0),
    Stage("energyrep", "Energy-service trade-off of rules, MPC and MAPPO; city-wide energy estimate",
          [py("energy.py", "report"), py("energy.py", "city", 0.2)], [REP + "energy.json", REP + "energy_city.json"], hours=0.6),
    Stage("safe", "Residual and URLLC-constrained (Lagrangian) MAPPO (4 variants x 10 seeds)",
          [py("marl_v2_safe.py", "train", v, str(s)) for v in ("res", "res_ev", "lag_ev", "res_lag_ev") for s in range(10)],
          [CK + f"marl_v2_safe_{v}_{s}.pt" for v in ("res", "res_ev", "lag_ev", "res_lag_ev") for s in range(10)], train=True, hours=2.0),
    Stage("saferep", "Held-out week and random events: reward and URLLC compliance of the safe learners",
          [py("marl_v2_safe.py", "report")], [REP + "marl_v2_safe.json"], hours=0.3),
    Stage("safeshift", "Residual actors under traffic-mix shift, on the tuned and the re-tuned rule",
          [py("marl_v2_safe.py", "shift")], [REP + "marl_v2_safe_shift.json"], hours=0.3),
    Stage("severity", "Offered load of the rehearsed outage against the training outages",
          [py("marl_v2_safe.py", "severity")], [REP + "event_severity.json"], hours=0.1),
    Stage("citysafe", "Zero-shot city-scale control by the capacity-aware, residual and constrained actors",
          [py("city_safe.py")], [REP + "city_safe.json"], hours=0.6),
    Stage("resplus", "Residual actors on the MPC and on the energy rule (2 variants x 10 seeds)",
          [py("residual_plus.py", "train", v, str(s)) for v in ("res_mpc", "res_e") for s in range(10)],
          [CK + f"residual_plus_{v}_{s}.pt" for v in ("res_mpc", "res_e") for s in range(10)], train=True, hours=3.0),
    Stage("resplusrep", "Residuals on three bases: week, holiday, events, traffic mixes, energy; city-wide energy residual",
          [py("residual_plus.py", "report"), py("residual_plus.py", "city")],
          [REP + "residual_plus.json", REP + "residual_plus_city.json"], hours=0.4),
    Stage("smpc", "Stochastic multi-step MPC: grid on the validation days, week, holiday, events, traffic mixes, H-step bounds",
          [py("smpc.py"), py("smpc.py", "time")], [REP + "smpc.json"], hours=0.5),
    Stage("smpccity", "One-step stochastic MPC on all 10,000 cells over the 16 test days (zero-shot pooled scenarios)",
          [py("smpc.py", "city")], [REP + "smpc_city.json"], hours=2.5),
    Stage("distill", "Stochastic MPC distilled into the shared actor (DAgger), then fine-tuned by MAPPO, ten seeds",
          [py("smpc_distill.py", c, str(s)) for c in ("train", "scratch") for s in range(10)] + [py("smpc_distill.py", "report"), py("smpc_distill.py", "city")],
          [REP + "smpc_distill.json", REP + "smpc_distill_city.json"], train=True, hours=4.0),
    Stage("distillmix", "The same distillation on randomised traffic mixes, with a no-teacher control, ten seeds; city-wide test",
          [py("smpc_mix.py", c, str(s)) for c in ("train", "scratch") for s in range(10)] + [py("smpc_mix.py", "report"), py("smpc_mix.py", "city")],
          [REP + "smpc_mix.json", REP + "smpc_mix_city.json"], train=True, hours=4.0),
    Stage("combined", "One actor: residual on the tuned rule, taught by the MPC, on random mixes and events; two ablations, ten seeds",
          [py("combined.py", "train", v, str(s)) for v in ("one", "oneres", "onedir") for s in range(10)]
          + [py("combined.py", "report"), py("combined.py", "city"), py("whatif.py", "combined")],
          [REP + "combined.json", REP + "combined_city.json", REP + "whatif_combined.json"], train=True, hours=8.0),
    Stage("budget", "MAPPO with four times the training budget, ten seeds, paired with the standard budget",
          [py("budget.py", "train", str(s)) for s in range(10)] + [py("budget.py", "report")],
          [REP + "budget.json"], train=True, hours=20),
    Stage("whatif", "What-if stress tests: flash crowd, site outage, capacity loss, interference", [py("whatif.py")],
          [REP + "whatif.json", CK + "whatif_demo.npz"], hours=0.4),
    Stage("explain", "What the learned policy looks at: occlusion and gradient sensitivity", [py("policy_explain.py")],
          [REP + "policy_explain.json"], hours=0.3),
    Stage("extra", "IQM, bootstrap intervals, effect sizes, Holm correction, inference time", [py("stats_extra.py")],
          [REP + "stats_extra.json"], hours=0.2),
    Stage("packetft", "MAPPO fine-tuned on the packet-level network, ten seeds",
          [py("packet_surface.py", "finetune", str(s)) for s in range(10)],
          [CK + f"packet_mappo_{s}.pt" for s in range(10)], train=True, hours=2.0),
    Stage("packet", "Every controller re-scored on the packet-level network (surface from simu5g_scenario/slice_surface.sh)",
          [py("packet_surface.py", "report", 5), py("packet_surface.py", "why", 3)], [REP + "packet_control.json", REP + "packet_why.json"], hours=0.5),
    Stage("packetcity", "The same on the 900 central cells: disjoint 5x5 blocks without training cells",
          [py("packet_surface.py", "centre", 5)], [REP + "packet_centre.json"], hours=1.0),
    Stage("packetgate", "The twin gate judged by packet-level outcomes",
          [py("packet_surface.py", "gate", 5)], [REP + "packet_gate.json"], hours=0.3),
    Stage("robusttrain", "MAPPO fine-tuned on the twin, on an ensemble of twins and on a twin corrected with 24 measurements, ten seeds each",
          [py("robust_twin.py", "train", a, str(s)) for a in ("cont", "ens", "ens_s", "cal") for s in range(10)],
          [CK + f"robust_{a}_{s}.pt" for a in ("cont", "ens", "ens_s", "cal") for s in range(10)], train=True, hours=5.0),
    Stage("robust", "Those actors and the corrected-twin MPC at packet level: training block and unseen blocks",
          [py("robust_twin.py", "block", 4), py("robust_twin.py", "centre", 4), py("robust_twin.py", "measure", 4)],
          [REP + "robust_block.json", REP + "robust_centre.json", REP + "robust_measure.json"], hours=1.0),
    Stage("othertrain", "MAPPO fine-tuned on twins corrected with measurements of three other networks, ten seeds each",
          [py("other_networks.py", "train", n, str(s)) for n in ("burst", "slot", "maxci") for s in range(10)],
          [CK + f"robust_cal_{n}_{s}.pt" for n in ("burst", "slot", "maxci") for s in range(10)], train=True, hours=2.5),
    Stage("othernets", "The twin correction and all controllers on three other packet-level networks (docs/Protocol_Other_Networks.md)",
          [py("other_networks.py", "score", n, 4) for n in ("base", "burst", "slot", "maxci")],
          [REP + f"other_networks_{n}.json" for n in ("base", "burst", "slot", "maxci")], hours=2.0),
    Stage("selfcorrect", "The twin that corrects itself in operation, on four networks and through a change (docs/Protocol_Self_Correcting_Twin.md)",
          [py("self_correcting.py", "test", 4)], [REP + "self_correcting.json"], hours=0.8),
    Stage("alarm", "The self-correcting twin that notices a change (docs/Protocol_Change_Alarm.md)", [py("change_alarm.py", "test", 4)], [REP + "change_alarm.json"], hours=0.3),
    Stage("fullverdict", "The same twin told the whole SLA verdict (follow-up)", [py("full_verdict.py", "test", 4)], [REP + "full_verdict.json"], hours=0.2),
    Stage("selfdemo", "Data for the page that shows the twin correcting itself", [py("self_demo_export.py")], ["demo/self_twin/data.js"], hours=0.05),
    Stage("outer", "The results in other places: the 32 busiest blocks of Milan outside its centre (docs/Protocol_Other_Regions.md; needs FYP_TWIN_BASE)",
          [py("other_region.py", "data", "outer"), py("other_region.py", "score", "outer", 4)], [REP + "other_region_outer.json"], hours=0.8),
    Stage("audit", "How much each known imperfection of the evaluation moves the results (docs/Audit_2026-12.md)", [py("audit_checks.py")], [REP + "audit_checks.json"], hours=0.1),
    Stage("numbers", "Paper tables, macros and figures from the JSON reports", [py("paper_numbers.py")],
          ["papers/technical/generated/numbers.tex"], hours=0.05),
    Stage("demo", "Data for the interactive digital-twin demo", [py("demo_export.py")], ["demo/twin_data.js"], hours=0.05),
    Stage("site", "December results on the website from the JSON reports", [py("site_results.py")], [], hours=0.01),
    Stage("papers", "Compile the papers to PDF (full version, submission version, survey)",
          [[sys.executable, "papers/tnsm/assemble.py"]] + [["latexmk", "-pdf", "-interaction=nonstopmode", "-cd", f"papers/{p}.tex"]        # paper and supplement cite each other
           for p in ("technical/supplement", "technical/main", "technical/supplement", "technical/main", "tnsm/supplement", "tnsm/main", "tnsm/supplement", "tnsm/main", "survey/main")],
          ["papers/technical/main.pdf", "papers/technical/supplement.pdf", "papers/tnsm/main.pdf", "papers/tnsm/supplement.pdf", "papers/survey/main.pdf"], hours=0.05),
    Stage("guide", "Compile the explanation guide (docs/guide)", [["latexmk", "-pdf", "-interaction=nonstopmode", "-cd", "docs/guide/guide.tex"]],
          ["docs/guide/guide.pdf"], hours=0.02),
    Stage("tests", "Unit tests", [[sys.executable, "-m", "pytest", "-q"]], [], hours=0.01),
]


def up_to_date(st):
    return bool(st.outs) and all((ROOT / o).exists() for o in st.outs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--train", action="store_true", help="include the model-training stages")
    ap.add_argument("--only", help="comma-separated stage names")
    ap.add_argument("--from", dest="start", help="start at this stage")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = [s.name for s in STAGES]
    if a.list:
        for s in STAGES:
            flag = "train" if s.train else "     "
            print(f"{s.name:11s} {flag}  ~{s.hours:5.2f} h  {'done' if up_to_date(s) else 'todo'}  {s.what}")
        return
    sel = STAGES
    if a.only:
        want = a.only.split(",")
        bad = [w for w in want if w not in names]
        if bad:
            sys.exit(f"unknown stage(s): {', '.join(bad)}; see --list")
        sel = [s for s in STAGES if s.name in want]
    elif a.start:
        if a.start not in names:
            sys.exit(f"unknown stage {a.start}; see --list")
        sel = STAGES[names.index(a.start):]
    if not a.only:
        sel = [s for s in sel if a.train or not s.train]
    env = dict(os.environ)
    local = ROOT / "data" / "processed" / "unified_twin_local"
    if "FYP_TWIN_BASE" not in env and local.exists():
        env["FYP_TWIN_BASE"] = str(local)
    for s in sel:
        if up_to_date(s) and not a.force:
            print(f"[skip] {s.name}: outputs exist")
            continue
        if s.name in ("papers", "guide") and not shutil.which("latexmk"):
            print(f"[skip] {s.name}: latexmk not found (install TeX Live or MiKTeX)")
            continue
        print(f"[run ] {s.name}: {s.what} (~{s.hours} h)", flush=True)
        t = time.time()
        for c in s.cmds:
            print("       $", " ".join(str(x) for x in c), flush=True)
            if not a.dry_run and subprocess.run(c, cwd=ROOT, env=env).returncode != 0:
                sys.exit(f"[fail] {s.name}: {' '.join(map(str, c))}")
        print(f"[done] {s.name} in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
