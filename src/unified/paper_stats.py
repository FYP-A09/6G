"""Seed-level statistics for the papers: every trained 25-cell controller and every reference rule, on two test windows.

The thesis reported at most three seeds per learned controller and a single test week. This script re-scores every
saved checkpoint (all seeds found on disk) and the rule baselines on:

  week     16-22 Dec 2013 (days 45-51), the held-out week used throughout the project
  holiday  23-31 Dec 2013 (days 52-60), never used for training, tuning or checkpoint selection, with a
           different daily pattern (Christmas); a check that the ranking survives a change of regime

Statistics follow Agarwal et al. (NeurIPS 2021) and Gorsane et al. (NeurIPS 2022): the unit is the training run
(seed), not the day; intervals are Student-t 95% CIs over seeds with the sample standard deviation; gains over the
strongest rule are paired by day and then averaged per seed; a one-sided Wilcoxon signed-rank test over seeds is
reported alongside.

Controllers   off-policy shared MADDPG (marl_v2_best_seed*.pt), IPPO and MAPPO (marl_v2_ppo_<mode>_<seed>.pt)
References    equal split; expert headroom rule on current demand / TGNN forecast / true next demand (oracle);
              the expert with two utilisation targets tuned on the training days (simple tuned); the expert with
              targets tuned per 4-hour block and cell class (rich tuned), with and without the forecast

Run: python src/unified/paper_stats.py   ->  reports/unified/paper_stats.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified import marl_v2_tuned_expert_rich as rich  # noqa: E402
from unified.agents import SharedMADDPG, TrainConfig  # noqa: E402
from unified.env import equal_split, headroom, run_policy  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
CACHE62 = CK / "marl_v2_data62.npz"
DAY = m.DAY
WINDOWS = {"week": (45, 52), "holiday": (52, 61)}
DEFAULT_UTIL = (0.65, 0.5, 0.65)


def seed_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": round(float(x.mean()), 4), "sd": round(float(x.std(ddof=1)), 4) if n > 1 else None,
            "ci95": round(half, 4), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}


def window_env(D, F, name):
    d0, d1 = WINDOWS[name]
    base = d0 * DAY - 1
    return m.make_env(D, F, base, d1 * DAY), base, d1 - d0


def per_day(env, policy, days):
    return [run_policy(env, policy, DAY * k + 1, DAY) for k in range(days)]


def rule_results(D, F):
    """Per-day reward (and per-slice SLA) of every rule on both windows."""
    out = {}
    train = m.make_env(D, F, 0, 41 * DAY)
    simple = json.loads((ROOT / "reports" / "unified" / "marl_v2_tuned_expert.json").read_text(encoding="utf-8"))
    md = D[DAY:41 * DAY].sum(axis=2).mean(axis=0)
    cls = np.digitize(md, np.quantile(md, [1 / 3, 2 / 3]))
    tables = {src: rich.tune(train, src, cls) for src in ("forecast", "current")}
    print("rich expert tuned", flush=True)
    for name in WINDOWS:
        env, base, days = window_env(D, F, name)
        res = {}
        envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
        for key, pol in {"equal_split": lambda e, o: equal_split(e, o),
                         "expert_current": lambda e, o: headroom(e, o, "current"),
                         "expert_forecast": lambda e, o: headroom(e, o, "forecast"),
                         "expert_oracle": lambda e, o: headroom(e, o, "oracle")}.items():
            runs = per_day(env, pol, days)
            res[key] = {"per_day": [round(r["mean_reward"], 4) for r in runs],
                        "slice_sla_ok": {s: round(float(np.mean([r["slice_sla_ok"][s] for r in runs])), 4) for s in ("eMBB", "URLLC", "mMTC")}}
        for src in ("forecast", "current"):
            envmod.HEADROOM_UTILISATION = (0.65, *simple[src]["best_utilisation_urllc_mmtc"])
            runs = per_day(env, lambda e, o, src=src: headroom(e, o, src), days)
            res[f"simple_tuned_{src}"] = {"per_day": [round(r["mean_reward"], 4) for r in runs]}
            envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
            table = tables[src]

            def util_for(tod, table=table):
                bl = tod * rich.BLOCKS // DAY
                return np.array([table[(bl, c)] for c in cls])
            pr = []
            for k in range(days):
                r, _ = rich.rollout(env, src, util_for, [DAY * k + 1], DAY, base)
                pr.append(round(float(r.mean()), 4))
            res[f"rich_tuned_{src}"] = {"per_day": pr}
        envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
        cur, fc, orc = (np.array(res[k]["per_day"]) for k in ("expert_current", "expert_forecast", "expert_oracle"))
        res["forecast_value"] = {"paired_gain_forecast_over_current": seed_ci(fc - cur) | {"days_positive": int((fc > cur).sum()), "days": days},
                                 "gap_recovered": round(float((fc - cur).mean() / (orc - cur).mean()), 4)}
        out[name] = res
        print(name, {k: round(float(np.mean(v["per_day"])), 4) for k, v in res.items() if "per_day" in v}, flush=True)
    return out


def controllers(test_env):
    """(family, seed, policy) for every 25-cell checkpoint on disk."""
    found = []
    for f in sorted(CK.glob("marl_v2_best_seed*.pt"), key=lambda p: int(p.stem.split("seed")[-1])):
        ck = torch.load(f, weights_only=False)
        seed = int(f.stem.split("seed")[-1])
        a = SharedMADDPG(ck["n"], ck["f"], test_env.nbr_matrix, TrainConfig(seed=seed))
        a.actor.load_state_dict(ck["actor"])
        found.append(("maddpg_shared", seed, a.policy, round(ck["val_reward"], 4)))
    for mode in ("ippo", "mappo"):
        files = [f for f in CK.glob(f"marl_v2_ppo_{mode}_*.pt") if "simu5g" not in f.stem]
        for f in sorted(files, key=lambda p: int(p.stem.split("_")[-1])):
            ck = torch.load(f, weights_only=False)
            seed = int(f.stem.split("_")[-1])
            a = PPO(ck["n"], ck["f"], test_env.nbr_matrix, mode, seed)
            a.actor.load_state_dict(ck["actor"])
            found.append((mode, seed, a.policy, round(ck["val"], 4)))
    return found


def main():
    torch.set_num_threads(8)
    t_start = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    out = {"windows": {k: list(v) for k, v in WINDOWS.items()}, "cells": 25,
           "protocol": "train days 1-40, checkpoint/targets chosen on days 41-44 (rules: training days), no test-window tuning"}
    out["rules"] = rule_results(D, F)
    out["controllers"] = {}
    for name in WINDOWS:
        env, _, days = window_env(D, F, name)
        ref = np.array(out["rules"][name]["rich_tuned_forecast"]["per_day"])
        ref_simple = np.array(out["rules"][name]["simple_tuned_forecast"]["per_day"])
        fam = {}
        for family, seed, pol, val in controllers(env):
            r = np.array([x["mean_reward"] for x in per_day(env, pol, days)])
            fam.setdefault(family, []).append({"seed": seed, "validation": val, "per_day": r.round(4).tolist(), "mean": round(float(r.mean()), 4),
                                               "gain_over_rich": round(float((r - ref).mean()), 4),
                                               "gain_over_simple": round(float((r - ref_simple).mean()), 4)})
        summary = {}
        for family, runs in fam.items():
            means = [x["mean"] for x in runs]
            g = np.array([x["gain_over_rich"] for x in runs])
            gs = np.array([x["gain_over_simple"] for x in runs])
            seed_avg_daily = np.mean([x["per_day"] for x in runs], axis=0)
            summary[family] = {"reward": seed_ci(means), "gain_over_rich": seed_ci(g), "gain_over_simple": seed_ci(gs),
                               "seeds_beating_rich": int((g > 0).sum()),
                               "wilcoxon_p_gain_over_rich": round(float(stats.wilcoxon(g, alternative="greater").pvalue), 5) if len(g) > 5 else None,
                               "days_seed_average_beats_rich": int((seed_avg_daily > ref).sum()), "days": days}
            print(name, family, summary[family]["reward"], "gain", summary[family]["gain_over_rich"], flush=True)
        out["controllers"][name] = {"runs": fam, "summary": summary}
    out["seconds"] = round(time.time() - t_start)
    path = ROOT / "reports" / "unified" / "paper_stats.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
