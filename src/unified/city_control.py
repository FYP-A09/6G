"""Zero-shot city-scale control: the 25-cell controllers on all 10,000 Milan cells.

Every learned controller in the papers was trained on 25 central cells. Because the actor is shared and
reads only a cell's own observation, it can be applied unchanged to any number of cells. This script runs it
on the whole 100x100 grid, with load-coupled interference between all neighbouring cells, on the 16 test days
(held-out week 16-22 Dec and holiday window 23-31 Dec 2013), and compares it with the rules and the MPC:

  equal        equal split
  rule_now     expert headroom rule on current demand
  rule_fc      expert headroom rule on the city TGNN forecast
  rule_tuned   the rule with the URLLC/mMTC targets tuned on the 25-cell training days (0.4/0.4), with the forecast
  mpc          the forecast-driven MPC with the margins tuned on the 25-cell training days (chunked over cells)
  ippo_s, mappo_s   all ten seeds of each PPO-family learner, zero-shot

The city TGNN forecast is computed for every cell and interval. Results are reported for the whole city, the
central 30x30 block, the remaining 9,100 cells and the 25 training cells (whose neighbours now carry real load).

Run: python src/unified/city_control.py  ->  reports/unified/city_control.json, data/processed/unified/city_control_demo.npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import forecast_ablation as fa  # noqa: E402
from unified import forecast_city_v2 as v2  # noqa: E402
from unified.data import GRID, block_cells, grid_neighbours  # noqa: E402
from unified.env import ModelConfig, UnifiedSlicingEnv, equal_split, headroom, qos  # noqa: E402
from unified.marl_v2_gate import TUNED  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402
from unified.mpc_baseline import CANDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
DAY = 144
QUICK = "--quick" in sys.argv       # one day, one seed per learner: a smoke test
D0, D1 = (45, 46) if QUICK else (45, 61)   # test days 45-60
WIN = {"week": (45, 52), "holiday": (52, 61)}
DEMO_DAYS = (47, 54)
DEFAULT_UTIL = (0.65, 0.5, 0.65)
N = GRID * GRID


def regions():
    centre = np.zeros(N, bool)
    for r in range(35, 65):
        centre[r * GRID + 35:r * GRID + 65] = True
    block = np.zeros(N, bool); block[[c - 1 for c in block_cells(5)]] = True
    return {"city_10000": np.ones(N, bool), "centre_900": centre, "outer_9100": ~centre, "block_25": block}


def mpc_city(p, chunk=800):
    """The MPC of mpc_baseline.py, evaluated in chunks of cells so the candidate tensor fits in memory."""
    margin = 1.0 + np.array([p["m_e"], p["m_u"], p["m_m"]])
    a4 = np.concatenate([CANDS, np.zeros((len(CANDS), 1))], axis=1)

    def policy(env, obs):
        cfg = env.cfg
        d_all = env.forecast[env.t].astype(np.float64) * margin
        cap_all = env.capacity_at(env.t)
        out = np.zeros((env.N, 4))
        w = np.array(cfg.slice_weight)
        for a in range(0, env.N, chunk):
            b = min(a + chunk, env.N)
            d, cap = d_all[a:b], cap_all[a:b]
            alloc = CANDS[:, None, :] * cap[None, :, None]
            q = qos(np.broadcast_to(d[None], alloc.shape), alloc, cfg)
            sla = (q["sla_ok"] * w).sum(axis=2)
            tot = d.sum(axis=1)
            frac = np.where(tot > 0, q["served"].sum(axis=2) / np.maximum(tot, 1e-9), 1.0)
            churn = 0.5 * np.abs(a4[:, None, :] - env.prev_action[None, a:b]).sum(axis=2)
            score = cfg.w_sla * sla + cfg.w_served * frac - cfg.w_churn * churn - p["lam"] * q["served"].sum(axis=2) / cap[None]
            out[a:b] = a4[score.argmax(axis=0)]
        return out
    return policy


def rule(source, util):
    def policy(env, obs):
        envmod.HEADROOM_UTILISATION = util
        try:
            return headroom(env, obs, source)
        finally:
            envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
    return policy


def learners(env):
    out = []
    for mode in ("ippo", "mappo"):
        files = [f for f in CK.glob(f"marl_v2_ppo_{mode}_*.pt") if "simu5g" not in f.stem]
        for f in sorted(files, key=lambda p: int(p.stem.split("_")[-1])):
            ck = torch.load(f, weights_only=False)
            seed = int(f.stem.split("_")[-1])
            a = PPO(ck["n"], ck["f"], np.zeros((ck["n"], ck["n"])), mode, seed)  # the critic is unused at test time; the actor is per cell
            a.actor.load_state_dict(ck["actor"])
            out.append((f"{mode}_s{seed}", a.policy, float(ck["val"])))
    return out


def run_day(env, policy, start):
    obs = env.reset(start=start)
    env.t_end = start + DAY
    R, OK = np.zeros((DAY, env.N), np.float32), np.zeros((DAY, env.N, 3), bool)
    for k in range(DAY):
        obs, r, _, _, info = env.step(policy(env, obs))
        R[k], OK[k] = r, info["sla_ok"]
    return R, OK


def build_env():
    """The 10,000-cell environment on test days D0..D1 with the city TGNN forecast for every cell and interval."""
    t_start = time.time()
    grid, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    tg = v2.CityTGNN(); tg.load_state_dict(ck["state"]); tg.eval()
    t0 = D0 * DAY - DAY - 20
    base = D0 * DAY - 1                                   # env index 0 = absolute interval base
    D = v2.load_range(grid, scale, t0, D1 * DAY + 2)
    ts = np.arange(base, D1 * DAY + 1)
    F = np.zeros((len(ts), N, 3), np.float32)
    for i in range(0, len(ts), 144):
        F[i:i + 144] = v2.predict(tg, D, t0, ts[i:i + 144], ck["cell_scale"])
    print(f"city forecast for {len(ts)} intervals: {time.time() - t_start:.0f}s", flush=True)
    demand = np.ascontiguousarray(D[base - t0:base - t0 + len(ts)])
    del D
    return UnifiedSlicingEnv(demand, grid_neighbours(list(range(1, N + 1))), ModelConfig(), episode_len=DAY, forecast=F)


def main():
    torch.set_num_threads(8)
    torch.set_flush_denormal(True)
    t_start = time.time()
    env = build_env()
    mpc = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    ctrls = [("equal", lambda e, o: equal_split(e, o), None), ("rule_now", rule("current", DEFAULT_UTIL), None),
             ("rule_fc", rule("forecast", DEFAULT_UTIL), None), ("rule_tuned", rule("forecast", TUNED), None),
             ("mpc", mpc_city(mpc), None)] + [(n, p, v) for n, p, v in learners(env) if not QUICK or n.endswith("_s0")]
    regs = regions()
    best_mappo = max((c for c in ctrls if c[0].startswith("mappo")), key=lambda c: c[2])[0]
    demo_ids = ("equal", "rule_now", "rule_fc", "mpc", best_mappo)
    res, demo = {}, {}
    for name, pol, val in ctrls:
        a = time.time()
        per = {r: {"reward": [], "sla": []} for r in regs}
        for d in range(D0, D1):
            R, OK = run_day(env, pol, (d - D0) * DAY + 1)
            for r, m in regs.items():
                per[r]["reward"].append(round(float(R[:, m].mean()), 5))
                per[r]["sla"].append(OK[:, m].mean(axis=(0, 1)).round(5).tolist())
            if d in DEMO_DAYS and name in demo_ids:
                key = "best_mappo" if name == best_mappo else name
                demo[f"{key}_{d}_reward"] = np.clip(np.rint(R.reshape(24, 6, N).mean(axis=1) * 250), 0, 255).astype(np.uint8)
                demo[f"{key}_{d}_miss"] = np.rint((~OK).any(axis=2).reshape(24, 6, N).mean(axis=1) * 6).astype(np.uint8)
        res[name] = {"val_reward": val, "per_day": per}
        print(name, {r: round(float(np.mean(per[r]["reward"])), 4) for r in regs}, f"({time.time() - a:.0f}s)", flush=True)
    summary = {}
    for wn, (a, b) in WIN.items():
        sl = slice(a - D0, b - D0)
        s = {}
        for r in regs:
            row = {n: round(float(np.mean(res[n]["per_day"][r]["reward"][sl])), 4) for n in res if "_s" not in n}
            for fam in ("ippo", "mappo"):
                seeds = [float(np.mean(res[n]["per_day"][r]["reward"][sl])) for n in res if n.startswith(fam + "_s")]
                row[fam] = {"mean": round(float(np.mean(seeds)), 4), "sd": round(float(np.std(seeds, ddof=1)), 4),
                            "min": round(min(seeds), 4), "max": round(max(seeds), 4)}
                best_rule = max(("rule_now", "rule_fc", "rule_tuned", "equal"), key=lambda n: row[n])
                gains = [float(np.mean(np.array(res[n]["per_day"][r]["reward"][sl]) - np.array(res[best_rule]["per_day"][r]["reward"][sl])))
                         for n in res if n.startswith(fam + "_s")]
                row[f"{fam}_gain_over_best_rule"] = {"best_rule": best_rule, "mean": round(float(np.mean(gains)), 4),
                                                     "seeds_positive": int(sum(g > 0 for g in gains)), "seeds": len(gains)}
            s[r] = row
        summary[wn] = s
    out = {"days": [D0, D1], "cells": N, "best_mappo": best_mappo, "mpc_params": mpc, "regions": {r: int(m.sum()) for r, m in regs.items()},
           "summary": summary, "controllers": res, "seconds": round(time.time() - t_start)}
    if QUICK:
        print(json.dumps(summary)[:1500]); return
    (REP / "city_control.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.savez_compressed(CK / "city_control_demo.npz", **demo)
    print("wrote city_control.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
