"""Model-predictive (optimisation) baseline for the 25-cell slicing network, on the same two test windows as paper_stats.

Reviewers of learned slicing controllers expect a model-based optimiser, not only rules. This controller uses the twin's
own QoS model as its plant model: at every 10-minute step and in every cell it searches the allocation simplex
(step 1/40, 861 candidates) for the action that maximises the one-step predicted reward

    w_sla * sum_s w_s 1[SLA_s(d_hat, x C)] + w_srv * served(d_hat, x C) - w_ch/2 |x - x_prev|_1 - lambda * load(d_hat, x C)

where d_hat is the demand estimate inflated by a per-slice safety margin (1 + m_s) and C is the cell's capacity for the
next interval, which is known at decision time because inter-cell coupling acts through the previous interval's load.
The last term prices the interference a cell's load imposes on its neighbours. The margins and lambda are tuned by
coordinate descent on the training days only (same days as the rule tuning). Sources:

  mpc_current   d_hat = current demand          (certainty-equivalent MPC without prediction)
  mpc_forecast  d_hat = TGNN forecast            (the forecast-driven optimiser)
  mpc_oracle    d_hat = true next demand, margins 0 (one-step optimisation upper bound with perfect information)

Run: python src/unified/mpc_baseline.py   ->  reports/unified/mpc_baseline.json
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified.env import qos, run_policy  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DAY = m.DAY
STEP = 40
CANDS = np.array([(i / STEP, j / STEP, (STEP - i - j) / STEP) for i in range(STEP + 1) for j in range(STEP + 1 - i)])  # [K,3]
GRID = {"m_e": (0.0, 0.1, 0.25), "m_u": (0.0, 0.25, 0.5, 1.0, 2.0), "m_m": (0.0, 0.25, 0.5, 1.0), "lam": (0.0, 0.05, 0.15)}


def demand_estimate(env, source):
    if source == "current":
        return env.demand[env.t].astype(np.float64)
    if source == "forecast":
        return env.forecast[env.t].astype(np.float64)
    return env.demand[env.t + 1].astype(np.float64)


def mpc_policy(source, p):
    margin = 1.0 + np.array([p["m_e"], p["m_u"], p["m_m"]])

    def policy(env, obs):
        cfg = env.cfg
        d = demand_estimate(env, source) * margin                       # [N,3]
        cap = env.capacity_at(env.t)                                    # [N]  capacity of the next interval
        alloc = CANDS[:, None, :] * cap[None, :, None]                  # [K,N,3]
        dd = np.broadcast_to(d[None], alloc.shape)
        q = qos(dd, alloc, cfg)
        sla = (q["sla_ok"] * np.array(cfg.slice_weight)).sum(axis=2)    # [K,N]
        tot = d.sum(axis=1)
        served = q["served"].sum(axis=2)
        frac = np.where(tot > 0, served / np.maximum(tot, 1e-9), 1.0)
        a4 = np.concatenate([CANDS, np.zeros((len(CANDS), 1))], axis=1)  # [K,4]
        churn = 0.5 * np.abs(a4[:, None, :] - env.prev_action[None]).sum(axis=2)
        score = cfg.w_sla * sla + cfg.w_served * frac - cfg.w_churn * churn - p["lam"] * served / cap[None]
        best = score.argmax(axis=0)
        return a4[best]
    return policy


def train_score(env, source, p, starts):
    return float(np.mean([run_policy(env, mpc_policy(source, p), s, DAY - 2)["mean_reward"] for s in starts]))


def tune(env, source):
    """Coordinate descent over the margin/lambda grid on training days 1..40 (every third day)."""
    starts = [d * DAY for d in range(1, 41, 3)]
    p = {"m_e": 0.1, "m_u": 0.5, "m_m": 0.5, "lam": 0.0}
    best = train_score(env, source, p, starts)
    history = [(dict(p), best)]
    for _ in range(2):
        changed = False
        for k, vals in GRID.items():
            for v in vals:
                if v == p[k]:
                    continue
                q = dict(p, **{k: v})
                s = train_score(env, source, q, starts)
                history.append((q, s))
                if s > best + 1e-5:
                    best, p, changed = s, q, True
        if not changed:
            break
    print(source, "tuned", p, round(best, 4), f"{len(history)} configs", flush=True)
    return p, best, len(history)


def main():
    t0 = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    train = m.make_env(D, F, 0, 41 * DAY)
    params = {}
    for src in ("current", "forecast"):
        p, s, n = tune(train, src)
        params[src] = {"params": p, "train_reward": round(s, 4), "configs_tried": n}
    params["oracle"] = {"params": {"m_e": 0.0, "m_u": 0.0, "m_m": 0.0, "lam": 0.0}, "train_reward": None, "configs_tried": 0}
    out = {"candidates": len(CANDS), "grid": GRID, "tuning": params, "windows": {}}
    for name in WINDOWS:
        env, base, days = window_env(D, F, name)
        res = {}
        for src in ("current", "forecast", "oracle"):
            pol = mpc_policy(src, params[src]["params"])
            runs = [run_policy(env, pol, DAY * k + 1, DAY) for k in range(days)]
            res[f"mpc_{src}"] = {"per_day": [round(r["mean_reward"], 4) for r in runs],
                                 "slice_sla_ok": {s: round(float(np.mean([r["slice_sla_ok"][s] for r in runs])), 4) for s in ("eMBB", "URLLC", "mMTC")}}
        # decision time per step for the 25 cells (CPU), forecast variant
        env.reset(start=1)
        pol = mpc_policy("forecast", params["forecast"]["params"])
        ts = time.perf_counter()
        for _ in range(50):
            pol(env, None)
        res["decision_ms_per_step"] = round(1000 * (time.perf_counter() - ts) / 50, 2)
        out["windows"][name] = res
        print(name, {k: round(float(np.mean(v["per_day"])), 4) for k, v in res.items() if isinstance(v, dict)}, flush=True)
    out["seconds"] = round(time.time() - t0)
    (ROOT / "reports" / "unified" / "mpc_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote mpc_baseline.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
