"""Uncertainty-aware MPC: per-cell conformal quantiles of the forecast error instead of fixed safety margins.

The MPC of mpc_baseline.py inflates the point forecast by one margin per slice, the same in every cell and at
every hour. A forecast error is not like that: it is larger in busy cells and at the daily ramps. Here the
demand the optimiser plans for is

    d_hat_i,s(t+1) = max(0, F_i,s(t) + q_alpha_s(i, s, b(t+1)))

where q_alpha is the empirical alpha-quantile of the TGNN's residual D(t+1) - F(t) for cell i, slice s and
four-hour block b, computed on the validation days 41-44 (96 residuals per cell, slice and block; split
conformal prediction with a block-wise conditional calibration). The levels alpha_s and the interference price
are tuned by coordinate descent on the same validation days. For a fair comparison the fixed-margin MPC is also
re-tuned on the validation days (mpc_val), so the only difference is the shape of the margin.

Reported on the held-out week and the holiday window: per-day reward, per-slice SLA, and the empirical
coverage of the planned demand, P(D(t+1) <= d_hat), which shows how calibration survives the change of regime.

Run: python src/unified/uq_mpc.py  ->  reports/unified/uq_mpc.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified.env import qos, run_policy  # noqa: E402
from unified.mpc_baseline import CANDS, GRID as MGRID  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DAY = m.DAY
VAL = (41, 45)
BLOCKS = 6
ALPHAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
A4 = np.concatenate([CANDS, np.zeros((len(CANDS), 1))], axis=1)


def optimise(env, d, lam):
    """argmax over the candidate simplex of the one-step predicted reward for planned demand d [N,3]."""
    cfg = env.cfg
    cap = env.capacity_at(env.t)
    alloc = CANDS[:, None, :] * cap[None, :, None]
    q = qos(np.broadcast_to(d[None], alloc.shape), alloc, cfg)
    sla = (q["sla_ok"] * np.array(cfg.slice_weight)).sum(axis=2)
    tot = d.sum(axis=1)
    served = q["served"].sum(axis=2)
    frac = np.where(tot > 0, served / np.maximum(tot, 1e-9), 1.0)
    churn = 0.5 * np.abs(A4[:, None, :] - env.prev_action[None]).sum(axis=2)
    score = cfg.w_sla * sla + cfg.w_served * frac - cfg.w_churn * churn - lam * served / cap[None]
    return A4[score.argmax(axis=0)]


def residual_quantiles(D, F):
    """Q[alpha] -> [N, 3, BLOCKS] quantiles of D(t+1) - F(t) over the validation days."""
    ts = np.arange(VAL[0] * DAY, VAL[1] * DAY - 1)
    res = D[ts + 1] - F[ts]                                                     # [T, N, 3]
    blk = ((ts + 1) % DAY) * BLOCKS // DAY
    return {a: np.stack([np.quantile(res[blk == b], a, axis=0) for b in range(BLOCKS)], axis=-1) for a in ALPHAS}


def uq_policy(Q, p, base):
    def policy(env, obs):
        b = ((base + env.t + 1) % DAY) * BLOCKS // DAY
        q = np.stack([Q[p["a"][s]][:, s, b] for s in range(3)], axis=1)
        return optimise(env, np.maximum(env.forecast[env.t].astype(np.float64) + q, 0.0), p["lam"])
    return policy


def margin_policy(p):
    mg = 1.0 + np.array([p["m_e"], p["m_u"], p["m_m"]])

    def policy(env, obs):
        return optimise(env, env.forecast[env.t].astype(np.float64) * mg, p["lam"])
    return policy


def val_score(D, F, pol_fn):
    base = VAL[0] * DAY - 1
    env = m.make_env(D, F, base, VAL[1] * DAY)
    return float(np.mean([run_policy(env, pol_fn(base), DAY * k + 1, DAY - 2)["mean_reward"] for k in range(VAL[1] - VAL[0])]))


def tune_uq(D, F, Q):
    p = {"a": [0.7, 0.8, 0.8], "lam": 0.0}
    best = val_score(D, F, lambda base: uq_policy(Q, p, base))
    for _ in range(2):
        changed = False
        for s in range(3):
            for a in ALPHAS:
                if a == p["a"][s]:
                    continue
                q = {"a": [a if k == s else p["a"][k] for k in range(3)], "lam": p["lam"]}
                sc = val_score(D, F, lambda base: uq_policy(Q, q, base))
                if sc > best + 1e-5:
                    best, p, changed = sc, q, True
        for lam in MGRID["lam"]:
            if lam == p["lam"]:
                continue
            q = dict(p, lam=lam)
            sc = val_score(D, F, lambda base: uq_policy(Q, q, base))
            if sc > best + 1e-5:
                best, p, changed = sc, q, True
        if not changed:
            break
    print("uq tuned", p, round(best, 4), flush=True)
    return p, best


def tune_margin(D, F):
    p = {"m_e": 0.1, "m_u": 0.5, "m_m": 0.5, "lam": 0.0}
    best = val_score(D, F, lambda base: margin_policy(p))
    for _ in range(2):
        changed = False
        for k, vals in MGRID.items():
            for v in vals:
                if v == p[k]:
                    continue
                q = dict(p, **{k: v})
                sc = val_score(D, F, lambda base: margin_policy(q))
                if sc > best + 1e-5:
                    best, p, changed = sc, q, True
        if not changed:
            break
    print("margin tuned on validation", p, round(best, 4), flush=True)
    return p, best


def coverage(env, d_hat_fn, starts):
    """Fraction of (cell, step) where the planned demand covers the realised demand, per slice."""
    cov = []
    for s0 in starts:
        env.reset(start=s0)
        for k in range(DAY):
            if env.t + 1 >= env.T:
                break
            cov.append(env.demand[env.t + 1] <= d_hat_fn(env) + 1e-9)
            env.t += 1
    return np.mean(cov, axis=(0, 1)).round(4).tolist()


def main():
    t0 = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    Q = residual_quantiles(D, F)
    p_uq, s_uq = tune_uq(D, F, Q)
    p_mg, s_mg = tune_margin(D, F)
    ref = json.loads((ROOT / "reports" / "unified" / "mpc_baseline.json").read_text(encoding="utf-8"))
    p_tr = ref["tuning"]["forecast"]["params"]
    out = {"alphas": ALPHAS, "blocks": BLOCKS, "calibration_days": list(VAL),
           "tuning": {"uq": {"params": p_uq, "val_reward": round(s_uq, 4)}, "mpc_val": {"params": p_mg, "val_reward": round(s_mg, 4)},
                      "mpc_train": {"params": p_tr}},
           "quantile_mbps_mean": {str(a): Q[a].mean(axis=(0, 2)).round(3).tolist() for a in ALPHAS}, "windows": {}}
    for name in WINDOWS:
        env, base, days = window_env(D, F, name)
        pols = {"mpc_train": margin_policy(p_tr), "mpc_val": margin_policy(p_mg), "uq_mpc": uq_policy(Q, p_uq, base)}
        res = {}
        for k, pol in pols.items():
            runs = [run_policy(env, pol, DAY * j + 1, DAY) for j in range(days)]
            res[k] = {"per_day": [round(r["mean_reward"], 4) for r in runs],
                      "slice_sla_ok": {s: round(float(np.mean([r["slice_sla_ok"][s] for r in runs])), 4) for s in ("eMBB", "URLLC", "mMTC")}}
        starts = [DAY * j + 1 for j in range(days)]
        mg = 1.0 + np.array([p_mg["m_e"], p_mg["m_u"], p_mg["m_m"]])

        def uq_hat(e):
            b = ((base + e.t + 1) % DAY) * BLOCKS // DAY
            return np.maximum(e.forecast[e.t] + np.stack([Q[p_uq["a"][s]][:, s, b] for s in range(3)], axis=1), 0)
        res["coverage"] = {"uq_mpc": coverage(env, uq_hat, starts), "mpc_val": coverage(env, lambda e: e.forecast[e.t] * mg, starts),
                           "point_forecast": coverage(env, lambda e: e.forecast[e.t], starts)}
        u, v = np.array(res["uq_mpc"]["per_day"]), np.array(res["mpc_val"]["per_day"])
        res["uq_minus_mpc_val"] = {"mean": round(float((u - v).mean()), 4), "days_positive": int((u > v).sum()), "days": days}
        out["windows"][name] = res
        print(name, {k: round(float(np.mean(r["per_day"])), 4) for k, r in res.items() if isinstance(r, dict) and "per_day" in r},
              res["coverage"], flush=True)
    out["seconds"] = round(time.time() - t0)
    (ROOT / "reports" / "unified" / "uq_mpc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote uq_mpc.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
