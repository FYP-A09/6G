"""Stochastic multi-step MPC: does a stronger optimiser close the gap to the learned controllers?

The MPC of mpc_baseline.py and uq_mpc.py plans one step ahead for a single demand estimate. Reviewers rightly ask
whether a multi-step, stochastic MPC would do better. This controller plans H steps ahead (receding horizon) and
maximises the expected reward over S demand scenarios at every step:

    max_{a_1..a_H}  sum_h  E_s[ w_sla * SLA(d_s,h, a_h C) + w_srv * served - lam * load ]  -  w_ch * churn(a_h, a_{h-1})

  forecast for step h   F_h(t) = max(0, F(t) + (P(t+h) - P(t+1)) * mu(t) / Pbar)
                        F(t) is the TGNN one-step forecast, P the cell's mean daily profile on the training days
                        (days 1-40), Pbar its daily mean and mu(t) the mean forecast over the last day, so the
                        profile's shape is rescaled to the current traffic level (and to a changed traffic mix);
  scenarios             d_s,h = max(0, F_h(t) + kappa * mu(t) * r_s,h), r_s,h the (s + 1/2)/S quantile of the
                        normalised h-step residual (D(t+h) - F_h(t)) / mu(t), per cell, slice and four-hour block,
                        on the validation days 41-44 (split conformal, as in uq_mpc.py);
  optimisation          dynamic programming over the 861-point allocation simplex: the stage rewards are separable
                        and only churn couples consecutive steps, so the H-step problem is solved exactly.

Capacity is held at its value at decision time over the horizon. H, kappa (kappa = 0 is the certainty-equivalent
multi-step MPC) and lam are tuned on the validation days by an exhaustive grid. A perfect-information H-step bound
(true demand over the horizon, lam = 0) is reported for H = 1..4.

Evaluation as in residual_plus.py: held-out week, holiday window, 28 random-event episodes (seed 777) and the two
traffic-mix shifts of marl_v2_shift.py.

City: the one-step stochastic MPC (the chosen H = 1 configuration) on all 10,000 cells of city_control.py, zero-shot:
the residual quantiles are pooled over the 25 training cells (normalised by the trailing mean, per slice and block),
since the other cells have no calibration days. One process per test day.

Run: python src/unified/smpc.py  ->  reports/unified/smpc.json
     python src/unified/smpc.py city [workers]  ->  reports/unified/smpc_city.json
     python src/unified/smpc.py time  ->  decision time per step, added to smpc.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified.env import qos, run_policy  # noqa: E402
from unified.mpc_baseline import CANDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "unified"
DAY = m.DAY
VAL = (41, 45)
BLOCKS = 6
S = 8
LEVELS = (np.arange(S) + 0.5) / S
HMAX = 4
GRID = {"H": (1, 2, 3), "kappa": (0.0, 0.5, 1.0, 1.5), "lam": (0.0, 0.05, 0.15)}
CITY_CACHE = ROOT / "data" / "processed" / "unified" / "smpc_city_days"
A4 = np.concatenate([CANDS, np.zeros((len(CANDS), 1))], axis=1)
CHURN = (0.5 * np.abs(CANDS[:, None, :] - CANDS[None, :, :]).sum(axis=2)).astype(np.float32)   # [K,K]


# ---------- forecasts and scenarios ----------
def profile(D):
    """Mean daily profile per cell and slice over the training days: [DAY, N, 3] and its daily mean [N, 3]."""
    P = D[DAY:41 * DAY].reshape(40, DAY, *D.shape[1:]).mean(axis=0).astype(np.float64)
    return P, np.maximum(P.mean(axis=0), 1e-6)


def trailing_mean(F):
    """mu(t): mean of F over t-DAY+1..t (fewer at the start), [T, N, 3]."""
    c = np.cumsum(np.concatenate([np.zeros((1, *F.shape[1:])), F.astype(np.float64)]), axis=0)
    t = np.arange(len(F))
    lo = np.maximum(t + 1 - DAY, 0)
    return np.maximum((c[t + 1] - c[lo]) / (t + 1 - lo)[:, None, None], 1e-3)


class Planner:
    """Everything the stochastic MPC needs for one (D, F) pair; absolute time indexes D and F."""

    def __init__(self, D, F, P, Pbar, R=None):
        self.D, self.F, self.P, self.Pbar = D, F, P, Pbar
        self.mu = trailing_mean(F)
        self.R = R if R is not None else self.calibrate()

    def fh(self, t, h, f=None):
        """h-step forecast made at t; f replaces the stored one-step forecast (e.g. the environment's, changed by an event)."""
        f = self.F[t] if f is None else f
        d = self.P[(t + h) % DAY] - self.P[(t + 1) % DAY]
        return np.maximum(f.astype(np.float64) + d * self.mu[t] / self.Pbar, 0.0)

    def calibrate(self):
        """R[h] -> [S, N, 3, BLOCKS] quantiles of the normalised h-step residual over the validation days."""
        R = {}
        for h in range(1, HMAX + 1):
            ts = np.arange(VAL[0] * DAY, VAL[1] * DAY - h)
            res = np.stack([(self.D[t + h] - self.fh(t, h)) / self.mu[t] for t in ts])     # [T, N, 3]
            blk = ((ts + h) % DAY) * BLOCKS // DAY
            R[h] = np.stack([np.quantile(res[blk == b], LEVELS, axis=0) for b in range(BLOCKS)], axis=-1)
        return R

    def scenarios(self, t, h, kappa, f=None):
        f = self.fh(t, h, f)
        if kappa == 0:
            return f[None]
        b = ((t + h) % DAY) * BLOCKS // DAY
        return np.maximum(f[None] + kappa * self.mu[t][None] * self.R[h][..., b], 0.0)   # [S, N, 3]


def stage(dS, cap, lam, cfg):
    """Expected stage reward without churn for every candidate: [K, N]."""
    alloc = (CANDS[:, None, :] * cap[None, :, None])[:, None]                           # [K,1,N,3]
    d = np.broadcast_to(dS[None], (len(CANDS), *dS.shape))                               # [K,S,N,3]
    q = qos(d, np.broadcast_to(alloc, d.shape), cfg)
    sla = (q["sla_ok"] * np.array(cfg.slice_weight)).sum(axis=-1)
    tot = d.sum(axis=-1)
    served = q["served"].sum(axis=-1)
    frac = np.where(tot > 0, served / np.maximum(tot, 1e-9), 1.0)
    return (cfg.w_sla * sla + cfg.w_served * frac - lam * served / cap[None, None]).mean(axis=1)


def plan(stages, prev, w):
    """Exact H-step DP over the candidate simplex; returns the first action [N, 4]."""
    W = stages[-1].T.astype(np.float32)                                                  # [N, K]
    for r in reversed(stages[:-1]):
        W = r.T.astype(np.float32) + (W[:, None, :] - w * CHURN[None]).max(axis=2)
    c0 = 0.5 * np.abs(CANDS[:, None, :] - prev[None, :, :3]).sum(axis=2) + 0.5 * prev[None, :, 3]
    return A4[(W - w * c0.T).argmax(axis=1)]


def smpc_policy(pl, p, base, oracle=False):
    def policy(env, obs):
        t = base + env.t
        cap = env.capacity_at(env.t)
        st = []
        for h in range(1, p["H"] + 1):
            if t + h >= len(pl.D):
                break
            dS = pl.D[t + h][None].astype(np.float64) if oracle else pl.scenarios(t, h, p["kappa"], env.forecast[env.t])
            st.append(stage(dS, cap, p["lam"], env.cfg))
        return plan(st, env.prev_action, env.cfg.w_churn)
    return policy


# ---------- workers ----------
_G = {}


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from unified.paper_stats import CACHE62
    D, F = m.build_data(days=62, cache=CACHE62)
    P, Pbar = profile(D)
    _G.update(D=D, F=F, P=P, Pbar=Pbar, pl=Planner(D, F, P, Pbar))


def _val(p):
    D, F, pl = _G["D"], _G["F"], _G["pl"]
    base = VAL[0] * DAY - 1
    env = m.make_env(D, F, base, VAL[1] * DAY)
    t0 = time.time()
    s = float(np.mean([run_policy(env, smpc_policy(pl, p, base), DAY * k + 1, DAY - 2)["mean_reward"] for k in range(VAL[1] - VAL[0])]))
    print("val", p, round(s, 4), f"{time.time() - t0:.0f}s", flush=True)
    return p, s


def _windows():
    from unified.marl_v2_shift import SCENARIOS, scaled
    from unified.residual_plus import plain_env
    D, F = _G["D"], _G["F"]
    a = 45 * DAY - 1
    out = {"week": (D, F, plain_env(D, F, a, 52 * DAY), a, 7), "holiday": (D, F, plain_env(D, F, 52 * DAY - 1, 61 * DAY), 52 * DAY - 1, 9),
           "events": (D, F, plain_env(D, F, a, 52 * DAY, events=True), a, 28)}
    for name in ("growth_6g", "massive_iot"):
        Ds, Fs = scaled(D, F, SCENARIOS[name])
        out[name] = (Ds, Fs, plain_env(Ds, Fs, a, 52 * DAY), a, 7)
    return out


def _test(job):
    from unified.residual_plus import run
    from unified.mpc_baseline import mpc_policy
    name, ctrl, w = job
    D, F, env, base, n = _windows()[w]
    pl = _G["pl"] if D is _G["D"] else Planner(D, F, _G["P"], _G["Pbar"], R=_G["pl"].R)
    kind, p = ctrl
    pol = mpc_policy("forecast", p) if kind == "mpc" else smpc_policy(pl, p, base, oracle=(kind == "oracle"))
    t0 = time.time()
    if w == "events":
        env.ev_rng = np.random.default_rng(777)
        rows = [run(env, pol, 1 + 36 * k, 36) for k in range(n)]
    else:
        rows = [run(env, pol, DAY * k + 1, DAY) for k in range(n)]
    r = {"reward": float(np.mean([x["reward"] for x in rows])), "urllc": float(np.mean([x["urllc"] for x in rows])),
         "per": [round(x["reward"], 4) for x in rows]}
    if w == "events":
        from unified.marl_v2_safe import cvar
        r["cvar90"] = cvar(np.concatenate([x["viol"] for x in rows]))
    print(name, w, round(r["reward"], 4), round(100 * r["urllc"], 1), f"{time.time() - t0:.0f}s", flush=True)
    return name, w, r


def main(workers=12):
    t0 = time.time()
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with Pool(workers, initializer=_init) as pool:
        val = pool.map(_val, configs, chunksize=1)
        best = max(val, key=lambda x: x[1])[0]
        best1 = max((v for v in val if v[0]["H"] == 1), key=lambda x: x[1])[0]
        bestce = max((v for v in val if v[0]["kappa"] == 0), key=lambda x: x[1])[0]
        uq = json.loads((REP / "uq_mpc.json").read_text(encoding="utf-8"))["tuning"]
        ctrls = {"mpc": ("mpc", json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]),
                 "mpc_val": ("mpc", uq["mpc_val"]["params"]),
                 "smpc": ("smpc", best), "smpc_h1": ("smpc", best1), "ce_mpc": ("smpc", bestce)}
        ctrls |= {f"oracle_h{h}": ("oracle", {"H": h, "kappa": 0.0, "lam": 0.0}) for h in range(1, HMAX + 1)}
        windows = ("week", "holiday", "events", "growth_6g", "massive_iot")
        jobs = [(k, c, w) for k, c in ctrls.items() for w in windows if not (k.startswith("oracle") and w in ("events",))]
        res = pool.map(_test, jobs, chunksize=1)
    out = {"grid": GRID, "scenarios": S, "horizon_max": HMAX, "validation": [{"params": p, "reward": round(s, 4)} for p, s in val],
           "chosen": {"smpc": best, "smpc_h1": best1, "ce_mpc": bestce}, "results": {}}
    for name, w, r in res:
        out["results"].setdefault(name, {})[w] = r
    out["val_by_h"] = {h: round(max(s for p, s in val if p["H"] == h), 4) for h in GRID["H"]}
    out["seconds"] = round(time.time() - t0)
    (REP / "smpc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote smpc.json", out["seconds"], "s")


def events():
    """Re-run only the random-event window of the scenario controllers and update smpc.json."""
    _init()
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))
    for k in ("smpc", "smpc_h1", "ce_mpc"):
        old = sm["results"][k]["events"]["reward"]
        sm["results"][k]["events"] = _test((k, ("smpc", sm["chosen"][k]), "events"))[2]
        print(k, "events", round(old, 4), "->", round(sm["results"][k]["events"]["reward"], 4), flush=True)
    (REP / "smpc.json").write_text(json.dumps(sm, indent=2), encoding="utf-8")


def timing(reps=50):
    """CPU time per decision for the 25 cells (one thread), stored in smpc.json."""
    _init()
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))
    D, F, pl = _G["D"], _G["F"], _G["pl"]
    base = 45 * DAY - 1
    env = m.make_env(D, F, base, 52 * DAY)
    env.reset(start=1)
    out = {}
    for k in ("smpc_h1", "smpc"):
        pol = smpc_policy(pl, sm["chosen"][k], base)
        pol(env, None)
        t = time.perf_counter()
        for _ in range(reps):
            pol(env, None)
        out[k] = round(1000 * (time.perf_counter() - t) / reps, 1)
    sm["decision_ms"] = out
    (REP / "smpc.json").write_text(json.dumps(sm, indent=2), encoding="utf-8")
    print("decision ms", out)


# ---------- city ----------
def pooled_policy(p, Rp, mu, base, chunk=250):
    """The one-step stochastic MPC for any cells: residual quantiles Rp [S, 3, BLOCKS] pooled over the 25 training cells."""
    def policy(e, obs):
        cap_all = e.capacity_at(e.t)
        b = ((base + e.t + 1) % DAY) * BLOCKS // DAY
        dS_all = np.maximum(e.forecast[e.t][None].astype(np.float64) + p["kappa"] * mu[e.t][None] * Rp[:, None, :, b], 0.0)  # [S,N,3]
        out = np.zeros((e.N, 4))
        for a in range(0, e.N, chunk):
            z = min(a + chunk, e.N)
            r = stage(dS_all[:, a:z], cap_all[a:z], p["lam"], e.cfg)
            c0 = 0.5 * np.abs(CANDS[:, None, :] - e.prev_action[None, a:z, :3]).sum(axis=2) + 0.5 * e.prev_action[None, a:z, 3]
            out[a:z] = A4[(r - e.cfg.w_churn * c0).argmax(axis=0)]
        return out
    return policy


def _city_day(job):
    """One test day on the 10,000-cell grid; the env covers the previous day too, for the trailing mean."""
    import torch
    torch.set_num_threads(1)
    from unified import city_control as cc
    d, p, Rp = job
    cc.D0, cc.D1 = d - 1, d + 1
    env = cc.build_env()
    mu = trailing_mean(env.forecast)
    policy = pooled_policy(p, Rp, mu, cc.D0 * DAY - 1)
    t0 = time.time()
    R, OK = cc.run_day(env, policy, DAY + 1)
    res = {r: {"reward": round(float(R[:, msk].mean()), 5), "sla": OK[:, msk].mean(axis=(0, 1)).round(5).tolist()}
           for r, msk in cc.regions().items()}
    print("city day", d, {r: v["reward"] for r, v in res.items()}, f"{time.time() - t0:.0f}s", flush=True)
    CITY_CACHE.mkdir(parents=True, exist_ok=True)
    (CITY_CACHE / f"{d}.json").write_text(json.dumps(res), encoding="utf-8")       # resumable: finished days are kept
    return d, res


def city(workers=8):
    from unified import city_control as cc
    t0 = time.time()
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))
    p = sm["chosen"]["smpc_h1"]
    _init()
    pl = _G["pl"]
    D = _G["D"]
    ts = np.arange(VAL[0] * DAY, VAL[1] * DAY - 1)
    res = np.stack([(D[t + 1] - pl.fh(t, 1)) / pl.mu[t] for t in ts])               # [T, 25, 3]
    blk = ((ts + 1) % DAY) * BLOCKS // DAY
    Rp = np.stack([np.quantile(res[blk == b].reshape(-1, 3), LEVELS, axis=0) for b in range(BLOCKS)], axis=-1)   # [S, 3, BLOCKS]
    days = list(range(45, 61))
    done = {d: json.loads((CITY_CACHE / f"{d}.json").read_text(encoding="utf-8")) for d in days if (CITY_CACHE / f"{d}.json").exists()}
    todo = [d for d in days if d not in done]
    print("city days cached", sorted(done), "to run", todo, flush=True)
    rows = list(done.items())
    if todo:
        with Pool(min(workers, len(todo))) as pool:
            rows += pool.map(_city_day, [(d, p, Rp) for d in todo], chunksize=1)
    per = {r: {"reward": [], "sla": []} for r in cc.regions()}
    for d, res_d in sorted(rows):
        for r, v in res_d.items():
            per[r]["reward"].append(v["reward"]); per[r]["sla"].append(v["sla"])
    ref = json.loads((REP / "city_control.json").read_text(encoding="utf-8"))
    summary = {}
    for wn, (a, b) in cc.WIN.items():
        sl = slice(a - 45, b - 45)
        summary[wn] = {}
        for r in per:
            mine = np.array(per[r]["reward"][sl])
            row = {"smpc": round(float(mine.mean()), 4), "smpc_urllc": round(float(np.mean([x[1] for x in per[r]["sla"][sl]])), 4),
                   "mpc": ref["summary"][wn][r]["mpc"], "mappo": ref["summary"][wn][r]["mappo"]["mean"]}
            mp = np.array(ref["controllers"]["mpc"]["per_day"][r]["reward"][sl])
            row["smpc_minus_mpc_days_positive"] = int((mine > mp).sum())
            seeds = [np.array(ref["controllers"][n]["per_day"][r]["reward"][sl]) for n in ref["controllers"] if n.startswith("mappo_s")]
            row["mappo_seeds_below_smpc"] = f"{sum(s.mean() < mine.mean() for s in seeds)}/{len(seeds)}"
            summary[wn][r] = row
    out = {"params": p, "pooled_quantiles": Rp.round(4).tolist(), "days": days, "per_day": per, "summary": summary,
           "seconds": round(time.time() - t0)}
    (REP / "smpc_city.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1)[:3000])
    print("wrote smpc_city.json", out["seconds"], "s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        timing()
    elif len(sys.argv) > 1 and sys.argv[1] == "events":
        events()
    elif len(sys.argv) > 1 and sys.argv[1] == "city":
        city(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
