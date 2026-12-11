"""Residual learning on stronger and greener bases: a learned correction on the MPC and on the energy-saving rule.

marl_v2_safe.py showed that a residual actor on the tuned rule keeps the learner's reward on ordinary days and the
rule's robustness under events and new traffic mixes. Two questions follow, both listed as future work:

  res_mpc  Can a learner add value on top of the model-predictive controller? The actor multiplies the tuned forecast
           MPC's split (mpc_baseline.py, 861 candidates, floored at 1% per share) by softmax(z) and renormalises. If it
           beats the MPC, the gap MAPPO leaves on top of the optimiser is not structural.
  res_e    Can muting inherit the rule's robustness? The base is the energy-saving rule rule_e(0.5) of energy.py (the
           tuned rule with eMBB provisioned to 50% utilisation and the rest switched off) and the actor is trained on
           r - BETA * active, the energy-aware reward of energy.py with the BETA at which energy-aware MAPPO saves
           about a tenth of the power.

Both start exactly at their base (zero last layer, log_std -1.5), see the base split as an input, train on ordinary
traffic with the marl_v2_ppo protocol (25 cells, days 1-40, 8000 episodes) and keep the checkpoint with the best
validation score on ordinary days 41-44 (reward minus BETA * active), as energy-aware MAPPO does: no event is seen in
training or selection, so any robustness comes from the structure.

Tests (report): the held-out week and the holiday window, the 28 fixed random-event episodes of marl_v2_safe.py, and
the two traffic-mix shifts of marl_v2_shift.py, for these actors and their references (tuned rule, MPC, MAPPO, the
residual on the tuned rule, the energy rule, energy-aware MAPPO). Each base is also run with the residual's 1% floor
and a neutral correction, which is where the actor starts: the floor alone changes the energy rule, because it keeps a
minimum URLLC share. Energy is measured from the action actually taken.

City (city): the energy residual zero-shot on all 10,000 cells over the held-out week, as energy.py's city run.

Run: python src/unified/residual_plus.py train <variant> <seed> | report | city
Writes data/processed/unified/residual_plus_<variant>_<seed>.pt, reports/unified/residual_plus.json,
reports/unified/residual_plus_city.json
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified.energy import P_ON, power, rule_e  # noqa: E402
from unified.env import ModelConfig, headroom  # noqa: E402
from unified.marl_v2_events import EventEnv  # noqa: E402
from unified.marl_v2_gate import TUNED  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, EPISODES, PPO, VAL_DAYS, VAL_EVERY  # noqa: E402
from unified.marl_v2_safe import FLOOR, combine, cvar  # noqa: E402
from unified.mpc_baseline import mpc_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
BETA_E, U_E = 0.1, 0.5
VARIANTS = {"res_mpc": ("mpc", 0.0), "res_e": ("rule_e", BETA_E)}       # base, energy price
MPC_P = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]


def tuned_rule(env, obs=None):
    envmod.HEADROOM_UTILISATION = TUNED
    try:
        return headroom(env, obs, "forecast")
    finally:
        envmod.HEADROOM_UTILISATION = (0.65, 0.50, 0.65)


_MPC = mpc_policy("forecast", MPC_P)
_RULE_E = rule_e(U_E)
BASES = {"mpc": lambda env: _MPC(env, None), "rule_e": lambda env: _RULE_E(env, None)}


def floored(a):
    a = np.maximum(np.asarray(a, dtype=np.float64), FLOOR)
    return (a / a.sum(axis=1, keepdims=True)).astype(np.float32)


class ResEnv(EventEnv):
    """Residual action on a base controller, with an optional power price on the offered (unmuted) capacity."""

    def __init__(self, *a, base="mpc", beta=0.0, **kw):
        self.base_fn, self.beta = BASES[base], beta
        super().__init__(*a, cap_obs=False, events=False, **kw)
        self.obs_dim += 4
        self._base = None

    def _obs(self):
        o = super()._obs()
        self._base = floored(self.base_fn(self))
        return np.concatenate([o, self._base], axis=1)

    def step(self, action):
        action = combine(self._base, np.asarray(action, dtype=np.float32))
        active = 1.0 - action[:, 3].astype(np.float64)
        obs, r, team, done, info = super().step(action)
        mix = self.cfg.team_mix
        re = r - self.beta * active
        team = team - self.beta * ((1 - mix) * active + mix * (self.nbr_matrix @ active))
        info["active"] = active
        return obs, re, team, done, info


def wrap(policy, base):
    fn = BASES[base]

    def pol(env, obs):
        b = floored(fn(env))
        return combine(b, policy(env, np.concatenate([obs, b], axis=1).astype(np.float32)))
    return pol


def run(env, pol, start, steps):
    """Service reward, URLLC compliance, active-capacity fraction and each cell's URLLC violation over a window."""
    obs = env.reset(start=start)
    env.t_end = min(start + steps, env.T - 1)
    R, U, A, done = [], [], [], False
    while not done:
        a = np.asarray(pol(env, obs), dtype=np.float64)
        a = np.clip(a, 0.0, None); a = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-9)
        obs, r, _, done, info = env.step(a)
        R.append(r.mean()); U.append(info["sla_ok"][:, 1]); A.append(1.0 - a[:, 3])
    U, A = np.array(U), np.array(A)
    return {"reward": float(np.mean(R)), "urllc": float(U.mean()), "active": float(A.mean()),
            "saving": float(1 - power(A).mean() / P_ON), "viol": 1.0 - U.mean(axis=0)}


def plain_env(D, F, a, b, events=False):
    e = EventEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, forecast=F[a:b], cap_obs=False, events=events)
    if events:
        e.p_event = 1.0
    return e


def train(variant, seed):
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    base, beta = VARIANTS[variant]
    D, F = m.build_data()
    a, b = m.TRAIN_DAYS[0] * m.DAY, m.TRAIN_DAYS[1] * m.DAY
    env = ResEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b],
                 seed=seed, base=base, beta=beta)
    val = plain_env(D, F, VAL_DAYS[0] * m.DAY - 1, VAL_DAYS[1] * m.DAY)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    with torch.no_grad():                                  # start exactly at the base, with a small exploration noise
        agent.actor.mean[-1].weight.zero_(); agent.actor.mean[-1].bias.zero_()
        agent.actor.log_std.fill_(-1.5)
    pol = wrap(agent.policy, base)

    def score():
        rows = [run(val, pol, m.DAY * i + 1, m.DAY) for i in range(4)]
        r, act = np.mean([x["reward"] for x in rows]), np.mean([x["active"] for x in rows])
        return float(r - beta * act), float(r), float(np.mean([x["saving"] for x in rows]))

    v0 = score()
    best, best_state, curve, t0 = v0[0], copy.deepcopy(agent.actor.state_dict()), [(0, *map(lambda x: round(x, 4), v0))], time.time()
    print(f"{variant} seed {seed} ep 0 (base): val {v0[0]:.4f} (service {v0[1]:.4f}, saving {100 * v0[2]:.1f}%)", flush=True)
    for ep in range(0, EPISODES, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            v = score()
            curve.append((ep + EP_PER_UPDATE, *map(lambda x: round(x, 4), v)))
            if v[0] > best:
                best, best_state = v[0], copy.deepcopy(agent.actor.state_dict())
            print(f"{variant} seed {seed} ep {ep + EP_PER_UPDATE}: val {v[0]:.4f} (service {v[1]:.4f}, saving {100 * v[2]:.1f}%; "
                  f"best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": best_state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "variant": variant,
                "base": base, "beta": beta}, CK / f"residual_plus_{variant}_{seed}.pt")
    print("saved", variant, seed, flush=True)


def load(f, nbr):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], nbr, "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return wrap(a.policy, ck["base"]), ck


def _ppo(f, nbr):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], nbr, "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return a.policy


def controllers(nbr):
    """(family, seed, policy) for every controller in the comparison."""
    from unified.marl_v2_safe import load as safe_load
    out = [("rule_tuned", "0", tuned_rule), ("mpc", "0", lambda e, o: _MPC(e, o)), ("rule_e", "0", _RULE_E)]
    # each base with the residual's 1% floor and a neutral correction: what the actor starts from
    out += [("rule_tuned_floor", "0", lambda e, o: floored(tuned_rule(e))), ("mpc_floor", "0", lambda e, o: floored(_MPC(e, None))),
            ("rule_e_floor", "0", lambda e, o: floored(_RULE_E(e, None)))]
    out += [("mappo", f.stem.split("_")[-1], _ppo(f, nbr)) for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt")) if "simu5g" not in f.stem]
    out += [("res", f.stem.split("_")[-1], safe_load(f, nbr)[0]) for f in sorted(CK.glob("marl_v2_safe_res_[0-9]*.pt"))]
    out += [("mappo_e", f.stem.split("_")[-1], _ppo(f, nbr)) for f in sorted(CK.glob(f"energy_mappo_{BETA_E}_*.pt"))]
    for v in VARIANTS:
        out += [(v, f.stem.split("_")[-1], load(f, nbr)[0]) for f in sorted(CK.glob(f"residual_plus_{v}_*.pt"))]
    return out


def stat(x):
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if n > 1 else 0.0, "ci95": half, "n": n,
            "min": float(x.min()), "max": float(x.max())}


def report():
    from unified.marl_v2_shift import SCENARIOS, scaled
    from unified.paper_stats import CACHE62
    D, F = m.build_data(days=62, cache=CACHE62)
    z = np.zeros((25, 25))
    envs = {"week": (plain_env(D, F, 45 * m.DAY - 1, 52 * m.DAY), 7),
            "holiday": (plain_env(D, F, 52 * m.DAY - 1, 61 * m.DAY), 9)}
    ev = plain_env(D, F, 45 * m.DAY - 1, 52 * m.DAY, events=True)
    shifted = {}
    for name in ("growth_6g", "massive_iot"):
        Ds, Fs = scaled(D, F, SCENARIOS[name])
        shifted[name] = plain_env(Ds, Fs, 45 * m.DAY - 1, 52 * m.DAY)
    runs = {}
    for fam, seed, pol in controllers(z):
        t0 = time.time()
        r = {}
        for w, (env, days) in envs.items():
            rows = [run(env, pol, m.DAY * i + 1, m.DAY) for i in range(days)]
            r[w] = {k: float(np.mean([x[k] for x in rows])) for k in ("reward", "urllc", "saving")}
            r[w]["per_day"] = [round(x["reward"], 4) for x in rows]
        ev.ev_rng = np.random.default_rng(777)
        rows = [run(ev, pol, 1 + 36 * k, 36) for k in range(28)]
        r["events"] = {k: float(np.mean([x[k] for x in rows])) for k in ("reward", "urllc", "saving")}
        r["events"]["cvar90"] = cvar(np.concatenate([x["viol"] for x in rows]))
        r["events"]["per_ep"] = [round(x["reward"], 4) for x in rows]
        for name, env in shifted.items():
            rows = [run(env, pol, m.DAY * i + 1, m.DAY) for i in range(7)]
            r[name] = {k: float(np.mean([x[k] for x in rows])) for k in ("reward", "urllc", "saving")}
        runs.setdefault(fam, {})[seed] = r
        print(fam, seed, {w: (round(x["reward"], 4), round(100 * x["urllc"], 1), round(100 * x["saving"], 1)) for w, x in r.items()},
              f"{time.time() - t0:.0f}s", flush=True)
    tests = ("week", "holiday", "events", "growth_6g", "massive_iot")
    summ = {f: {t: {k: stat([s[t][k] for s in rs.values()]) for k in ("reward", "urllc", "saving") + (("cvar90",) if t == "events" else ())}
                for t in tests} | {"seeds": len(rs)} for f, rs in runs.items()}
    comp = {}
    for fam, ref in (("res_mpc", "mpc"), ("res_mpc", "mpc_floor"), ("res_mpc", "mappo"), ("res_mpc", "res"), ("res", "rule_tuned_floor"),
                     ("res_e", "rule_e"), ("res_e", "rule_e_floor"), ("res_e", "mappo_e"), ("res_e", "rule_tuned"), ("mappo_e", "rule_e")):
        if fam not in runs or ref not in runs:
            continue
        refv = {t: np.mean([s[t]["reward"] for s in runs[ref].values()]) for t in tests}
        comp[f"{fam}_vs_{ref}"] = {t: {"gain": stat([s[t]["reward"] - refv[t] for s in runs[fam].values()]),
                                       "seeds_above": int(sum(s[t]["reward"] > refv[t] for s in runs[fam].values()))} for t in tests}
    # paired per-day test of the residual on the MPC against the MPC on both windows
    if "res_mpc" in runs:
        from scipy import stats
        for w in ("week", "holiday"):
            mp = np.array(runs["mpc"]["0"][w]["per_day"])
            rm = np.mean([s[w]["per_day"] for s in runs["res_mpc"].values()], axis=0)
            comp[f"res_mpc_vs_mpc_days_{w}"] = {"days_above": int((rm > mp).sum()), "days": len(mp),
                                                "wilcoxon_p": float(stats.wilcoxon(rm - mp).pvalue) if len(mp) > 5 else None}
    out = {"beta_e": BETA_E, "u_e": U_E, "mpc_params": MPC_P, "summary": summ, "comparisons": comp, "runs": runs}
    (REP / "residual_plus.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({f: {t: (round(s[t]["reward"]["mean"], 4), round(100 * s[t]["urllc"]["mean"], 1), round(100 * s[t]["saving"]["mean"], 1))
                          for t in tests} for f, s in summ.items()}, indent=1))
    print(json.dumps({k: {t: (round(v[t]["gain"]["mean"], 4), v[t]["seeds_above"]) if "gain" in v.get(t, {}) else v for t in tests}
                      if "week" in v and isinstance(v["week"], dict) else v for k, v in comp.items()}, indent=1))


def city():
    """All 10,000 cells over the held-out week (energy.py's city protocol): the energy residual zero-shot, against the
    energy rule (plain and floored), energy-aware MAPPO at the same power price, MAPPO and the tuned rule."""
    from unified import forecast_ablation as fa
    from unified import forecast_city_v2 as v2
    from unified.city_control import DAY, N, grid_neighbours, regions
    from unified.energy import EnergyEnv
    torch.set_num_threads(8)
    torch.set_flush_denormal(True)
    D0, D1 = 45, 52
    grid, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    tg = v2.CityTGNN(); tg.load_state_dict(ck["state"]); tg.eval()
    t0, base = D0 * DAY - DAY - 20, D0 * DAY - 1
    Dc = v2.load_range(grid, scale, t0, D1 * DAY + 2)
    ts = np.arange(base, D1 * DAY + 1)
    Fc = np.zeros((len(ts), N, 3), np.float32)
    for i in range(0, len(ts), 144):
        Fc[i:i + 144] = v2.predict(tg, Dc, t0, ts[i:i + 144], ck["cell_scale"])
    demand = np.ascontiguousarray(Dc[base - t0:base - t0 + len(ts)])
    del Dc
    env = EnergyEnv(demand, grid_neighbours(list(range(1, N + 1))), ModelConfig(), episode_len=DAY, forecast=Fc)
    z = np.zeros((1, 1))
    ctrls = [("rule_tuned", tuned_rule), ("rule_e", _RULE_E), ("rule_e_floor", lambda e, o: floored(_RULE_E(e, None)))]
    ctrls += [(f"mappo_s{f.stem.split('_')[-1]}", _ppo(f, z)) for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt")) if "simu5g" not in f.stem]
    ctrls += [(f"mappo_e_s{f.stem.split('_')[-1]}", _ppo(f, z)) for f in sorted(CK.glob(f"energy_mappo_{BETA_E}_*.pt"))]
    ctrls += [(f"res_e_s{f.stem.split('_')[-1]}", load(f, z)[0]) for f in sorted(CK.glob("residual_plus_res_e_*.pt"))]
    regs = regions()
    res = {}
    for name, pol in ctrls:
        a = time.time()
        R, P, U = [], [], []
        for d in range(D1 - D0):
            obs = env.reset(start=d * DAY + 1)
            env.t_end = d * DAY + 1 + DAY
            for _ in range(DAY):
                obs, _, _, _, info = env.step(pol(env, obs))
                R.append(info["service_reward"]); P.append(power(info["active"])); U.append(info["sla_ok"][:, 1])
        R, P, U = np.array(R), np.array(P), np.array(U)
        res[name] = {r: {"reward": float(R[:, msk].mean()), "urllc": float(U[:, msk].mean()), "saving": float(1 - P[:, msk].mean() / P_ON),
                         "energy_MWh_week": float(P[:, msk].sum() * (10 / 60) / 1e6)} for r, msk in regs.items()}
        print(name, {k: round(v, 4) for k, v in res[name]["city_10000"].items()}, f"({time.time() - a:.0f}s)", flush=True)
    summ = {}
    for r in regs:
        row = {}
        for fam in ("rule_tuned", "rule_e", "rule_e_floor", "mappo", "mappo_e", "res_e"):
            names = [n for n in res if n == fam or n.startswith(fam + "_s")]
            if names:
                row[fam] = {k: stat([res[n][r][k] for n in names]) for k in ("reward", "urllc", "saving", "energy_MWh_week")}
        summ[r] = row
    out = {"beta_e": BETA_E, "days": [D0, D1], "cells": N, "always_on_MWh_week": float(P_ON * N * (D1 - D0) * 24 / 1e6),
           "summary": summ, "controllers": res}
    (REP / "residual_plus_city.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote residual_plus_city.json")


if __name__ == "__main__":
    {"train": lambda: train(sys.argv[2], int(sys.argv[3])), "report": report, "city": city}[sys.argv[1]]()
