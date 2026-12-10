"""Energy-aware slicing: how much power can a slicing controller save, and at what cost in service?

The fourth share of every action is 'idle': capacity the cell does not offer. Here idle capacity is switched off
(carrier or antenna-chain muting), and the cell's power follows the EARTH macro base-station model (Auer et al.,
IEEE Wireless Commun. 2011): six transceiver chains, each drawing P0 + dp * Pmax = 130 + 4.7 * 20 W when active and
75 W when asleep. A cell that offers a fraction a = 1 - idle of its capacity draws

    P(a) = 6 * (a * 224 + (1 - a) * 75) W = 450 + 894 a  W,   1344 W when always on.

Active chains are counted at full load, so the savings are conservative. The muted capacity is not offered to any
slice, so saving energy raises each slice's utilisation and risks its SLA: that is the trade-off measured here.

Controllers, each swept over its energy knob (25 cells, held-out week, TGNN forecast):
  rule_e(u)     operator rule: URLLC and mMTC as in the headroom rule, eMBB provisioned to a target utilisation u,
                the rest muted (u = 1 is no muting beyond demand; lower u keeps more headroom)
  mpc_e(beta)   the tuned forecast MPC with 8 muting levels (0-70%) and a power penalty beta * a in its score
  mappo_e(beta) MAPPO trained on the reward r - beta * a (marl_v2_ppo protocol, 8000 episodes, 3 seeds; the
                checkpoint is chosen on the same energy-aware reward on validation days)

Run: python src/unified/energy.py train <beta> <seed> | report | city
Writes data/processed/unified/energy_mappo_<beta>_<seed>.pt, reports/unified/energy.json, reports/unified/energy_city.json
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
from unified.env import ModelConfig, UnifiedSlicingEnv, equal_split, headroom, qos  # noqa: E402
from unified.marl_v2_gate import TUNED  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, EPISODES, PPO, VAL_DAYS, VAL_EVERY  # noqa: E402
from unified.mpc_baseline import CANDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
P_ON, P_FLOOR = 1344.0, 450.0          # W per cell, EARTH macro BS with 6 TRX chains
BETAS = (0.02, 0.05, 0.1, 0.2, 0.4)
IDLE_LEVELS = np.round(np.arange(0.0, 0.71, 0.1), 2)


def power(active: np.ndarray) -> np.ndarray:
    """Cell power in W for an active-capacity fraction in [0, 1]."""
    return P_FLOOR + (P_ON - P_FLOOR) * np.clip(active, 0.0, 1.0)


def normalise(action):
    a = np.clip(np.asarray(action, dtype=np.float64), 0.0, None)
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-9)


class EnergyEnv(UnifiedSlicingEnv):
    """Returns reward - beta * active fraction (and the matching team reward); info keeps the service reward."""

    def __init__(self, *a, beta=0.0, **kw):
        super().__init__(*a, **kw)
        self.beta = beta

    def step(self, action):
        active = 1.0 - normalise(action)[:, 3]
        obs, r, _, done, info = super().step(action)
        re = r - self.beta * active
        team = (1 - self.cfg.team_mix) * re + self.cfg.team_mix * (self.nbr_matrix @ re)
        info["service_reward"], info["active"] = r, active
        return obs, re, team, done, info


def make_env(D, F, a, b, beta, seed=0):
    return EnergyEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b],
                     seed=seed, beta=beta)


def rule_e(u):
    """Headroom rule (tuned URLLC/mMTC targets) with eMBB provisioned to utilisation u and the rest muted."""
    def policy(env, obs):
        envmod.HEADROOM_UTILISATION = TUNED
        try:
            a = headroom(env, obs, "forecast")
        finally:
            envmod.HEADROOM_UTILISATION = (0.65, 0.5, 0.65)
        cap = env.capacity_at(env.t)
        need_e = env.forecast[env.t][:, 0] / u / cap
        embb = np.minimum(a[:, 0], need_e)
        a[:, 3] = a[:, 0] - embb
        a[:, 0] = embb
        return a
    return policy


def mpc_e(p, beta):
    """The forecast MPC of mpc_baseline.py with muting levels and a power penalty in its score."""
    margin = 1.0 + np.array([p["m_e"], p["m_u"], p["m_m"]])
    cands = np.concatenate([np.concatenate([CANDS * (1 - L), np.full((len(CANDS), 1), L)], axis=1) for L in IDLE_LEVELS])

    def policy(env, obs):
        cfg = env.cfg
        d = env.forecast[env.t].astype(np.float64) * margin
        cap = env.capacity_at(env.t)
        alloc = cands[:, None, :3] * cap[None, :, None]
        q = qos(np.broadcast_to(d[None], alloc.shape), alloc, cfg)
        sla = (q["sla_ok"] * np.array(cfg.slice_weight)).sum(axis=2)
        tot = d.sum(axis=1)
        frac = np.where(tot > 0, q["served"].sum(axis=2) / np.maximum(tot, 1e-9), 1.0)
        churn = 0.5 * np.abs(cands[:, None, :] - env.prev_action[None]).sum(axis=2)
        score = (cfg.w_sla * sla + cfg.w_served * frac - cfg.w_churn * churn - p["lam"] * q["served"].sum(axis=2) / cap[None]
                 - beta * (1 - cands[:, None, 3]))
        return cands[score.argmax(axis=0)]
    return policy


def run_metrics(env, pol, start, steps):
    obs = env.reset(start=start)
    env.t_end = min(start + steps, env.T - 1)
    R, A, S, U, done = [], [], [], [], False
    while not done:
        obs, _, _, done, info = env.step(pol(env, obs))
        R.append(info["service_reward"].mean()); A.append(info["active"]); S.append(info["sla_score"].mean())
        U.append(info["sla_ok"][:, 1].mean())
    A = np.array(A)
    return {"reward": float(np.mean(R)), "sla_score": float(np.mean(S)), "urllc_sla": float(np.mean(U)),
            "active": float(A.mean()), "saving": float(1 - power(A).mean() / P_ON)}


def week(env, pol, k=7):
    rows = [run_metrics(env, pol, m.DAY * i + 1, m.DAY) for i in range(k)]
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def train(beta, seed):
    torch.set_num_threads(3)
    torch.set_flush_denormal(True)
    D, F = m.build_data()
    env = make_env(D, F, m.TRAIN_DAYS[0] * m.DAY, m.TRAIN_DAYS[1] * m.DAY, beta, seed)
    val = make_env(D, F, VAL_DAYS[0] * m.DAY - 1, VAL_DAYS[1] * m.DAY, beta)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    best, best_state, curve, t0 = -1e9, None, [], time.time()
    for ep in range(0, EPISODES, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            w = week(val, agent.policy, 4)
            v = w["reward"] - beta * w["active"]
            curve.append((ep + EP_PER_UPDATE, round(v, 4), round(w["reward"], 4), round(w["saving"], 4)))
            if v > best:
                best, best_state = v, copy.deepcopy(agent.actor.state_dict())
            print(f"beta {beta} seed {seed} ep {ep + EP_PER_UPDATE}: val {v:.4f} (service {w['reward']:.4f}, saving {100 * w['saving']:.1f}%; "
                  f"best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": best_state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "beta": beta},
               CK / f"energy_mappo_{beta}_{seed}.pt")
    print("saved", beta, seed, flush=True)


def actor(f, nbr):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], nbr, "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return a.policy, ck


def report():
    D, F = m.build_data()
    test = make_env(D, F, m.TEST_DAYS[0] * m.DAY - 1, m.TEST_DAYS[1] * m.DAY, 0.0)
    mpc_p = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    out = {"power_model": {"P_on_W": P_ON, "P_floor_W": P_FLOOR, "source": "EARTH macro BS, 6 TRX, 75 W sleep"},
           "points": {}, "curves": {"rule_e": {}, "mpc_e": {}, "mappo_e": {}}}
    for name, pol in (("equal", lambda e, o: equal_split(e, o)), ("rule_tuned", None), ("mpc", mpc_e(mpc_p, 0.0))):
        if name == "rule_tuned":
            def pol(e, o):
                envmod.HEADROOM_UTILISATION = TUNED
                try:
                    return headroom(e, o, "forecast")
                finally:
                    envmod.HEADROOM_UTILISATION = (0.65, 0.5, 0.65)
        out["points"][name] = week(test, pol)
        print(name, {k: round(v, 4) for k, v in out["points"][name].items()}, flush=True)
    orig = [actor(f, test.nbr_matrix)[0] for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt")) if "simu5g" not in f.stem]
    rows = [week(test, p) for p in orig]
    out["points"]["mappo"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("mappo", {k: round(v, 4) for k, v in out["points"]["mappo"].items()}, flush=True)
    for u in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3):
        out["curves"]["rule_e"][str(u)] = week(test, rule_e(u))
        print("rule_e", u, {k: round(v, 4) for k, v in out["curves"]["rule_e"][str(u)].items()}, flush=True)
    for b in (0.0,) + BETAS:
        out["curves"]["mpc_e"][str(b)] = week(test, mpc_e(mpc_p, b))
        print("mpc_e", b, {k: round(v, 4) for k, v in out["curves"]["mpc_e"][str(b)].items()}, flush=True)
    for b in BETAS:
        fs = sorted(CK.glob(f"energy_mappo_{b}_*.pt"))
        if not fs:
            continue
        rows = [week(test, actor(f, test.nbr_matrix)[0]) for f in fs]
        out["curves"]["mappo_e"][str(b)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {
            "reward_sd": float(np.std([r["reward"] for r in rows], ddof=1)), "saving_sd": float(np.std([r["saving"] for r in rows], ddof=1)),
            "seeds": len(rows)}
        print("mappo_e", b, {k: round(v, 4) for k, v in out["curves"]["mappo_e"][str(b)].items()}, flush=True)
    (REP / "energy.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote energy.json")


def city(beta):
    """All 10,000 cells over the held-out week: energy-aware MAPPO (zero-shot) against the always-on controllers."""
    from unified import forecast_ablation as fa
    from unified import forecast_city_v2 as v2
    from unified.city_control import DAY, N, grid_neighbours, regions, run_day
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
    regs = regions()
    ctrls = [("rule_tuned", None), ("rule_e_0.5", rule_e(0.5))]
    ctrls += [(f"mappo_s{f.stem.split('_')[-1]}", actor(f, np.zeros((1, 1)))[0]) for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt"))[:3] if "simu5g" not in f.stem]
    ctrls += [(f"mappo_e{beta}_s{f.stem.split('_')[-1]}", actor(f, np.zeros((1, 1)))[0]) for f in sorted(CK.glob(f"energy_mappo_{beta}_*.pt"))]
    out = {"beta": beta, "days": [D0, D1], "cells": N, "controllers": {}}
    for name, pol in ctrls:
        if pol is None:
            def pol(e, o):
                envmod.HEADROOM_UTILISATION = TUNED
                try:
                    return headroom(e, o, "forecast")
                finally:
                    envmod.HEADROOM_UTILISATION = (0.65, 0.5, 0.65)
        a = time.time()
        R, P, U = [], [], []
        for d in range(D1 - D0):
            obs = env.reset(start=d * DAY + 1)
            env.t_end = d * DAY + 1 + DAY
            for _ in range(DAY):
                obs, _, _, _, info = env.step(pol(env, obs))
                R.append(info["service_reward"]); P.append(power(info["active"])); U.append(info["sla_ok"][:, 1])
        R, P, U = np.array(R), np.array(P), np.array(U)
        row = {r: {"reward": float(R[:, msk].mean()), "urllc_sla": float(U[:, msk].mean()), "saving": float(1 - P[:, msk].mean() / P_ON),
                   "energy_MWh_week": float(P[:, msk].sum() * (10 / 60) / 1e6)} for r, msk in regs.items()}
        out["controllers"][name] = row
        print(name, {k: round(v, 4) for k, v in row["city_10000"].items()}, f"({time.time() - a:.0f}s)", flush=True)
    out["always_on_MWh_week"] = float(P_ON * N * (D1 - D0) * 24 / 1e6)
    (REP / "energy_city.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote energy_city.json")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(float(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "report":
        report()
    else:
        city(float(sys.argv[2]))
