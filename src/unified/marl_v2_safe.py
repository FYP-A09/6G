"""Residual and reliability-constrained MAPPO: two ways to keep a learned slicing controller safe.

whatif.py showed that the shared MAPPO actor is the least robust controller under a site outage or a capacity loss
(URLLC SLA about 32% around the outage, against 90% for the tuned rule), and marl_v2_events.py that a capacity input
plus random-event training closes most, not all, of the gap. Two further remedies, each tested alone and together:

  residual   the actor does not choose the split; it multiplies the tuned forecast-driven headroom rule's split
             (floored at 1% per share) by softmax(z) and renormalises, a = norm(base * softmax(z)). Its last layer
             starts at zero, so training starts at the rule and learns a correction. The rule's split is also an
             input. The rule reads the cell's capacity, so a fault reaches the actor through the base split.
  lagrange   PPO on the Lagrangian r - lambda * c, with c the cell's URLLC SLA violation (1 - ok) mixed over the
             neighbourhood as the team reward is, and lambda updated by dual ascent after every batch:
             lambda <- clip(lambda + ETA * (mean c - D), 0, 10). D = 0.005 asks for URLLC compliance of 99.5%
             under the training distribution (which includes events); the unconstrained learners already reach
             about 97-99% on average, and their failures are concentrated in the cells around an event. The checkpoint is the best validation reward among
             those that meet the constraint on the validation event episodes, otherwise the least violating.

Variants (MAPPO, the marl_v2_events.py protocol: 25 cells, days 1-40, 8000 episodes, validation days 41-44 on
ordinary traffic and 15 fixed random event episodes, held-out week test):
  res          residual, ordinary training traffic
  res_ev       residual, random-event training
  lag_ev       Lagrangian, capacity input, random-event training (compare cap_events of marl_v2_events.py)
  res_lag_ev   residual and Lagrangian, random-event training

Run: python src/unified/marl_v2_safe.py train <variant> <seed> ; python src/unified/marl_v2_safe.py report
Writes data/processed/unified/marl_v2_safe_<variant>_<seed>.pt, reports/unified/marl_v2_safe.json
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
from unified.env import ModelConfig, headroom  # noqa: E402
from unified.marl_v2_events import EventEnv, capacity_feature  # noqa: E402
from unified.marl_v2_gate import TUNED  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, EPISODES, PPO, VAL_DAYS, VAL_EVERY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
FLOOR, D_URLLC, ETA, LAM_MAX = 0.01, 0.005, 1.0, 10.0
#                residual, lagrange, cap_obs, events
VARIANTS = {"res": (True, False, False, False), "res_ev": (True, False, False, True),
            "lag_ev": (False, True, True, True), "res_lag_ev": (True, True, False, True)}


def base_split(env) -> np.ndarray:
    """The tuned forecast-driven headroom rule's split, floored so that the residual can move every share."""
    envmod.HEADROOM_UTILISATION = TUNED
    try:
        a = headroom(env, None, "forecast")
    finally:
        envmod.HEADROOM_UTILISATION = (0.65, 0.50, 0.65)
    a = np.maximum(a, FLOOR)
    return (a / a.sum(axis=1, keepdims=True)).astype(np.float32)


def combine(base: np.ndarray, w: np.ndarray) -> np.ndarray:
    a = base * w
    return a / a.sum(axis=1, keepdims=True)


class SafeEnv(EventEnv):
    """EventEnv with an optional residual action (base rule x softmax) and an optional URLLC-violation penalty."""

    def __init__(self, *a, residual=False, lagrange=False, **kw):
        self.residual, self.lagrange, self.lam = residual, lagrange, 0.0
        super().__init__(*a, **kw)
        self.obs_dim += 4 * int(residual)
        self._base = None
        self.cost_sum, self.cost_n = 0.0, 0

    def _obs(self):
        o = super()._obs()
        if not self.residual:
            return o
        self._base = base_split(self)
        return np.concatenate([o, self._base], axis=1)

    def step(self, action):
        if self.residual:
            action = combine(self._base, np.asarray(action, dtype=np.float32))
        obs, r, team, done, info = super().step(action)
        c = 1.0 - info["sla_ok"][:, 1].astype(np.float64)
        self.cost_sum += float(c.mean()); self.cost_n += 1
        if self.lagrange:
            mix = self.cfg.team_mix
            team = team - self.lam * ((1 - mix) * c + mix * (self.nbr_matrix @ c))
        info["urllc_violation"] = c
        return obs, r, team, done, info

    def pop_cost(self):
        v = self.cost_sum / max(self.cost_n, 1)
        self.cost_sum, self.cost_n = 0.0, 0
        return v


def wrap(policy, residual, cap_obs):
    """Run an actor trained in SafeEnv in any environment: rebuild its extra inputs and its action from the env."""
    def pol(env, obs):
        o = obs
        if cap_obs:
            o = np.concatenate([o, capacity_feature(env)], axis=1)
        if residual:
            b = base_split(env)
            return combine(b, policy(env, np.concatenate([o, b], axis=1).astype(np.float32)))
        return policy(env, o.astype(np.float32))
    return pol


def make_env(D, F, a, b, variant, seed=0, event_seed=0, events=None):
    res, lag, cap, ev = VARIANTS[variant]
    return SafeEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b],
                   seed=seed, cap_obs=cap, events=ev if events is None else events, event_seed=event_seed,
                   residual=res, lagrange=lag)


def run(env, pol, start, steps):
    """Mean reward and URLLC SLA compliance over a window."""
    obs = env.reset(start=start)
    env.t_end = min(start + steps, env.T - 1)
    R, U, done = [], [], False
    while not done:
        obs, r, _, done, info = env.step(pol(env, obs))
        R.append(r.mean()); U.append(info["sla_ok"][:, 1].mean())
    return float(np.mean(R)), float(np.mean(U))


def validate(val_nom, val_ev, pol):
    nom = [run(val_nom, pol, m.DAY * i + 1, m.DAY) for i in range(4)]
    val_ev.ev_rng = np.random.default_rng(1234)
    ev = [run(val_ev, pol, 1 + 36 * k, 36) for k in range(15)]
    rn, re = np.mean([x[0] for x in nom]), np.mean([x[0] for x in ev])
    return float(0.5 * rn + 0.5 * re), float(rn), float(re), float(np.mean([x[1] for x in ev]))


def train(variant, seed):
    torch.set_num_threads(3)
    torch.set_flush_denormal(True)
    res, lag, cap, ev = VARIANTS[variant]
    D, F = m.build_data()
    env = make_env(D, F, m.TRAIN_DAYS[0] * m.DAY, m.TRAIN_DAYS[1] * m.DAY, variant, seed, event_seed=seed)
    # validation runs the plain policy in plain event envs through wrap(), exactly as the test does
    val_nom = EventEnv(D[VAL_DAYS[0] * m.DAY - 1:VAL_DAYS[1] * m.DAY], m.nbrs(), ModelConfig(), episode_len=36,
                       forecast=F[VAL_DAYS[0] * m.DAY - 1:VAL_DAYS[1] * m.DAY], cap_obs=False, events=False)
    val_ev = EventEnv(D[VAL_DAYS[0] * m.DAY - 1:VAL_DAYS[1] * m.DAY], m.nbrs(), ModelConfig(), episode_len=36,
                      forecast=F[VAL_DAYS[0] * m.DAY - 1:VAL_DAYS[1] * m.DAY], cap_obs=False, events=True)
    val_ev.p_event = 1.0
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    if res:                                       # start exactly at the rule, with a small exploration noise
        with torch.no_grad():
            agent.actor.mean[-1].weight.zero_(); agent.actor.mean[-1].bias.zero_()
            agent.actor.log_std.fill_(-1.5)
    pol = wrap(agent.policy, res, cap)
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else EPISODES
    best_key, best, best_state, curve, lam_curve, t0 = None, None, None, [], [], time.time()
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        cost = env.pop_cost()
        if lag:
            env.lam = min(LAM_MAX, max(0.0, env.lam + ETA * (cost - D_URLLC)))
        lam_curve.append((ep + EP_PER_UPDATE, round(env.lam, 4), round(cost, 4)))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0 or ep + EP_PER_UPDATE == episodes:
            v, vn, ve, vu = validate(val_nom, val_ev, pol)
            curve.append((ep + EP_PER_UPDATE, round(v, 4), round(vn, 4), round(ve, 4), round(vu, 4)))
            # constrained variants: feasible checkpoints first, then reward; others: reward only
            key = ((vu >= 1 - D_URLLC), v if vu >= 1 - D_URLLC else vu) if lag else (True, v)
            if best_key is None or key > best_key:
                best_key, best, best_state = key, (v, vu), copy.deepcopy(agent.actor.state_dict())
            print(f"{variant} seed {seed} ep {ep + EP_PER_UPDATE}: val {v:.4f} (nominal {vn:.4f}, events {ve:.4f}, "
                  f"URLLC {vu:.3f}) lambda {env.lam:.3f} train-cost {cost:.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": best_state, "val": best[0], "val_urllc": best[1], "curve": curve, "lam_curve": lam_curve,
                "n": env.N, "f": env.obs_dim, "variant": variant, "residual": res, "cap_obs": cap},
               CK / f"marl_v2_safe_{variant}_{seed}.pt")
    print("saved", variant, seed, flush=True)


def load(f, nbr):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], nbr, "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return wrap(a.policy, ck["residual"], ck["cap_obs"]), ck


def report():
    """Held-out week and 28 fixed random event episodes, reward and URLLC compliance, with the rule and MAPPO."""
    from unified.marl_v2_events import load as ev_load
    D, F = m.build_data()
    base, end = m.TEST_DAYS[0] * m.DAY - 1, m.TEST_DAYS[1] * m.DAY
    nom = EventEnv(D[base:end], m.nbrs(), ModelConfig(), episode_len=36, forecast=F[base:end], cap_obs=False, events=False)
    ev = EventEnv(D[base:end], m.nbrs(), ModelConfig(), episode_len=36, forecast=F[base:end], cap_obs=False, events=True)
    ev.p_event = 1.0

    def evaluate(pol):
        w = [run(nom, pol, m.DAY * i + 1, m.DAY) for i in range(7)]
        ev.ev_rng = np.random.default_rng(777)
        e = [run(ev, pol, 1 + 36 * k, 36) for k in range(28)]
        return {"week": float(np.mean([x[0] for x in w])), "week_urllc": float(np.mean([x[1] for x in w])),
                "events": float(np.mean([x[0] for x in e])), "events_urllc": float(np.mean([x[1] for x in e])),
                "events_per_ep": [round(x[0], 4) for x in e], "events_urllc_per_ep": [round(x[1], 4) for x in e]}

    out = {"rule_tuned": {"0": evaluate(_tuned_rule)}}
    runs = [("mappo", f.stem.split("_")[-1], f) for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt")) if "simu5g" not in f.stem]
    runs += [("cap_events", f.stem.split("_")[-1], f) for f in sorted(CK.glob("marl_v2_events_cap_events_*.pt"))]
    runs += [(*f.stem.replace("marl_v2_safe_", "").rsplit("_", 1), f) for f in sorted(CK.glob("marl_v2_safe_*.pt"))]
    for variant, seed, f in runs:
        if variant == "mappo":
            ck = torch.load(f, weights_only=False)
            a = PPO(ck["n"], ck["f"], nom.nbr_matrix, "mappo", 0); a.actor.load_state_dict(ck["actor"]); pol = a.policy
        elif variant == "cap_events":
            pol, ck = ev_load(f, nom.nbr_matrix)
        else:
            pol, ck = load(f, nom.nbr_matrix)
        out.setdefault(variant, {})[seed] = evaluate(pol)
        r = out[variant][seed]
        print(variant, seed, *(round(r[k], 4) for k in ("week", "week_urllc", "events", "events_urllc")), flush=True)
    keys = ("week", "week_urllc", "events", "events_urllc")
    summ = {}
    for v, rs in out.items():
        summ[v] = {k: {"mean": float(np.mean([r[k] for r in rs.values()])),
                       "sd": float(np.std([r[k] for r in rs.values()], ddof=1)) if len(rs) > 1 else 0.0} for k in keys}
        summ[v]["seeds"] = len(rs)
    (REP / "marl_v2_safe.json").write_text(json.dumps({"summary": summ, "runs": out, "d_urllc": D_URLLC}, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


def _tuned_rule(env, obs):
    envmod.HEADROOM_UTILISATION = TUNED
    try:
        return headroom(env, obs, "forecast")
    finally:
        envmod.HEADROOM_UTILISATION = (0.65, 0.50, 0.65)


if __name__ == "__main__":
    train(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "train" else report()
