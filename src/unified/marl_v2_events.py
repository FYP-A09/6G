"""A capacity-aware MAPPO actor trained on randomised network events.

whatif.py showed that the shared actor is the least robust controller under a flash crowd, a site outage, a capacity
loss and an interference spike, because it cannot see capacity: it keeps a split that suits the demand and not the
cell. Two changes, each tested on its own:

  cap      one more input, the cell's current effective capacity as a fraction of nominal (what a gNB measures:
           its own capacity after any fault and after interference from its neighbours' load)
  events   at the start of every training episode, with probability 0.6, one random event in a random window:
             capacity loss   a 1x1 to 3x3 square keeps 40-90% of its capacity
             outage          one cell (or a 2x2 site) is switched off; its traffic moves to its live neighbours
             flash crowd     a 1x1 to 3x3 square has demand x1.5-3 (mMTC x1-1.5); the forecast sees it one step late
             interference    a 2x2 to 5x5 square has 1.5-3x the inter-cell coupling
           the events are drawn independently of the test events, which are never seen in training

Variants (MAPPO, the marl_v2_ppo.py protocol: 25 cells, days 1-40, 8000 episodes, checkpoint on validation days 41-44
scored on ordinary traffic and on a fixed set of random events, held-out week test):
  cap_events   both changes          events_only   event training, no capacity input

Run: python src/unified/marl_v2_events.py train <variant> <seed> ; python src/unified/marl_v2_events.py report
Writes data/processed/unified/marl_v2_events_<variant>_<seed>.pt, reports/unified/marl_v2_events.json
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
from unified import marl_v2 as m  # noqa: E402
from unified.env import ModelConfig, UnifiedSlicingEnv, run_policy  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, EPISODES, PPO, VAL_DAYS, VAL_EVERY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
SIDE = 5
VARIANTS = {"cap_events": (True, True), "events_only": (False, True)}


def capacity_feature(env) -> np.ndarray:
    """The cell's current effective capacity over nominal: after faults and after neighbour interference."""
    return (env.capacity_at(env.t) / env.cfg.capacity_mbps).astype(np.float32)[:, None]


def with_capacity(policy):
    """Wrap a capacity-aware actor so that it runs in any environment (the feature is computed from the env)."""
    return lambda env, obs: policy(env, np.concatenate([obs, capacity_feature(env)], axis=1))


class EventEnv(UnifiedSlicingEnv):
    """The 25-cell environment with an optional capacity input and random events drawn at every reset."""

    def __init__(self, *a, cap_obs=True, events=True, p_event=0.6, event_seed=0, **kw):
        super().__init__(*a, **kw)
        self.demand = self.demand.copy()
        self.forecast = None if self.forecast is None else self.forecast.copy()
        self.base_demand = self.demand.copy()
        self.base_forecast = None if self.forecast is None else self.forecast.copy()
        self.capacity_factor = np.ones((self.T, self.N))
        self.coupling_factor = np.ones((self.T, self.N))
        self.cap_obs, self.events, self.p_event = cap_obs, events, p_event
        self.ev_rng = np.random.default_rng(event_seed)
        self.obs_dim += int(cap_obs)
        self._dirty = None
        self.last_event = None

    def _obs(self):
        o = super()._obs()
        return np.concatenate([o, capacity_feature(self)], axis=1) if self.cap_obs else o

    def _square(self, lo, hi):
        n = int(self.ev_rng.integers(lo, hi + 1))
        r, c = self.ev_rng.integers(0, SIDE - n + 1, size=2)
        return [int((r + i) * SIDE + (c + j)) for i in range(n) for j in range(n)]

    def reset(self, start=None):
        if self._dirty is not None:                           # undo the previous episode's event
            a, b = self._dirty
            self.demand[a:b] = self.base_demand[a:b]
            if self.forecast is not None:
                self.forecast[a:b] = self.base_forecast[a:b]
            self.capacity_factor[a:b] = 1.0
            self.coupling_factor[a:b] = 1.0
            self._dirty = None
        super().reset(start)
        self.last_event = None
        if self.events and self.ev_rng.random() < self.p_event:
            self._draw_event()
        return self._obs()

    def _draw_event(self):
        g = self.ev_rng
        a, b = self.t + 1, min(self.t_end + 2, self.T)
        self._dirty = (a - 1, b)
        L = b - a
        w0 = a + int(g.integers(0, max(1, L // 2)))
        w1 = min(b, w0 + int(g.integers(6, max(7, L))))
        kind = ("capacity", "outage", "flash", "interference")[int(g.integers(0, 4))]
        if kind == "capacity":
            cells = self._square(1, 3)
            self.capacity_factor[w0:w1, cells] = g.uniform(0.4, 0.9)
        elif kind == "outage":
            cells = self._square(2, 2) if g.random() < 0.3 else [int(g.integers(0, self.N))]
            self.capacity_factor[w0:w1, cells] = 1e-3
            for i in cells:
                live = [j for j in self.neighbours[i] if j not in cells]
                for j in live:
                    self.demand[w0:w1, j] += self.demand[w0:w1, i] / len(live)
                    if self.forecast is not None:
                        self.forecast[w0 - 1:w1 - 1, j] += self.base_forecast[w0 - 1:w1 - 1, i] / len(live)
                self.demand[w0:w1, i] = 0.0
                if self.forecast is not None:
                    self.forecast[w0 - 1:w1 - 1, i] = 0.0
        elif kind == "flash":
            cells = self._square(1, 3)
            mult = np.array([g.uniform(1.5, 3.0), g.uniform(1.5, 3.0), g.uniform(1.0, 1.5)])
            self.demand[w0:w1, cells] *= mult
            if self.forecast is not None:                     # the forecast for t+1 made at t sees the event from w0 on
                self.forecast[w0:w1 - 1, cells] *= mult
        else:
            cells = self._square(2, 5)
            self.coupling_factor[w0:w1, cells] = g.uniform(1.5, 3.0)
        self.last_event = (kind, cells, w0, w1)


def make_env(D, F, a, b, cap_obs, events, seed=0, event_seed=0):
    return EventEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b],
                    seed=seed, cap_obs=cap_obs, events=events, event_seed=event_seed)


def week(env, pol, k=7, event_seed=None):
    if event_seed is not None:
        env.ev_rng = np.random.default_rng(event_seed)
    return [run_policy(env, pol, m.DAY * i + 1, m.DAY)["mean_reward"] for i in range(k)]


def validate(val_nom, val_ev, pol):
    """Validation score: ordinary traffic and 15 fixed random 6-hour event episodes, equally weighted."""
    nom = float(np.mean(week(val_nom, pol, 4)))
    val_ev.ev_rng = np.random.default_rng(1234)
    ev = []
    for k in range(15):
        start = 1 + 36 * k
        ev.append(run_policy(val_ev, pol, start, 36)["mean_reward"])
    return 0.5 * nom + 0.5 * float(np.mean(ev)), nom, float(np.mean(ev))


def train(variant, seed):
    torch.set_num_threads(3)
    torch.set_flush_denormal(True)
    cap_obs, events = VARIANTS[variant]
    D, F = m.build_data()
    env = make_env(D, F, m.TRAIN_DAYS[0] * m.DAY, m.TRAIN_DAYS[1] * m.DAY, cap_obs, events, seed, event_seed=seed)
    val_nom = make_env(D, F, VAL_DAYS[0] * m.DAY - 1, VAL_DAYS[1] * m.DAY, cap_obs, False)
    val_ev = make_env(D, F, VAL_DAYS[0] * m.DAY - 1, VAL_DAYS[1] * m.DAY, cap_obs, True)
    val_ev.p_event = 1.0
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else EPISODES
    best, best_state, curve, t0 = -1.0, None, [], time.time()
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0 or ep + EP_PER_UPDATE == episodes:
            v, vn, ve = validate(val_nom, val_ev, agent.policy)
            curve.append((ep + EP_PER_UPDATE, round(v, 4), round(vn, 4), round(ve, 4)))
            if v > best:
                best, best_state = v, copy.deepcopy(agent.actor.state_dict())
            print(f"{variant} seed {seed} ep {ep + EP_PER_UPDATE}: val {v:.4f} (nominal {vn:.4f}, events {ve:.4f}; best {best:.4f}) "
                  f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": best_state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "variant": variant,
                "cap_obs": cap_obs}, CK / f"marl_v2_events_{variant}_{seed}.pt")
    print("saved", variant, seed, flush=True)


def load(f, nbr):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], nbr, "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return (with_capacity(a.policy) if ck["cap_obs"] else a.policy), ck


def report():
    """Held-out week on ordinary traffic and under 7 days of fixed random events, against the original MAPPO."""
    D, F = m.build_data()
    base, end = m.TEST_DAYS[0] * m.DAY - 1, m.TEST_DAYS[1] * m.DAY
    nom = make_env(D, F, base, end, False, False)
    ev = make_env(D, F, base, end, False, True)
    ev.p_event = 1.0
    out = {}
    runs = [("original", f.stem.split("_")[-1], f) for f in sorted(CK.glob("marl_v2_ppo_mappo_*.pt")) if "simu5g" not in f.stem]
    runs += [(*f.stem.replace("marl_v2_events_", "").rsplit("_", 1), f) for f in sorted(CK.glob("marl_v2_events_*.pt"))]
    for variant, seed, f in runs:
        if variant == "original":
            ck = torch.load(f, weights_only=False)
            a = PPO(ck["n"], ck["f"], nom.nbr_matrix, "mappo", 0); a.actor.load_state_dict(ck["actor"]); pol = a.policy
        else:
            pol, ck = load(f, nom.nbr_matrix)
        w_nom = week(nom, pol)
        ev.ev_rng = np.random.default_rng(777)
        w_ev = [run_policy(ev, pol, 1 + 36 * k, 36)["mean_reward"] for k in range(28)]
        out.setdefault(variant, {})[seed] = {"week": float(np.mean(w_nom)), "week_per_day": [round(x, 4) for x in w_nom],
                                             "events": float(np.mean(w_ev)), "val": float(ck["val"])}
        print(variant, seed, round(float(np.mean(w_nom)), 4), round(float(np.mean(w_ev)), 4), flush=True)
    summ = {v: {k: {"mean": float(np.mean([r[k] for r in rs.values()])), "sd": float(np.std([r[k] for r in rs.values()], ddof=1)) if len(rs) > 1 else 0.0}
                for k in ("week", "events")} | {"seeds": len(rs)} for v, rs in out.items()}
    (REP / "marl_v2_events.json").write_text(json.dumps({"summary": summ, "runs": out}, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    train(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "train" else report()
