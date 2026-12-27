"""One actor with everything that worked: a residual on the tuned rule, taught by the optimiser, on random mixes and events.

Earlier experiments each repaired one weakness of the shared actor: the stochastic MPC as a teacher raises its reward on
ordinary days (smpc_distill.py), random traffic mixes make it robust to a new mix (smpc_mix.py), and the residual form
makes it robust to events (marl_v2_safe.py). Do the three add up? Inputs: the 17 features, the cell's capacity factor,
the recent traffic level m(t)/C and, for a residual actor, the rule's split. Every training episode draws a random mix
(smpc_mix.draw_mix) and, with probability 0.6, a random event (marl_v2_events.EventEnv).

  one      residual on the tuned rule + teacher: DAgger on the stochastic MPC's splits (160 + 80 + 80 six-hour episodes;
           the loss is on the split the residual actor produces), then 4000 MAPPO episodes
  oneres   the same residual actor without the teacher: MAPPO from the rule, 8000 episodes
  onedir   the same teacher without the residual form: the actor outputs the split directly
  onegate  evaluation only: `one` behind the twin gate of marl_v2_gate.py (margin 0, the tuned rule as the fallback)

Checkpoints are chosen on the validation days by the mean of three scores: days 41-44 as recorded, the same days under
four fixed random mixes, and 15 fixed random event episodes. Neither the two test mixes nor the test events (seed 777)
are used. Ten seeds each, evaluated on the five windows of smpc_distill.py.

Run: python src/unified/combined.py train <variant> <seed> ; python src/unified/combined.py report|city
Writes data/processed/unified/combined_<variant>_<seed>.pt, reports/unified/combined.json, reports/unified/combined_city.json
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
from unified import smpc  # noqa: E402
from unified import smpc_distill as sd  # noqa: E402
from unified.env import ModelConfig  # noqa: E402
from unified.marl_v2_events import EventEnv, capacity_feature  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, PPO, VAL_EVERY  # noqa: E402
from unified.marl_v2_safe import SafeEnv, base_split, combine, run  # noqa: E402
from unified.smpc_mix import draw_mix  # noqa: E402

CK, REP, DAY, C = sd.CK, sd.REP, sd.DAY, sd.C
DAGGER = (160, 80, 80)                                   # six-hour episodes per round
#            residual, teacher, MAPPO episodes
VARIANTS = {"one": (True, True, 4000), "oneres": (True, False, 8000), "onedir": (False, True, 4000)}
BASE_AT = 18                                             # the rule's split follows the 17 features and the capacity


class AllEnv(SafeEnv):
    """SafeEnv (capacity input, random events, optional residual action) with a random traffic mix and m(t)/C."""

    def __init__(self, *a, mu=None, mix_seed=0, **kw):
        self.mu = mu
        super().__init__(*a, **kw)
        self.obs_dim += 3
        self.raw = (self.base_demand, self.base_forecast, mu)
        self.mix_rng = np.random.default_rng(mix_seed)

    def reset(self, start=None):
        k = draw_mix(self.mix_rng)
        self.base_demand, self.base_forecast, self.mu = (x * k for x in self.raw)
        self.demand, self.forecast = self.base_demand.copy(), self.base_forecast.copy()
        return super().reset(start)                      # resets the last event's capacities and draws a new event

    def _obs(self):
        return np.concatenate([super()._obs(), self.mu[self.t] / C], axis=1).astype(np.float32)


def teacher(pl, p, base):
    """The one-step stochastic MPC on the environment's own forecast, capacity and (rescaled) traffic level."""
    def policy(env):
        b = ((base + env.t + 1) % DAY) * smpc.BLOCKS // DAY
        dS = np.maximum(env.forecast[env.t][None].astype(np.float64) + p["kappa"] * env.mu[env.t][None] * pl.R[1][..., b], 0.0)
        return smpc.plan([smpc.stage(dS, env.capacity_at(env.t), p["lam"], env.cfg)], env.prev_action, env.cfg.w_churn)
    return policy


def wrap(policy, residual, mu, base):
    """Run an actor trained in AllEnv in any environment by rebuilding its extra inputs and its action."""
    def pol(env, obs):
        parts = [obs, capacity_feature(env)]
        if residual:
            parts.append(base_split(env))
        a = policy(env, np.concatenate([*parts, mu[base + env.t] / C], axis=1).astype(np.float32))
        return combine(parts[2], a) if residual else a
    return pol


def collect(env, act, label, episodes):
    """Roll `act` (None: the teacher itself) for random six-hour episodes; return observations and the teacher's splits."""
    O, Y = [], []
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            y = label(env)
            O.append(obs.copy()); Y.append(y[:, :4].astype(np.float32))
            if act is None:                              # in the residual environment the action is a correction of the base
                a = y / np.maximum(env._base, 1e-9) if env.residual else y
            else:
                a = act(env, obs)
            obs, _, _, done, _ = env.step(a)
    return np.concatenate(O), np.concatenate(Y)


def fit(actor, O, Y, residual, epochs=30, lr=1e-3, seed=0):
    """Cross-entropy between the teacher's split and the split the actor produces (after the residual's base)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(actor.mean.parameters(), lr=lr)
    O, Y = torch.from_numpy(O), torch.from_numpy(Y)
    off = torch.log(O[:, BASE_AT:BASE_AT + 4]) if residual else torch.zeros(len(O), 4)
    for _ in range(epochs):
        perm = torch.randperm(len(O), generator=g)
        for i in range(0, len(perm), 1024):
            idx = perm[i:i + 1024]
            loss = -(Y[idx] * torch.log_softmax(actor.mean(O[idx]) + off[idx], dim=-1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


def validator(D, F, pl, agent, residual):
    a, b = 41 * DAY - 1, 45 * DAY
    g = np.random.default_rng(12345)

    def plain(k, events=False):
        e = EventEnv(D[a:b] * k, m.nbrs(), ModelConfig(), episode_len=36, forecast=F[a:b] * k, cap_obs=False, events=events)
        e.p_event = 1.0
        return e, wrap(agent.policy, residual, (pl.mu[a:b] * k).astype(np.float32), 0)
    one = np.ones(3, np.float32)
    nominal, ev, mixes = plain(one), plain(one, True), [plain(draw_mix(g)) for _ in range(4)]

    def score():
        n = np.mean([run(*nominal, DAY * i + 1, DAY)[0] for i in range(4)])
        x = np.mean([run(*e, DAY * i + 1, DAY)[0] for i, e in enumerate(mixes)])
        ev[0].ev_rng = np.random.default_rng(1234)
        v = np.mean([run(*ev, 1 + 36 * k, 36)[0] for k in range(15)])
        return float((n + x + v) / 3), float(n), float(x), float(v)
    return score


def train(variant, seed):
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    residual, taught, episodes = VARIANTS[variant]
    D, F, pl, p = sd.setup()
    a, b = m.TRAIN_DAYS[0] * DAY, m.TRAIN_DAYS[1] * DAY
    env = AllEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b], seed=seed,
                 mu=pl.mu[a:b].astype(np.float32), mix_seed=seed + 1, cap_obs=True, events=True, event_seed=seed, residual=residual)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    if residual:                                         # start at the rule
        with torch.no_grad():
            agent.actor.mean[-1].weight.zero_(); agent.actor.mean[-1].bias.zero_()
    t0, score = time.time(), validator(D, F, pl, agent, residual)
    print(variant, seed, "start", [round(x, 4) for x in score()], flush=True)
    if taught:
        lab, Os, Ys = teacher(pl, p, a), [], []
        for r, n in enumerate(DAGGER):
            O, Y = collect(env, None if r == 0 else agent.policy, lab, n)
            Os.append(O); Ys.append(Y)
            loss = fit(agent.actor, np.concatenate(Os), np.concatenate(Ys), residual, seed=seed + r)
            print(f"{variant} {seed} DAgger {r}: loss {loss:.4f}, val {[round(x, 4) for x in score()]} {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        agent.actor.log_std.fill_(-1.5)
    v = score()
    best, state, curve = v[0], copy.deepcopy(agent.actor.state_dict()), [(0, *(round(x, 4) for x in v))]
    cloned = copy.deepcopy(state)
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            v = score()
            curve.append((ep + EP_PER_UPDATE, *(round(x, 4) for x in v)))
            if v[0] > best:
                best, state = v[0], copy.deepcopy(agent.actor.state_dict())
            print(f"{variant} {seed} ep {ep + EP_PER_UPDATE}: val {v[0]:.4f} (nominal {v[1]:.4f}, mixes {v[2]:.4f}, events {v[3]:.4f}; "
                  f"best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": state, "cloned": cloned, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "residual": residual},
               CK / f"combined_{variant}_{seed}.pt")
    print("saved", variant, seed, flush=True)


def load(f, key="actor"):
    """(policy, residual flag, checkpoint); wrap() turns the policy into one that runs in any environment."""
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], np.zeros((ck["n"], ck["n"])), "mappo", 0)
    a.actor.load_state_dict(ck[key])
    return a.policy, ck["residual"], ck


def files():
    return [(*f.stem.split("_")[1:], f) for v in VARIANTS for f in sorted(CK.glob(f"combined_{v}_[0-9]*.pt"))]


def report(only=()):
    """Score every actor; `only` rescores the named variants and keeps the others from combined.json."""
    from scipy import stats

    from unified.marl_v2_safe import cvar
    from unified.marl_v2_shift import SCENARIOS, scaled
    from unified.residual_plus import plain_env, stat
    from unified.whatif import gated
    D, F, pl, _ = sd.setup()
    a = 45 * DAY - 1
    wins = {"week": (plain_env(D, F, a, 52 * DAY), a, 7, pl.mu), "holiday": (plain_env(D, F, 52 * DAY - 1, 61 * DAY), 52 * DAY - 1, 9, pl.mu),
            "events": (plain_env(D, F, a, 52 * DAY, events=True), a, 28, pl.mu)}
    for name in ("growth_6g", "massive_iot"):
        Ds, Fs = scaled(D, F, SCENARIOS[name])
        wins[name] = (plain_env(Ds, Fs, a, 52 * DAY), a, 7, smpc.trailing_mean(Fs))
    runs = json.loads((REP / "combined.json").read_text(encoding="utf-8"))["runs"] if only else {}
    jobs = [(v, s, f, "actor") for v, s, f in files()] + [("onegate", s, f, "actor") for v, s, f in files() if v == "one"] + [("onebc", s, f, "cloned") for v, s, f in files() if v == "one"]
    for v, s, f, key in jobs:
        if only and v not in only:
            continue
        pol0, residual, ck = load(f, key)
        r = {"val": ck["val"]}
        for w, (env, base, n, mu) in wins.items():
            pol = wrap(pol0, residual, mu, base)
            if v == "onegate":
                pol = gated(pol)
            env.ev_rng = np.random.default_rng(777)
            rows = [run(env, pol, 1 + 36 * k, 36) if w == "events" else run(env, pol, DAY * k + 1, DAY) for k in range(n)]
            r[w] = {"reward": float(np.mean([x[0] for x in rows])), "urllc": float(np.mean([x[1] for x in rows])), "per": [round(x[0], 4) for x in rows]}
            if w == "events":
                r[w]["cvar90"] = cvar(np.concatenate([x[2] for x in rows]))
        runs.setdefault(v, {})[s] = r
        print(v, s, {w: round(r[w]["reward"], 4) for w in wins}, flush=True)
    tests = tuple(wins)
    summary = {v: {t: {q: stat([x[t][q] for x in rs.values()]) for q in ("reward", "urllc") + (("cvar90",) if t == "events" else ())} for t in tests}
               | {"seeds": len(rs)} for v, rs in runs.items()}
    per = {v: {t: np.mean([x[t]["per"] for x in rs.values()], axis=0) for t in tests} for v, rs in runs.items()}
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["results"]["smpc_h1"]
    rp = json.loads((REP / "residual_plus.json").read_text(encoding="utf-8"))["runs"]
    per["smpc"] = {t: np.array(sm[t]["per"]) for t in tests}
    for k in ("mappo", "res"):
        per[k] = {t: np.mean([x[t]["per_ep" if t == "events" else "per_day"] for x in rp[k].values()], axis=0) for t in ("week", "holiday", "events")}
    comp = {}
    for b in ("smpc", "mappo", "res", "oneres", "onedir"):
        for t in tests:
            if "one" in per and t in per.get(b, {}):
                d = per["one"][t] - per[b][t]
                comp[f"one_vs_{b}_{t}"] = {"mean": round(float(d.mean()), 4), "pos": int((d > 0).sum()), "n": len(d), "p": round(float(stats.wilcoxon(d).pvalue), 4)}
    (REP / "combined.json").write_text(json.dumps({"dagger_episodes": DAGGER, "summary": summary, "comparisons": comp, "runs": runs}, indent=2), encoding="utf-8")
    for v, s in summary.items():
        print(v, {t: (round(s[t]["reward"]["mean"], 4), round(100 * s[t]["urllc"]["mean"], 1)) for t in tests}, "CVaR", round(100 * s["events"]["cvar90"]["mean"], 1))
    for k, c in comp.items():
        print(k, c)


def city():
    """Zero-shot on all 10,000 cells over the 16 test days."""
    from unified.whatif import gated
    pols = [(v, s, lambda mu, q=load(f): wrap(q[0], q[1], mu, 0)) for v, s, f in files()]
    pols += [("onegate", s, lambda mu, q=load(f): gated(wrap(q[0], q[1], mu, 0))) for v, s, f in files() if v == "one"]
    sd.city((*VARIANTS, "onegate"), "combined_city.json", pols)


if __name__ == "__main__":
    {"train": lambda: train(sys.argv[2], int(sys.argv[3])), "report": lambda: report(tuple(sys.argv[2:])), "city": city}[sys.argv[1]]()
