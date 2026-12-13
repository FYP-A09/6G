"""Can the distilled actor inherit the optimiser's robustness if it is taught on more than one traffic mix?

smpc_distill.py showed that an actor distilled from the one-step stochastic MPC is the best controller of an ordinary
week but keeps only a sixth to a half of its teacher's advantage under two unseen traffic mixes. There the teacher was
only ever shown on recorded traffic. Here every training day or episode gets a random mix, drawn as in marl_v2_robust.py
(eMBB x[1, 1.5], URLLC x[1, 3], mMTC x[1, 10], each with probability 0.5 and otherwise 1), and the MPC, which rescales
its scenarios with the recent traffic level, labels the states of the rescaled network.

  mixbc   DAgger on 40 + 20 + 20 randomly rescaled training days
  mixft   mixbc fine-tuned by MAPPO on random mixes (4000 episodes)
  mixmu   the control: MAPPO from scratch with the same 20 inputs on the same random mixes (8000 episodes)

Checkpoints are chosen on the validation days 41-44, once as recorded and once under four fixed random mixes drawn from
the training distribution. The two test mixes are used for neither training nor selection. Ten seeds each, evaluated
like smpc_distill.py.

Run: python src/unified/smpc_mix.py train|scratch <seed> ; python src/unified/smpc_mix.py report|city
Writes data/processed/unified/smpc_distill_mix{bc,ft,mu}_<seed>.pt, reports/unified/smpc_mix.json,
reports/unified/smpc_mix_city.json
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
from unified.env import ModelConfig, run_policy  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402

CK, REP, DAY = sd.CK, sd.REP, sd.DAY
DAGGER = (40, 20, 20)


def draw_mix(g):
    """One random traffic mix: the distribution of marl_v2_robust.RandomMixEnv."""
    return np.array([g.uniform(1, 1.5) if g.random() < 0.5 else 1.0, np.exp(g.uniform(0, np.log(3))) if g.random() < 0.5 else 1.0,
                     np.exp(g.uniform(0, np.log(10))) if g.random() < 0.5 else 1.0], np.float32)


class MixEnv(sd.MuEnv):
    """MuEnv whose demand, forecast and trailing mean are rescaled by a new random mix at every reset."""

    def __init__(self, *a, mixes=None, seed=0, **kw):
        super().__init__(*a, seed=seed, **kw)
        self.base_demand, self.base_forecast, self.base_mu = self.demand, self.forecast, self.mu
        self.mix_rng, self.mixes, self.mult = np.random.default_rng(seed + 1), mixes, np.ones(3, np.float32)

    def set_mix(self, mult):
        self.mult = np.asarray(mult, np.float32)
        self.demand, self.forecast, self.mu = self.base_demand * self.mult, self.base_forecast * self.mult, self.base_mu * self.mult

    def reset(self, start=None):
        self.set_mix(draw_mix(self.mix_rng))
        return super().reset(start)


def teacher(pl, p, base):
    """The one-step stochastic MPC on a rescaled network. Its scenarios are linear in the traffic, so they rescale with it."""
    def policy(env, obs):
        dS = pl.scenarios(base + env.t, 1, p["kappa"]) * env.mult
        return smpc.plan([smpc.stage(dS, env.capacity_at(env.t), p["lam"], env.cfg)], env.prev_action, env.cfg.w_churn)
    return policy


def make(D, F, pl, seed):
    a, b = m.TRAIN_DAYS[0] * DAY, m.TRAIN_DAYS[1] * DAY
    return MixEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b], seed=seed, mu=pl.mu[a:b], base=0), a


def validator(D, F, pl, agent):
    """Mean daily reward on days 41-44: half as recorded, half under four fixed random mixes."""
    a, b = 41 * DAY - 1, 45 * DAY
    g = np.random.default_rng(12345)
    envs = []
    for i in range(4):
        for mult in (np.ones(3, np.float32), draw_mix(g)):
            envs.append((sd.MuEnv(D[a:b] * mult, m.nbrs(), ModelConfig(), episode_len=36, forecast=F[a:b] * mult, mu=pl.mu[a:b] * mult, base=0), DAY * i + 1))
    return lambda: float(np.mean([run_policy(e, agent.policy, s, DAY)["mean_reward"] for e, s in envs]))


def train(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    D, F, pl, p = sd.setup()
    env, base = make(D, F, pl, seed)
    mpc = teacher(pl, p, base)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    rng = np.random.default_rng(seed)
    t0, Os, Ys = time.time(), [], []
    for r, n in enumerate(DAGGER):
        starts = [int(d) * DAY + 1 for d in rng.choice(39, n, replace=n > 39)]
        O, Y = sd.collect(env, mpc if r == 0 else agent.policy, mpc, starts)
        Os.append(O); Ys.append(Y)
        loss = sd.fit(agent.actor, np.concatenate(Os), np.concatenate(Ys), seed=seed + r)
        print(f"seed {seed} mix DAgger round {r}: {sum(len(o) for o in Os)} samples, loss {loss:.4f}, {time.time() - t0:.0f}s", flush=True)
    score = validator(D, F, pl, agent)
    v0 = score()
    torch.save({"actor": copy.deepcopy(agent.actor.state_dict()), "val": v0, "n": env.N, "f": env.obs_dim}, CK / f"smpc_distill_mixbc_{seed}.pt")
    print(f"seed {seed} mix bc validation {v0:.4f}", flush=True)
    with torch.no_grad():
        agent.actor.log_std.fill_(-1.5)
    best, state, curve = sd.finetune(agent, env, score, sd.FT_EPISODES, f"seed {seed} mixft", v0)
    torch.save({"actor": state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "bc_val": v0}, CK / f"smpc_distill_mixft_{seed}.pt")
    print("saved", seed, flush=True)


def scratch(seed):
    torch.set_num_threads(2)
    D, F, pl, _ = sd.setup()
    env, _ = make(D, F, pl, seed)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    best, state, curve = sd.finetune(agent, env, validator(D, F, pl, agent), sd.SCRATCH_EPISODES, f"seed {seed} mixmu", -1.0)
    torch.save({"actor": state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim}, CK / f"smpc_distill_mixmu_{seed}.pt")
    print("saved", seed, flush=True)


def report():
    from scipy import stats

    from unified.residual_plus import stat
    tests = ("week", "holiday", "events", "growth_6g", "massive_iot")
    runs = sd.evaluate(("mixbc", "mixft", "mixmu"))
    plain = json.loads((REP / "smpc_distill.json").read_text(encoding="utf-8"))["runs"]
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["results"]["smpc_h1"]
    summary = {k: {t: {q: stat([s[t][q] for s in rs.values()]) for q in ("reward", "urllc") + (("cvar90",) if t == "events" else ())}
                   for t in tests} | {"val": stat([s["val"] for s in rs.values()]), "seeds": len(rs)} for k, rs in runs.items()}
    per = {k: {t: np.mean([s[t]["per"] for s in rs.values()], axis=0) for t in tests} for k, rs in (runs | {"ft": plain["ft"]}).items()}
    per["smpc"] = {t: np.array(sm[t]["per"]) for t in tests if "per" in sm[t]}
    comp = {}
    for a, b in (("mixft", "ft"), ("mixft", "mixmu"), ("mixft", "smpc"), ("mixbc", "smpc")):
        for t in tests:
            if a in per and b in per and t in per[b]:
                d = per[a][t] - per[b][t]
                comp[f"{a}_vs_{b}_{t}"] = {"mean": round(float(d.mean()), 4), "pos": int((d > 0).sum()), "n": len(d), "p": round(float(stats.wilcoxon(d).pvalue), 4)}
    out = {"dagger_days": DAGGER, "summary": summary, "comparisons": comp, "runs": runs}
    (REP / "smpc_mix.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {t: round(v[t]["reward"]["mean"], 4) for t in tests} for k, v in summary.items()}, indent=1))
    print(json.dumps(comp, indent=1))


if __name__ == "__main__":
    {"train": lambda: train(int(sys.argv[2])), "scratch": lambda: scratch(int(sys.argv[2])), "report": report,
     "city": lambda: sd.city(("mixft", "mixmu"), "smpc_mix_city.json")}[sys.argv[1]]()
