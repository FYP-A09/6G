"""Distilling the stochastic MPC into the shared actor.

smpc.py showed that a one-step MPC that maximises the expected reward over conformal scenarios of the forecast error
is level with MAPPO on ordinary days and the most robust controller under a new traffic mix, but it needs the QoS
model, the calibrated residuals and about 50 ms per decision for 25 cells. Can a shared actor inherit its behaviour?

  input     the actor's usual 17 features plus m(t)/C, the cell's mean forecast over the past day per slice: the
            quantity the MPC scales its scenarios by, and the one feature that tells a policy the traffic level
            has changed (20 inputs)
  bc        behaviour cloning on the MPC's splits with DAgger: round 0 rolls the MPC itself over 20 random training
            days; rounds 1 and 2 roll the current actor over 10 more days each and label every visited state with
            the MPC's split. Loss: cross-entropy between the MPC's shares and softmax of the actor's logits
  ft        the bc actor fine-tuned by MAPPO on the reward (4000 episodes, exploration log-std -1.5, the checkpoint
            chosen on the ordinary validation days 41-44 among the bc start and every 500 episodes)
  mu        the control: MAPPO from scratch with the same 20 inputs and its usual 8000 episodes, so that a gain of ft
            over the plain MAPPO can be attributed to the teacher rather than to the extra input

Ten seeds each (the seed sets the DAgger days, the initialisation and the PPO run). Evaluated like residual_plus.py:
held-out week, holiday window, 28 random-event episodes (seed 777), the two traffic-mix shifts.

Run: python src/unified/smpc_distill.py train|scratch <seed> ; python src/unified/smpc_distill.py report ;
     python src/unified/smpc_distill.py city      (all 10,000 cells, zero-shot, the protocol of city_control.py)
Writes data/processed/unified/smpc_distill_{bc,ft,mu}_<seed>.pt, reports/unified/smpc_distill.json, reports/unified/smpc_distill_city.json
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
from unified.env import ModelConfig, UnifiedSlicingEnv  # noqa: E402
from unified.marl_v2_ppo import EP_PER_UPDATE, PPO, VAL_EVERY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
DAY = m.DAY
C = ModelConfig().capacity_mbps
FT_EPISODES = 4000
SCRATCH_EPISODES = 8000         # the control gets the plain MAPPO's budget
DAGGER = (20, 10, 10)          # days rolled in each round: the MPC itself, then the actor twice


class MuEnv(UnifiedSlicingEnv):
    """The plain environment with the trailing mean forecast m(t)/C appended to every cell's observation."""

    def __init__(self, *a, mu=None, base=0, **kw):
        super().__init__(*a, **kw)
        self.mu, self.base = mu, base
        self.obs_dim += 3

    def _obs(self):
        return np.concatenate([super()._obs(), (self.mu[self.base + self.t] / C).astype(np.float32)], axis=1)


def with_mu(policy, mu, base):
    """Wrap an actor policy for an environment without the extra input (evaluation windows)."""
    def pol(env, obs):
        return policy(env, np.concatenate([obs, (mu[base + env.t] / C).astype(np.float32)], axis=1))
    return pol


def setup():
    smpc._init()
    D, F, pl = smpc._G["D"], smpc._G["F"], smpc._G["pl"]
    p = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["chosen"]["smpc_h1"]
    return D, F, pl, p


def collect(env, act, label, starts):
    """Roll `act` from each start for a day; return the observations and `label`'s split at every visited state."""
    O, Y = [], []
    for s0 in starts:
        obs = env.reset(start=s0)
        env.t_end = s0 + DAY - 2
        done = False
        while not done:
            y = label(env, obs)
            O.append(obs.copy()); Y.append(y[:, :4].astype(np.float32))
            obs, _, _, done, _ = env.step(act(env, obs) if act is not label else y)
    return np.concatenate(O), np.concatenate(Y)


def fit(actor, O, Y, epochs=30, lr=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(actor.mean.parameters(), lr=lr)
    O, Y = torch.from_numpy(O), torch.from_numpy(Y)
    for _ in range(epochs):
        perm = torch.randperm(len(O), generator=g)
        for i in range(0, len(perm), 1024):
            idx = perm[i:i + 1024]
            loss = -(Y[idx] * torch.log_softmax(actor.mean(O[idx]), dim=-1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


def validator(D, F, pl, agent):
    """Mean daily reward of the agent's current policy on the ordinary validation days 41-44."""
    from unified.env import run_policy
    a = 41 * DAY - 1
    val = MuEnv(D[a:45 * DAY], m.nbrs(), ModelConfig(), episode_len=36, forecast=F[a:45 * DAY], mu=pl.mu, base=a)
    return lambda: float(np.mean([run_policy(val, agent.policy, DAY * i + 1, DAY)["mean_reward"] for i in range(4)]))


def finetune(agent, env, score, episodes, tag, v0):
    """MAPPO updates; returns the best checkpoint on the validation days (the starting one included if v0 > 0)."""
    t0 = time.time()
    best, best_state, curve = v0, copy.deepcopy(agent.actor.state_dict()), [(0, round(v0, 4))] if v0 > 0 else []
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            v = score()
            curve.append((ep + EP_PER_UPDATE, round(v, 4)))
            if v > best:
                best, best_state = v, copy.deepcopy(agent.actor.state_dict())
            print(f"{tag} ep {ep + EP_PER_UPDATE}: validation {v:.4f} (best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    return best, best_state, curve


def train(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    D, F, pl, p = setup()
    a, b = DAY, 41 * DAY
    env = MuEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b], seed=seed, mu=pl.mu, base=a)
    mpc = smpc.smpc_policy(pl, p, a)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    rng = np.random.default_rng(seed)
    days = rng.permutation(39)[:sum(DAGGER)]                       # training days 1..39 relative to the window
    t0, Os, Ys, k = time.time(), [], [], 0
    for r, n in enumerate(DAGGER):
        starts = [int(d) * DAY + 1 for d in days[k:k + n]]
        k += n
        O, Y = collect(env, mpc if r == 0 else agent.policy, mpc, starts)
        Os.append(O); Ys.append(Y)
        loss = fit(agent.actor, np.concatenate(Os), np.concatenate(Ys), seed=seed + r)
        print(f"seed {seed} DAgger round {r}: {sum(len(o) for o in Os)} samples, loss {loss:.4f}, {time.time() - t0:.0f}s", flush=True)
    score = validator(D, F, pl, agent)
    v0 = score()
    torch.save({"actor": copy.deepcopy(agent.actor.state_dict()), "val": v0, "n": env.N, "f": env.obs_dim}, CK / f"smpc_distill_bc_{seed}.pt")
    print(f"seed {seed} bc validation {v0:.4f}", flush=True)
    with torch.no_grad():
        agent.actor.log_std.fill_(-1.5)
    best, best_state, curve = finetune(agent, env, score, FT_EPISODES, f"seed {seed} ft", v0)
    torch.save({"actor": best_state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim, "bc_val": v0}, CK / f"smpc_distill_ft_{seed}.pt")
    print("saved", seed, flush=True)


def scratch(seed):
    """MAPPO from scratch on the same 20 inputs: marl_v2_ppo.py's protocol with m(t)/C added to the observation."""
    torch.set_num_threads(2)
    D, F, pl, _ = setup()
    a, b = m.TRAIN_DAYS[0] * DAY, m.TRAIN_DAYS[1] * DAY
    env = MuEnv(D[a:b], m.nbrs(), ModelConfig(), episode_len=36, start_range=(0, b - a - 41), forecast=F[a:b], seed=seed, mu=pl.mu, base=a)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    best, best_state, curve = finetune(agent, env, validator(D, F, pl, agent), SCRATCH_EPISODES, f"seed {seed} mu", -1.0)
    torch.save({"actor": best_state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim}, CK / f"smpc_distill_mu_{seed}.pt")
    print("saved", seed, flush=True)


def actor_policy(f):
    ck = torch.load(f, weights_only=False)
    a = PPO(ck["n"], ck["f"], np.zeros((ck["n"], ck["n"])), "mappo", 0)
    a.actor.load_state_dict(ck["actor"])
    return a.policy, ck


def evaluate(kinds):
    """Every saved actor of the given kinds on the five test windows: {kind: {seed: {window: scores}}}."""
    from unified.marl_v2_safe import cvar
    from unified.marl_v2_shift import SCENARIOS, scaled
    from unified.residual_plus import plain_env, run
    D, F, pl, _ = setup()
    a = 45 * DAY - 1
    wins = {"week": (plain_env(D, F, a, 52 * DAY), a, 7, pl.mu), "holiday": (plain_env(D, F, 52 * DAY - 1, 61 * DAY), 52 * DAY - 1, 9, pl.mu),
            "events": (plain_env(D, F, a, 52 * DAY, events=True), a, 28, pl.mu)}
    for name in ("growth_6g", "massive_iot"):
        Ds, Fs = scaled(D, F, SCENARIOS[name])
        wins[name] = (plain_env(Ds, Fs, a, 52 * DAY), a, 7, smpc.trailing_mean(Fs))
    runs = {}
    for kind in kinds:
        for f in sorted(CK.glob(f"smpc_distill_{kind}_*.pt")):
            pol0, ck = actor_policy(f)
            r = {"val": ck["val"]}
            for w, (env, base, n, mu) in wins.items():
                pol = with_mu(pol0, mu, base)
                if w == "events":
                    env.ev_rng = np.random.default_rng(777)
                    rows = [run(env, pol, 1 + 36 * k, 36) for k in range(n)]
                else:
                    rows = [run(env, pol, DAY * k + 1, DAY) for k in range(n)]
                r[w] = {"reward": float(np.mean([x["reward"] for x in rows])), "urllc": float(np.mean([x["urllc"] for x in rows])),
                        "per": [round(x["reward"], 4) for x in rows]}
                if w == "events":
                    r[w]["cvar90"] = cvar(np.concatenate([x["viol"] for x in rows]))
            runs.setdefault(kind, {})[f.stem.split("_")[-1]] = r
            print(kind, f.stem.split("_")[-1], {w: round(v["reward"], 4) for w, v in r.items() if isinstance(v, dict)}, flush=True)
    return runs


def report():
    from unified.residual_plus import stat
    p = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["chosen"]["smpc_h1"]
    runs = evaluate(("bc", "ft", "mu"))
    tests = ("week", "holiday", "events", "growth_6g", "massive_iot")
    summary = {k: {t: {q: stat([s[t][q] for s in rs.values()]) for q in ("reward", "urllc") + (("cvar90",) if t == "events" else ())}
                   for t in tests} | {"seeds": len(rs)} for k, rs in runs.items()}
    sm = json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["results"]["smpc_h1"]
    rp = json.loads((REP / "residual_plus.json").read_text(encoding="utf-8"))["runs"]
    comp = {}
    for k in runs:
        for t in ("week", "holiday", "events"):
            mine = np.mean([s[t]["per"] for s in runs[k].values()], axis=0)
            mapp = np.mean([s[t]["per_ep" if t == "events" else "per_day"] for s in rp["mappo"].values()], axis=0)
            comp[f"{k}_vs_smpc_{t}"] = {"mean": round(float((mine - np.array(sm[t]["per"])).mean()), 4), "pos": int((mine > np.array(sm[t]["per"])).sum()), "n": len(mine)}
            comp[f"{k}_vs_mappo_{t}"] = {"mean": round(float((mine - mapp).mean()), 4), "pos": int((mine > mapp).sum()), "n": len(mine)}
            if k == "ft" and "mu" in runs:
                mu_ = np.mean([s[t]["per"] for s in runs["mu"].values()], axis=0)
                comp[f"ft_vs_mu_{t}"] = {"mean": round(float((mine - mu_).mean()), 4), "pos": int((mine > mu_).sum()), "n": len(mine)}
    out = {"dagger_days": DAGGER, "ft_episodes": FT_EPISODES, "smpc_params": p, "summary": summary, "comparisons": comp, "runs": runs}
    (REP / "smpc_distill.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {t: round(v[t]["reward"]["mean"], 4) for t in tests} for k, v in summary.items()}, indent=1))
    print(json.dumps(comp, indent=1))


def city(kinds=("bc", "ft", "mu"), out="smpc_distill_city.json", pols=None):
    """Every distilled, fine-tuned and control actor on the whole grid, zero-shot, over the 16 test days."""
    from unified import city_control as cc
    torch.set_num_threads(4)
    torch.set_flush_denormal(True)
    t0, regs = time.time(), cc.regions()
    # pols: (family, seed, function of the trailing mean that returns the policy)
    pols = pols or [(k, f.stem.split("_")[-1], lambda mu, q=actor_policy(f)[0]: with_mu(q, mu, 0)) for k in kinds for f in sorted(CK.glob(f"smpc_distill_{k}_*.pt"))]
    per = {k: {s: {g: {"reward": [], "urllc": []} for g in regs} for kk, s, _ in pols if kk == k} for k in kinds if any(x[0] == k for x in pols)}
    for d0, d1 in ((45, 49), (49, 53), (53, 57), (57, 61)):          # four days at a time keeps the 10,000-cell arrays small
        cc.D0, cc.D1 = d0 - 1, d1                                    # one day earlier, for the trailing mean
        env = cc.build_env()
        mu = smpc.trailing_mean(env.forecast).astype(np.float32)
        for k, s, mk in pols:
            pol = mk(mu)
            for d in range(d0, d1):
                R, OK = cc.run_day(env, pol, (d - cc.D0) * DAY + 1)
                for g, msk in regs.items():
                    per[k][s][g]["reward"].append(round(float(R[:, msk].mean()), 5))
                    per[k][s][g]["urllc"].append(round(float(OK[:, msk, 1].mean()), 5))
        print("city days", d0, d1 - 1, f"{time.time() - t0:.0f}s", flush=True)
        del env, mu
    ref = json.loads((REP / "city_control.json").read_text(encoding="utf-8"))["controllers"]
    sm = json.loads((REP / "smpc_city.json").read_text(encoding="utf-8"))["per_day"]
    summary = {}
    for wn, (a, b) in cc.WIN.items():
        sl, summary[wn] = slice(a - 45, b - 45), {}
        for g in regs:
            mappo = np.array([ref[n]["per_day"][g]["reward"][sl] for n in ref if n.startswith("mappo_s")])
            teacher = np.array(sm[g]["reward"][sl])
            row = {"smpc": round(float(teacher.mean()), 4), "mappo": round(float(mappo.mean()), 4)}
            for k in per:
                x = np.array([v[g]["reward"][sl] for v in per[k].values()])
                row[k] = {"reward": round(float(x.mean()), 4), "sd": round(float(x.mean(axis=1).std(ddof=1)), 4) if len(x) > 1 else 0.0,
                          "urllc": round(float(np.mean([v[g]["urllc"][sl] for v in per[k].values()])), 4), "seeds": len(x),
                          "seeds_above_mappo_mean": int((x.mean(axis=1) > mappo.mean()).sum()), "seeds_above_smpc": int((x.mean(axis=1) > teacher.mean()).sum()),
                          "days_above_smpc": int((x.mean(axis=0) > teacher).sum()), "days_above_mappo": int((x.mean(axis=0) > mappo.mean(axis=0)).sum()), "days": b - a}
            summary[wn][g] = row
    (REP / out).write_text(json.dumps({"summary": summary, "per_day": per, "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    for wn in summary:
        for g, row in summary[wn].items():
            print(wn, g, {k: v if isinstance(v, float) else (v["reward"], v["urllc"], v["seeds_above_smpc"], v["days_above_smpc"]) for k, v in row.items()})


if __name__ == "__main__":
    {"train": lambda: train(int(sys.argv[2])), "scratch": lambda: scratch(int(sys.argv[2])), "report": report, "city": city}[sys.argv[1]]()
