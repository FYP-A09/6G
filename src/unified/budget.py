"""Does more training help? MAPPO with four times the episode budget.

Every MAPPO in the papers was trained for 8000 episodes, and its validation curve was still rising at the end
(seed 0: 0.9100 at 7500 episodes, 0.9103 at 8000). A reviewer may ask whether the learners' small margin over the
tuned rule and the MPC, or their gap to the stochastic MPC, is an artefact of that budget. This script trains MAPPO
for 32,000 episodes with the protocol of marl_v2_ppo.py (25 cells, days 1-40, validation days 41-44 every 500
episodes) and keeps two checkpoints of the same run: the best validation within the first 8000 episodes and the best
over all 32,000. The comparison is paired by seed, so the budget is the only difference.

Evaluated like residual_plus.py: held-out week, holiday window, 28 random-event episodes, the two traffic-mix shifts.

Run: python src/unified/budget.py train <seed> ; python src/unified/budget.py report
Writes data/processed/unified/budget_mappo_<seed>.pt, reports/unified/budget.json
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
from unified.marl_v2_ppo import EP_PER_UPDATE, PPO, VAL_DAYS, VAL_EVERY, week  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
LONG, SHORT = 32000, 8000


def train(seed):
    torch.set_num_threads(2)
    out = CK / f"budget_mappo_{seed}.pt"
    part = CK / f"budget_mappo_{seed}.partial.pt"
    D, F = m.build_data()
    env = m.make_env(D, F, m.TRAIN_DAYS[0] * m.DAY, m.TRAIN_DAYS[1] * m.DAY, seed)
    val = m.make_env(D, F, VAL_DAYS[0] * m.DAY - 1, VAL_DAYS[1] * m.DAY)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    best = {"short": (-1.0, None), "long": (-1.0, None)}
    curve, ep0, t0 = [], 0, time.time()
    if part.exists():                                   # resume after an interruption (the run is long)
        ck = torch.load(part, weights_only=False)
        agent.actor.load_state_dict(ck["actor_now"]); agent.value.load_state_dict(ck["value_now"]); agent.opt.load_state_dict(ck["opt"])
        best, curve, ep0 = ck["best"], ck["curve"], ck["ep"]
        env.rng = np.random.default_rng(seed + ep0)
        torch.manual_seed(seed + ep0)
        print(f"seed {seed} resumed at {ep0}", flush=True)
    for ep in range(ep0, LONG, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        e = ep + EP_PER_UPDATE
        if e % VAL_EVERY == 0:
            v = float(np.mean(week(val, agent.policy, 4)))
            curve.append((e, round(v, 4)))
            for k in ("short", "long") if e <= SHORT else ("long",):
                if v > best[k][0]:
                    best[k] = (v, copy.deepcopy(agent.actor.state_dict()))
            print(f"seed {seed} ep {e}: validation {v:.4f} (best 8k {best['short'][0]:.4f}, 32k {best['long'][0]:.4f}) {time.time() - t0:.0f}s", flush=True)
            if e % 4000 == 0:
                torch.save({"actor_now": agent.actor.state_dict(), "value_now": agent.value.state_dict(), "opt": agent.opt.state_dict(),
                            "best": best, "curve": curve, "ep": e}, part)
    torch.save({"short": best["short"][1], "long": best["long"][1], "val_short": best["short"][0], "val_long": best["long"][0],
                "curve": curve, "n": env.N, "f": env.obs_dim}, out)
    part.unlink(missing_ok=True)
    print("saved", seed, flush=True)


def report():
    from unified.marl_v2_safe import cvar
    from unified.marl_v2_shift import SCENARIOS, scaled
    from unified.paper_stats import CACHE62
    from unified.residual_plus import plain_env, run, stat
    D, F = m.build_data(days=62, cache=CACHE62)
    a = 45 * m.DAY - 1
    wins = {"week": (plain_env(D, F, a, 52 * m.DAY), 7), "holiday": (plain_env(D, F, 52 * m.DAY - 1, 61 * m.DAY), 9),
            "events": (plain_env(D, F, a, 52 * m.DAY, events=True), 28)}
    for name in ("growth_6g", "massive_iot"):
        Ds, Fs = scaled(D, F, SCENARIOS[name])
        wins[name] = (plain_env(Ds, Fs, a, 52 * m.DAY), 7)
    runs = {}
    for f in sorted(CK.glob("budget_mappo_*.pt")):
        if "partial" in f.stem:
            continue
        ck = torch.load(f, weights_only=False)
        seed = f.stem.split("_")[-1]
        for k in ("short", "long"):
            ag = PPO(ck["n"], ck["f"], np.zeros((ck["n"], ck["n"])), "mappo", 0)
            ag.actor.load_state_dict(ck[k])
            r = {"val": ck[f"val_{k}"]}
            for w, (env, n) in wins.items():
                if w == "events":
                    env.ev_rng = np.random.default_rng(777)
                    rows = [run(env, ag.policy, 1 + 36 * j, 36) for j in range(n)]
                else:
                    rows = [run(env, ag.policy, m.DAY * j + 1, m.DAY) for j in range(n)]
                r[w] = {"reward": float(np.mean([x["reward"] for x in rows])), "urllc": float(np.mean([x["urllc"] for x in rows])),
                        "per": [round(x["reward"], 4) for x in rows]}
                if w == "events":
                    r[w]["cvar90"] = cvar(np.concatenate([x["viol"] for x in rows]))
            runs.setdefault(k, {})[seed] = r
            print(k, seed, round(r["val"], 4), {w: round(v["reward"], 4) for w, v in r.items() if isinstance(v, dict)}, flush=True)
        runs.setdefault("curves", {})[seed] = ck["curve"]
    tests = ("week", "holiday", "events", "growth_6g", "massive_iot")
    summary = {k: {t: {q: stat([s[t][q] for s in runs[k].values()]) for q in ("reward", "urllc")} for t in tests}
               | {"val": stat([s["val"] for s in runs[k].values()]), "seeds": len(runs[k])} for k in ("short", "long")}
    paired = {}
    for t in tests + ("val",):
        g = [(runs["long"][s][t]["reward"] if t != "val" else runs["long"][s]["val"]) - (runs["short"][s][t]["reward"] if t != "val" else runs["short"][s]["val"])
             for s in runs["long"]]
        paired[t] = {"gain": stat(g), "seeds_positive": int(sum(x > 0 for x in g))}
    best_ep = {s: max(c, key=lambda x: x[1])[0] for s, c in runs["curves"].items()}
    out = {"episodes": [SHORT, LONG], "summary": summary, "paired_long_minus_short": paired, "best_episode": best_ep, "runs": runs}
    (REP / "budget.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {t: round(v[t]["reward"]["mean"], 4) for t in tests} for k, v in summary.items()}, indent=1))
    print(json.dumps({t: (round(v["gain"]["mean"], 4), v["seeds_positive"]) for t, v in paired.items()}))


if __name__ == "__main__":
    train(int(sys.argv[2])) if sys.argv[1] == "train" else report()
