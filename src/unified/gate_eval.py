"""Decision quality of the digital-twin gate: false approvals, false rejections, and a conformal (calibrated) variant.

The gate (marl_v2_gate.py) approves a cell's proposed allocation if the twin's predicted reward, computed with the TGNN
forecast of the next interval's demand, is at least the predicted reward of the fallback (the tuned expert rule with
the forecast). Because the environment's reward for the next interval is a deterministic function of the true demand,
the capacity (known at decision time) and the previous allocation, the correct decision can be computed exactly
for every cell and step, which gives:

  false approval   approved, but the proposal's true reward is below the fallback's   (the harmful error)
  false rejection  rejected, but the proposal's true reward is at least the fallback's
  regret           true reward of the better of the two minus the true reward of the action taken

Variants:
  plain            approve if g_hat = r_hat(proposal) - r_hat(fallback) >= 0
  conformal a      split-conformal lower bound: approve if g_hat + q_a >= 0, where q_a is the a-quantile of the
                   residuals g - g_hat on validation days 41-44 (proposals from noisy actors), so that a false approval
                   has probability at most about a under exchangeability; a in {0.05, 0.2}

Proposers: every 25-cell shared-MADDPG checkpoint (ten seeds) with logit noise sigma in {0, 0.5, 1, 2}, and the
equal split. Windows: held-out week and holiday window. Run: python src/unified/gate_eval.py -> reports/unified/gate_eval.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified.agents import SharedMADDPG, TrainConfig  # noqa: E402
from unified.env import equal_split, headroom  # noqa: E402
from unified.marl_v2_gate import TUNED, predicted_reward  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
DAY = m.DAY
SIGMAS = (0.0, 0.5, 1.0, 2.0)
ALPHAS = (0.05, 0.2)


def fallback(env):
    envmod.HEADROOM_UTILISATION = TUNED
    fb = headroom(env, None, "forecast")
    envmod.HEADROOM_UTILISATION = (0.65, 0.5, 0.65)
    return fb


def rollout(env, propose, days, offset, q=None):
    """q None: no gate; q float: gate with lower-bound shift q (0 = plain gate). Returns per-day reward and decision stats."""
    per_day = []
    st = {"n": 0, "approved": 0, "false_approve": 0, "false_reject": 0, "should_reject": 0, "regret": 0.0}
    resid = []
    for k in range(days):
        env.reset(start=offset + DAY * k)
        env.t_end = min(offset + DAY * k + DAY, env.T - 1)
        done, rs = False, []
        while not done:
            cand = propose(env)
            act = cand
            if q is not None:
                fb = fallback(env)
                dh = env.forecast[env.t].astype(float)
                dt = env.demand[env.t + 1].astype(float)
                g_hat = predicted_reward(env, cand, dh) - predicted_reward(env, fb, dh)
                rc, rf = predicted_reward(env, cand, dt, truth=True), predicted_reward(env, fb, dt, truth=True)
                g = rc - rf
                resid.append(g - g_hat)
                ok = g_hat + (q if isinstance(q, float) else 0.0) >= 0
                act = np.where(ok[:, None], cand, fb)
                st["n"] += len(ok); st["approved"] += int(ok.sum())
                st["should_reject"] += int((g < 0).sum())
                st["false_approve"] += int((ok & (g < 0)).sum()); st["false_reject"] += int((~ok & (g >= 0)).sum())
                st["regret"] += float((np.maximum(rc, rf) - np.where(ok, rc, rf)).sum())
            _, r, _, done, _ = env.step(act)
            rs.append(r.mean())
        per_day.append(float(np.mean(rs)))
    return per_day, st, (np.concatenate(resid) if resid else None)


def summarise(st):
    if not st["n"]:
        return {}
    return {"approval_rate": round(st["approved"] / st["n"], 4),
            "false_approval_rate": round(st["false_approve"] / st["n"], 4),
            "false_approval_given_approved": round(st["false_approve"] / max(st["approved"], 1), 4),
            "false_rejection_rate": round(st["false_reject"] / st["n"], 4),
            "bad_proposal_rate": round(st["should_reject"] / st["n"], 4),
            "mean_regret": round(st["regret"] / st["n"], 5)}


def main():
    torch.set_num_threads(4)
    t0 = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    rng = np.random.default_rng(0)
    files = sorted(CK.glob("marl_v2_best_seed*.pt"), key=lambda p: int(p.stem.split("seed")[-1]))
    probe = m.make_env(D, F, 0, 10 * DAY)
    actors = []
    for f in files:
        ck = torch.load(f, weights_only=False)
        a = SharedMADDPG(ck["n"], ck["f"], probe.nbr_matrix, TrainConfig(buffer_steps=1))
        a.actor.load_state_dict(ck["actor"]); actors.append(a)

    def marl(sigma, a):
        def propose(env):
            with torch.no_grad():
                lg = a.actor(torch.from_numpy(env._obs()))
            if sigma:
                lg = lg + sigma * torch.from_numpy(rng.standard_normal(lg.shape).astype(np.float32))
            return torch.softmax(lg, dim=-1).numpy()
        return propose

    # calibration on validation days 41-44 with noisy proposals from every seed (sigma 1)
    val = m.make_env(D, F, 41 * DAY - 1, 45 * DAY)
    res = [rollout(val, marl(1.0, a), 4, 1, q=0.0)[2] for a in actors]
    res = np.concatenate(res)
    qs = {a: float(np.quantile(res, a)) for a in ALPHAS}
    print("conformal shifts", {k: round(v, 4) for k, v in qs.items()}, flush=True)
    variants = {"plain": 0.0} | {f"conformal_{a}": qs[a] for a in ALPHAS}
    out = {"fallback": "expert rule tuned on the training days, with the forecast", "conformal_shift": qs,
           "calibration": "validation days 41-44, MADDPG seeds with sigma 1", "windows": {}}
    for wname in WINDOWS:
        env, base, days = window_env(D, F, wname)
        rows = {}
        props = [(f"maddpg_sigma_{s}", [marl(s, a) for a in actors]) for s in SIGMAS] + [("equal_split", [lambda e: equal_split(e, None)])]
        for name, plist in props:
            row = {"without_gate": []}
            for v in variants:
                row[v] = {"reward": [], "stats": {"n": 0, "approved": 0, "false_approve": 0, "false_reject": 0, "should_reject": 0, "regret": 0.0}}
            for pr in plist:
                row["without_gate"].append(float(np.mean(rollout(env, pr, days, 1)[0])))
                for v, q in variants.items():
                    pdy, st, _ = rollout(env, pr, days, 1, q=q)
                    row[v]["reward"].append(float(np.mean(pdy)))
                    for k in st:
                        row[v]["stats"][k] += st[k]
            r = {"without_gate": round(float(np.mean(row["without_gate"])), 4), "runs": len(plist)}
            for v in variants:
                r[v] = {"reward": round(float(np.mean(row[v]["reward"])), 4)} | summarise(row[v]["stats"])
            rows[name] = r
            print(wname, name, r, flush=True)
        fb_env, _, _ = window_env(D, F, wname)
        rows["fallback_alone"] = round(float(np.mean(rollout(fb_env, fallback, days, 1)[0])), 4)
        out["windows"][wname] = rows
    out["seconds"] = round(time.time() - t0)
    (ROOT / "reports" / "unified" / "gate_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote gate_eval.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
