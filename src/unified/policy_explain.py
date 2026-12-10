"""What does the learned slicing policy look at?

The shared IPPO/MAPPO actor maps a 17-feature cell observation to four shares (eMBB, URLLC, mMTC, idle).
Two complementary measures over all ten seeds of each family, on the held-out week (25 cells):

  occlusion     at run time, one feature group is replaced by its mean over the validation days (the policy
                still acts in the loop, so the effects compound); the reward lost is that group's importance.
                Two forecast counterfactuals are added: the forecast replaced by current demand (persistence)
                and by the true next demand (perfect foresight).
  sensitivity   the mean absolute gradient of each output share with respect to each input, times the input's
                standard deviation over the visited states, summed within each group: a local, per-output map.

Groups: current demand (3), previous action (4), previous SLA outcome (3), own load, neighbour load,
time of day (2), forecast (3).

Run: python src/unified/policy_explain.py  ->  reports/unified/policy_explain.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified.env import run_policy  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
DAY = m.DAY
GROUPS = {"demand": [0, 1, 2], "prev_action": [3, 4, 5, 6], "prev_sla": [7, 8, 9], "own_load": [10],
          "nbr_load": [11], "time": [12, 13], "forecast": [14, 15, 16]}
OUTPUTS = ["eMBB", "URLLC", "mMTC", "idle"]


def collect(env, policy, days):
    """Observations visited by `policy` over `days` whole days of env (starting at index 1)."""
    obs_all = []
    for d in range(days):
        obs = env.reset(start=DAY * d + 1)
        env.t_end = min(DAY * d + 1 + DAY, env.T - 1)
        done = False
        while not done:
            obs_all.append(obs)
            obs, _, _, done, _ = env.step(policy(env, obs))
    return np.concatenate(obs_all)


def week(env, policy, k=7):
    return np.array([run_policy(env, policy, DAY * i + 1, DAY)["mean_reward"] for i in range(k)])


def main():
    torch.set_num_threads(4)
    D, F = m.build_data()
    test = m.make_env(D, F, m.TEST_DAYS[0] * DAY - 1, m.TEST_DAYS[1] * DAY)
    val = m.make_env(D, F, 41 * DAY - 1, 45 * DAY)
    C = test.cfg.capacity_mbps
    out = {"groups": GROUPS, "outputs": OUTPUTS, "seeds": {}}
    for f in sorted((p for p in CK.glob("marl_v2_ppo_*.pt") if "simu5g" not in p.stem), key=lambda p: (p.stem.split("_")[-2], int(p.stem.split("_")[-1]))):
        if "simu5g" in f.stem:
            continue
        mode, seed = f.stem.replace("marl_v2_ppo_", "").split("_")
        ck = torch.load(f, weights_only=False)
        a = PPO(ck["n"], ck["f"], test.nbr_matrix, mode, int(seed))
        a.actor.load_state_dict(ck["actor"])
        mean = collect(val, a.policy, 4).mean(axis=0)
        base = week(test, a.policy)
        row = {"base": float(base.mean()), "occlusion": {}}

        def occluded(idx):
            def pol(env, obs):
                o = obs.copy(); o[:, idx] = mean[idx]
                return a.policy(env, o)
            return pol
        for g, idx in GROUPS.items():
            row["occlusion"][g] = float(base.mean() - week(test, occluded(idx)).mean())

        def fc_swap(kind):
            def pol(env, obs):
                o = obs.copy()
                o[:, 14:17] = env.demand[env.t] / C if kind == "persistence" else env.demand[env.t + 1] / C
                return a.policy(env, o)
            return pol
        row["forecast_as_persistence"] = float(base.mean() - week(test, fc_swap("persistence")).mean())
        row["forecast_as_oracle"] = float(base.mean() - week(test, fc_swap("oracle")).mean())

        X = torch.from_numpy(collect(test, a.policy, 7))
        sd = X.std(dim=0)
        X.requires_grad_(True)
        probs = torch.softmax(a.actor.mean(X), dim=-1)
        sens = np.zeros((len(GROUPS), 4))
        for j in range(4):
            g, = torch.autograd.grad(probs[:, j].sum(), X, retain_graph=True)
            per_feat = (g.abs().mean(dim=0) * sd).detach().numpy()
            sens[:, j] = [per_feat[idx].sum() for idx in GROUPS.values()]
        row["sensitivity"] = sens.round(5).tolist()
        out["seeds"][f"{mode}_s{seed}"] = row
        print(mode, seed, round(row["base"], 4), {k: round(v, 4) for k, v in row["occlusion"].items()},
              "persist", round(row["forecast_as_persistence"], 4), "oracle", round(row["forecast_as_oracle"], 4), flush=True)

    summ = {}
    for fam in ("ippo", "mappo"):
        rows = [r for k, r in out["seeds"].items() if k.startswith(fam)]
        summ[fam] = {
            "occlusion": {g: {"mean": float(np.mean([r["occlusion"][g] for r in rows])), "sd": float(np.std([r["occlusion"][g] for r in rows], ddof=1))} for g in GROUPS},
            "forecast_as_persistence": {"mean": float(np.mean([r["forecast_as_persistence"] for r in rows])), "sd": float(np.std([r["forecast_as_persistence"] for r in rows], ddof=1))},
            "forecast_as_oracle": {"mean": float(np.mean([r["forecast_as_oracle"] for r in rows])), "sd": float(np.std([r["forecast_as_oracle"] for r in rows], ddof=1))},
            "sensitivity": np.mean([r["sensitivity"] for r in rows], axis=0).round(5).tolist(),
            "seeds": len(rows)}
    out["summary"] = summ
    (REP / "policy_explain.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote policy_explain.json")


if __name__ == "__main__":
    main()
