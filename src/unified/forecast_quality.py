"""How much does forecast accuracy matter to each controller? A forecast-error sweep on the 25-cell network.

The forecast given to every controller is replaced by  F_a(t) = d(t+1) + a * (F_tgnn(t) - d(t+1)),  i.e. the TGNN's own
error pattern scaled by a in {0, 0.25, 0.5, 1, 1.5, 2} (a = 0 is perfect foresight, a = 1 the real forecast). The
controllers are the default expert rule with the forecast, the forecast-driven MPC (tuned parameters from
mpc_baseline.json), and the trained IPPO and MAPPO actors (ten seeds each), whose observation includes the forecast.
A controller that uses the forecast should lose reward as a grows; one whose reward is flat ignores it.

Run: python src/unified/forecast_quality.py -> reports/unified/forecast_quality.json   (after mpc_baseline.py)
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
from unified.env import headroom, run_policy  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402
from unified.mpc_baseline import mpc_policy  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
DAY = m.DAY
ALPHAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


def main():
    torch.set_num_threads(4)
    t0 = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    mpc = json.loads((ROOT / "reports" / "unified" / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    truth_next = np.concatenate([D[1:], D[-1:]], axis=0)   # d(t+1) aligned with the forecast made at t
    out = {"alphas": list(ALPHAS), "mpc_params": mpc, "windows": {}}
    probe = m.make_env(D, F, 0, 10 * DAY)
    learners = []
    for mode in ("ippo", "mappo"):
        for f in sorted((f for f in CK.glob(f"marl_v2_ppo_{mode}_*.pt") if "simu5g" not in f.stem), key=lambda p: int(p.stem.split("_")[-1])):
            ck = torch.load(f, weights_only=False)
            a = PPO(ck["n"], ck["f"], probe.nbr_matrix, mode, 0)
            a.actor.load_state_dict(ck["actor"]); learners.append((mode, a))
    for wname in WINDOWS:
        res = {}
        for alpha in ALPHAS:
            Fa = (truth_next + alpha * (F - truth_next)).astype(np.float32)
            Fa = np.maximum(Fa, 0)
            env, base, days = window_env(D, Fa, wname)
            err = Fa[base:base + days * DAY] - truth_next[base:base + days * DAY]
            row = {"forecast_rmse_mbps": np.sqrt((err ** 2).mean(axis=(0, 1))).round(4).tolist()}
            envmod.HEADROOM_UTILISATION = (0.65, 0.5, 0.65)
            row["expert_forecast"] = round(float(np.mean([run_policy(env, lambda e, o: headroom(e, o, "forecast"), DAY * k + 1, DAY)["mean_reward"] for k in range(days)])), 4)
            row["mpc_forecast"] = round(float(np.mean([run_policy(env, mpc_policy("forecast", mpc), DAY * k + 1, DAY)["mean_reward"] for k in range(days)])), 4)
            for mode in ("ippo", "mappo"):
                vals = [float(np.mean([run_policy(env, a.policy, DAY * k + 1, DAY)["mean_reward"] for k in range(days)])) for md, a in learners if md == mode]
                row[mode] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4), "n": len(vals)}
            res[str(alpha)] = row
            print(wname, alpha, row, flush=True)
        out["windows"][wname] = res
    out["seconds"] = round(time.time() - t0)
    (ROOT / "reports" / "unified" / "forecast_quality.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote forecast_quality.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
