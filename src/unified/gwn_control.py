"""Does a better forecaster help the controllers? The 25-cell controllers driven by Graph WaveNet instead of the TGNN.

forecast_seeds.py found that Graph WaveNet (three-seed ensemble here) forecasts the city more accurately than the
TGNN that every controller was built around. This script replaces the forecast, and only the forecast, on the
25-cell network over both test windows and re-scores:

  rule_fc       expert headroom rule on the forecast (default targets)
  rule_tuned    the rule with targets 0.4/0.4 tuned on the training days
  mpc           the forecast-driven MPC with the margins tuned on the training days (for the TGNN)
  ippo, mappo   all ten seeds of each, with the forecast in their observation (trained with the TGNN forecast)

Each controller is run with the TGNN forecast and with the Graph WaveNet forecast on the same days, so the
comparison is paired. The forecast accuracy of both on the 25 cells is reported alongside.

Run: python src/unified/gwn_control.py  ->  reports/unified/gwn_control.json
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
from unified import forecast_ablation as fa  # noqa: E402
from unified import forecast_city_v2 as v2  # noqa: E402
from unified import forecast_seeds as fs  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified.data import GRID, block_cells  # noqa: E402
from unified.env import headroom, run_policy  # noqa: E402
from unified.marl_v2_gate import TUNED  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402
from unified.mpc_baseline import mpc_policy  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
DAY = m.DAY
ORIGIN = (34, 34)  # 32x32 patch around the 25 central cells
DEFAULT_UTIL = (0.65, 0.5, 0.65)


def gwn_block_forecast(D25):
    """Graph WaveNet (mean of seeds 0-2) one-step forecasts for the 25 cells, for every t in the test windows."""
    torch.set_num_threads(6); torch.set_flush_denormal(True)
    grid, scale = fa.setup()
    cs, _ = fa.stats(grid, scale)
    a0, a1 = WINDOWS["week"][0], WINDOWS["holiday"][1]
    t0 = a0 * DAY - DAY - 20
    D = v2.load_range(grid, scale, t0, a1 * DAY + 2)
    cells = fs.idx(*ORIGIN)
    ids = [c - 1 for c in block_cells(5)]
    pos = np.array([list(cells).index(c) for c in ids])
    assert np.allclose(D[a0 * DAY - t0:a0 * DAY - t0 + 10][:, ids], D25[a0 * DAY:a0 * DAY + 10], rtol=1e-4, atol=1e-3), "25-cell cache differs from the grid"
    A = fs.grid_adjacency()
    ts = np.arange(a0 * DAY - 1, a1 * DAY)
    out = np.zeros((len(ts), 25, 3), np.float32)
    models = []
    for s in range(3):
        ck = torch.load(CK / f"gwn_city_seed{s}.pt", weights_only=False)
        g = fs.GWN(); g.load_state_dict(ck["state"]); g.eval(); models.append(g)
    with torch.no_grad():
        for i in range(0, len(ts), 16):
            x = fs.gwn_windows(D, ts[i:i + 16], cells, cs, t0)
            p = np.mean([g(x, cells, A)[:, :, 0].numpy() for g in models], axis=0)     # [B, 1024, 3], h = 1
            out[i:i + 16] = p[:, pos] * cs[ids]
    return ts, out


def rule(source, util):
    def policy(env, obs):
        envmod.HEADROOM_UTILISATION = util
        try:
            return headroom(env, obs, source)
        finally:
            envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
    return policy


def learners(env):
    out = []
    for mode in ("ippo", "mappo"):
        files = [f for f in CK.glob(f"marl_v2_ppo_{mode}_*.pt") if "simu5g" not in f.stem]
        for f in sorted(files, key=lambda p: int(p.stem.split("_")[-1])):
            ck = torch.load(f, weights_only=False)
            a = PPO(ck["n"], ck["f"], env.nbr_matrix, mode, int(f.stem.split("_")[-1]))
            a.actor.load_state_dict(ck["actor"])
            out.append((mode, a.policy))
    return out


def main():
    t_start = time.time()
    D, F = m.build_data(days=62, cache=CACHE62)
    ts, G = gwn_block_forecast(D)
    Fg = F.copy(); Fg[ts] = G
    print(f"Graph WaveNet forecasts: {time.time() - t_start:.0f}s", flush=True)
    mpc = json.loads((ROOT / "reports" / "unified" / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    out = {"forecaster": "Graph WaveNet, mean of seeds 0-2", "windows": {}}
    for name, (d0, d1) in WINDOWS.items():
        tt = np.arange(d0 * DAY, d1 * DAY - 1)
        mse = lambda P: ((P[tt] - D[tt + 1]) ** 2).mean(axis=(0, 1))
        pers = ((D[tt] - D[tt + 1]) ** 2).mean(axis=(0, 1))
        acc = {"tgnn": (1 - mse(F) / pers).round(4).tolist(), "gwn": (1 - mse(Fg) / pers).round(4).tolist()}
        res = {"forecast_mse_reduction_vs_persistence_25cells": acc}
        for fname, FF in (("tgnn", F), ("gwn", Fg)):
            env, base, days = window_env(D, FF, name)
            ctrls = [("rule_fc", rule("forecast", DEFAULT_UTIL)), ("rule_tuned", rule("forecast", TUNED)), ("mpc", mpc_policy("forecast", mpc))]
            for cname, pol in ctrls:
                res.setdefault(cname, {})[fname] = [round(run_policy(env, pol, DAY * k + 1, DAY)["mean_reward"], 4) for k in range(days)]
            for mode, pol in learners(env):
                res.setdefault(mode, {}).setdefault(fname, []).append(
                    [round(run_policy(env, pol, DAY * k + 1, DAY)["mean_reward"], 4) for k in range(days)])
        summ = {}
        for c in ("rule_fc", "rule_tuned", "mpc"):
            a, b = np.array(res[c]["tgnn"]), np.array(res[c]["gwn"])
            summ[c] = {"tgnn": round(float(a.mean()), 4), "gwn": round(float(b.mean()), 4), "gain": round(float((b - a).mean()), 4),
                       "days_positive": int((b > a).sum()), "days": len(a)}
        for c in ("ippo", "mappo"):
            a, b = np.array(res[c]["tgnn"]).mean(axis=1), np.array(res[c]["gwn"]).mean(axis=1)    # per seed
            summ[c] = {"tgnn": round(float(a.mean()), 4), "gwn": round(float(b.mean()), 4), "gain": round(float((b - a).mean()), 4),
                       "gain_sd": round(float((b - a).std(ddof=1)), 4), "seeds_positive": int((b > a).sum()), "seeds": len(a)}
        res["summary"] = summ
        out["windows"][name] = res
        print(name, acc, json.dumps(summ), flush=True)
    out["seconds"] = round(time.time() - t_start)
    (ROOT / "reports" / "unified" / "gwn_control.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote gwn_control.json", out["seconds"], "s")


if __name__ == "__main__":
    main()
