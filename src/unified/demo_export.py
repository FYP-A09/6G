"""Export the data behind the interactive digital-twin demo (demo/index.html).

Two views, both on real Milan traffic:

  city     all 10,000 cells, hourly frames of two test days: real per-slice demand and the city TGNN's
           10-minute-ahead forecast; plus the city-wide totals (real vs forecast) every 30 minutes over
           the held-out week and the holiday window
  control  the 25-cell slicing network replayed step by step (144 decisions per day) under seven
           controllers: equal split, the expert headroom rule on current demand and on the TGNN forecast,
           the forecast-driven MPC, MAPPO (best validation seed), MAPPO behind the digital-twin gate,
           and the MPC with the true next demand (perfect foresight)

Everything is quantised and gzip-compressed into demo/twin_data.js (window.TWIN), which index.html
loads with a plain <script> tag, so the demo opens from the file system without a server.

Run: python src/unified/demo_export.py
"""
from __future__ import annotations

import base64
import datetime as dt
import gzip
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
from unified import marl_v2 as m  # noqa: E402
from unified.data import GRID, block_cells  # noqa: E402
from unified.env import equal_split, headroom  # noqa: E402
from unified.marl_v2_gate import TUNED, predicted_reward  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402
from unified.mpc_baseline import mpc_policy  # noqa: E402
from unified.paper_stats import CACHE62, WINDOWS, window_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
OUT = ROOT / "demo"
DAY = m.DAY
START = dt.date(2013, 11, 1)
DEMO_DAYS = {"weekday": ("week", 47), "christmas": ("holiday", 54)}   # Wed 18 Dec and Wed 25 Dec 2013
DEFAULT_UTIL = (0.65, 0.5, 0.65)


def blob(a: np.ndarray) -> dict:
    return {"dtype": str(a.dtype), "shape": list(a.shape), "b64": base64.b64encode(gzip.compress(a.tobytes(), 9)).decode()}


def q8(x, scale):
    return np.clip(np.rint(np.asarray(x) * scale), 0, 255).astype(np.uint8)


def q16(x, scale):
    return np.clip(np.rint(np.asarray(x) * scale), 0, 65535).astype(np.uint16)


def best_mappo(env):
    best = None
    for f in CK.glob("marl_v2_ppo_mappo_*.pt"):
        if "simu5g" in f.stem:
            continue
        ck = torch.load(f, weights_only=False)
        if best is None or ck["val"] > best[0]:
            best = (ck["val"], f, ck)
    val, f, ck = best
    a = PPO(ck["n"], ck["f"], env.nbr_matrix, "mappo", int(f.stem.split("_")[-1]))
    a.actor.load_state_dict(ck["actor"])
    return a.policy, f.stem, round(float(val), 4)


def rollout(env, policy, start, gated=False):
    """One day; returns per-step arrays for the 25 cells."""
    obs = env.reset(start=start)
    env.t_end = min(start + DAY, env.T - 1)
    rec = {k: [] for k in ("action", "sla", "reward", "lat", "cap", "approved", "util")}
    done = False
    while not done:
        act = policy(env, obs)
        ok = np.ones(env.N, bool)
        if gated:
            envmod.HEADROOM_UTILISATION = TUNED
            fb = headroom(env, None, "forecast")
            envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
            dem = env.forecast[env.t].astype(float)
            ok = predicted_reward(env, act, dem) >= predicted_reward(env, fb, dem)
            act = np.where(ok[:, None], act, fb)
        act = np.clip(np.asarray(act, float), 0, None)
        act = act / np.maximum(act.sum(axis=1, keepdims=True), 1e-9)
        obs, r, _, done, info = env.step(act)
        rec["action"].append(act); rec["sla"].append(info["sla_ok"]); rec["reward"].append(r)
        rec["lat"].append(info["latency_p95_ms"]); rec["cap"].append(info["capacity_mbps"])
        rec["approved"].append(ok); rec["util"].append(info["utilisation"])
    return {k: np.array(v) for k, v in rec.items()}


def control_view():
    D, F = m.build_data(days=62, cache=CACHE62)
    mpc = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]
    out = {"cells": [], "controllers": [], "days": {}}
    ids = block_cells(5)
    out["cells"] = [[(c - 1) // GRID, (c - 1) % GRID] for c in ids]
    envmod.HEADROOM_UTILISATION = DEFAULT_UTIL
    for key, (wname, day) in DEMO_DAYS.items():
        env, base, _ = window_env(D, F, wname)
        mappo, stem, val = best_mappo(env)
        ctrls = [
            ("equal", "Equal split", equal_split, False),
            ("rule_now", "Expert rule (current demand)", lambda e, o: headroom(e, o, "current"), False),
            ("rule_fc", "Expert rule + TGNN forecast", lambda e, o: headroom(e, o, "forecast"), False),
            ("mpc", "MPC + TGNN forecast", mpc_policy("forecast", mpc["forecast"]["params"]), False),
            ("mappo", "MAPPO (learned, 10-seed best)", mappo, False),
            ("mappo_gate", "MAPPO + digital-twin gate", mappo, True),
            ("oracle", "Perfect foresight (MPC bound)", mpc_policy("oracle", mpc["oracle"]["params"]), False),
        ]
        out["controllers"] = [{"id": c[0], "name": c[1]} for c in ctrls]
        out["mappo_checkpoint"] = {"file": stem, "val_reward": val}
        start = (day - WINDOWS[wname][0]) * DAY + 1
        dd = {"date": str(START + dt.timedelta(day)), "label": key,
              "demand": blob(q16(env.demand[start + 1:start + 1 + DAY], 100)),       # Mbps x100, demand served at each step
              "forecast": blob(q16(env.forecast[start:start + DAY], 100)),
              "runs": {}}
        for cid, name, pol, gated in ctrls:
            r = rollout(env, pol, start, gated)
            sla_bits = (r["sla"][..., 0] * 1 + r["sla"][..., 1] * 2 + r["sla"][..., 2] * 4 + (~r["approved"]) * 8).astype(np.uint8)
            dd["runs"][cid] = {"mean_reward": round(float(r["reward"].mean()), 4),
                               "sla_ok": [round(float(x), 4) for x in r["sla"].mean(axis=(0, 1))],
                               "approval": round(float(r["approved"].mean()), 4),
                               "action": blob(q8(r["action"], 250)), "flags": blob(sla_bits),
                               "reward": blob(q8(np.clip(r["reward"], 0, 1), 250)),
                               "lat": blob(q16(r["lat"], 100)), "cap": blob(q16(r["cap"], 100)),
                               "util": blob(q8(np.clip(r["util"], 0, 2.5), 100))}
            print(key, cid, dd["runs"][cid]["mean_reward"], dd["runs"][cid]["sla_ok"], flush=True)
        out["days"][key] = dd
    return out


def city_view():
    torch.set_num_threads(4)
    grid, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    model = v2.CityTGNN(); model.load_state_dict(ck["state"]); model.eval()
    cs = ck["cell_scale"]
    out = {"days": {}, "series": {}}
    p99 = None
    for key, (_, day) in DEMO_DAYS.items():
        t0 = day * DAY - DAY - 20
        D = v2.load_range(grid, scale, t0, (day + 1) * DAY + 1)
        ts = np.array([day * DAY + 6 * h + 2 for h in range(24)])           # forecast made at hh:30 for hh:40
        fc = v2.predict(model, D, t0, ts, cs)
        real = D[ts + 1 - t0]
        if p99 is None:
            p99 = np.percentile(real.reshape(-1, 3), 99.5, axis=0)
        # log scale to 0..255 per slice, relative to the 99.5th percentile of the weekday
        enc = lambda x: q8(np.log1p(np.maximum(x, 0) / p99 * 50) / np.log1p(50), 255)
        out["days"][key] = {"date": str(START + dt.timedelta(day)), "real": blob(enc(real)), "forecast": blob(enc(fc)),
                            "hours": [f"{(6 * h + 3) // 6:02d}:{((6 * h + 3) % 6) * 10:02d}" for h in range(24)]}
        print("city", key, flush=True)
    out["p99"] = [round(float(x), 3) for x in p99]
    npz = CK / "city_control_demo.npz"
    if npz.exists():                                   # zero-shot city control (city_control.py): hourly SLA misses per cell
        z = np.load(npz)
        names = {"equal": "Equal split", "rule_now": "Expert rule (current)", "rule_fc": "Expert rule + forecast",
                 "mpc": "MPC + forecast", "best_mappo": "MAPPO (zero-shot)"}
        out["control"] = {"controllers": [{"id": k, "name": v} for k, v in names.items()], "days": {}}
        for key, (_, day) in DEMO_DAYS.items():
            out["control"]["days"][key] = {k: {"miss": blob(z[f"{k}_{day}_miss"]), "reward": blob(z[f"{k}_{day}_reward"])}
                                           for k in names if f"{k}_{day}_miss" in z}
    for wname, (d0, d1) in WINDOWS.items():
        t0 = d0 * DAY - DAY - 20
        D = v2.load_range(grid, scale, t0, d1 * DAY + 1)
        ts = np.arange(d0 * DAY, d1 * DAY - 1, 3)
        fc = v2.predict(model, D, t0, ts, cs)
        out["series"][wname] = {"start": str(START + dt.timedelta(d0)), "step_min": 30,
                                "real": np.round(D[ts + 1 - t0].sum(axis=1) / 1000, 3).tolist(),       # Gbps
                                "forecast": np.round(fc.sum(axis=1) / 1000, 3).tolist(),
                                "persistence": np.round(D[ts - t0].sum(axis=1) / 1000, 3).tolist()}
        print("series", wname, flush=True)
    return out


def results_summary():
    ps = json.loads((REP / "paper_stats.json").read_text(encoding="utf-8"))
    mpc = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))
    fb = json.loads((REP / "forecast_baselines.json").read_text(encoding="utf-8"))["results"]
    rows = {}
    for w in ("week", "holiday"):
        R = ps["rules"][w]
        mean = lambda v: round(float(np.mean(v)), 4)
        rows[w] = {"Equal split": mean(R["equal_split"]["per_day"]), "Expert rule (current)": mean(R["expert_current"]["per_day"]),
                   "Expert rule + forecast": mean(R["expert_forecast"]["per_day"]), "Rich tuned rule + forecast": mean(R["rich_tuned_forecast"]["per_day"]),
                   "MPC + forecast": mean(mpc["windows"][w]["mpc_forecast"]["per_day"])}
        for fam, lab in (("maddpg_shared", "Shared MADDPG"), ("ippo", "IPPO"), ("mappo", "MAPPO")):
            rows[w][f"{lab} (10 seeds)"] = ps["controllers"][w]["summary"][fam]["reward"]["mean"]
        if (REP / "smpc.json").exists():                       # the stochastic (scenario) MPC of smpc.py
            rows[w]["Stochastic MPC + forecast"] = round(json.loads((REP / "smpc.json").read_text(encoding="utf-8"))["results"]["smpc_h1"][w]["reward"], 4)
        rows[w]["Perfect foresight (MPC bound)"] = mean(mpc["windows"][w]["mpc_oracle"]["per_day"])
    fc = {w: {h: {k: round(100 * float(np.mean(fb[w][h][k]["city_10000"]["better_than_persistence"])), 1)
                  for k in ("linear", "lightgbm", "stid", "tgnn_v2")} for h in ("h1", "h3", "h6")} for w in fb}
    city = None
    if (REP / "city_control.json").exists():
        cs = json.loads((REP / "city_control.json").read_text(encoding="utf-8"))["summary"]
        lab = {"equal": "Equal split", "rule_now": "Expert rule (current)", "rule_fc": "Expert rule + forecast", "rule_tuned": "Tuned rule + forecast",
               "mpc": "MPC + forecast", "ippo": "IPPO (10 seeds)", "mappo": "MAPPO (10 seeds)"}
        city = {w: {lab[k]: (v["mean"] if isinstance(v, dict) else v) for k, v in cs[w]["city_10000"].items() if k in lab} for w in cs}
        if (REP / "smpc_city.json").exists():
            sc = json.loads((REP / "smpc_city.json").read_text(encoding="utf-8"))["summary"]
            for w in city:
                city[w]["Stochastic MPC + forecast"] = sc[w]["city_10000"]["smpc"]
    return {"controllers": rows, "forecasting": fc, "city": city}


def whatif_view():
    """The what-if lab: affected-area reward through 18 Dec under each event, from whatif.py."""
    p, z = REP / "whatif.json", CK / "whatif_demo.npz"
    if not (p.exists() and z.exists()):
        return None
    W, Z = json.loads(p.read_text(encoding="utf-8")), np.load(z)
    lines = {"equal": "Equal split", "rule_fc": "Expert rule + forecast", "rule_tuned": "Tuned rule + forecast",
             "mpc": "MPC + forecast", "mappo_s0": "MAPPO", "mappogate_s0": "MAPPO + twin gate",
             "capmappo_s0": "Capacity-aware MAPPO", "resmappo_s0": "Residual on tuned rule", "lagmappo_s0": "URLLC-constrained MAPPO",
             "resmpc_s0": "Residual on MPC"}
    r3 = lambda a: [round(float(x), 3) for x in a]
    out = {"block": W["block"], "places": W["places"], "windows": W["windows"], "lines": lines, "scen": {}}
    for which, vs in W["results"].items():
        for v, r in vs.items():
            s = r["summary"]
            get = lambda k, f: s[k][f]["mean"] if isinstance(s[k][f], dict) else s[k][f]
            rows = [("Equal split", "equal"), ("Expert rule + forecast", "rule_fc"), ("Tuned rule + forecast", "rule_tuned"),
                    ("MPC + forecast", "mpc"), ("IPPO (10 seeds)", "ippo"), ("MAPPO (10 seeds)", "mappo"),
                    ("MAPPO + twin gate (10 seeds)", "mappogate"), ("Capacity-aware MAPPO (10 seeds)", "capmappo"),
                    ("Residual on tuned rule (10 seeds)", "resmappo"), ("URLLC-constrained MAPPO (10 seeds)", "lagmappo"),
                    ("Residual on MPC (10 seeds)", "resmpc")]
            rows = [(lab, k) for lab, k in rows if k in s]
            out["scen"].setdefault(which, {})[v] = {
                "bars": {lab: [round(get(k, "reward"), 4), round(get(k, "nominal_reward"), 4), round(get(k, "urllc_sla"), 4)] for lab, k in rows},
                "series": {k: r3(Z[f"{which}_{v}_{k}"]) for k in lines if f"{which}_{v}_{k}" in Z},
                "nominal": {k: r3(Z[f"{which}_{v}_{k}_nominal"]) for k in lines if f"{which}_{v}_{k}" in Z}}
    return out


def energy_view():
    """Energy-service trade-off (energy.json) and the city-wide estimate (energy_city.json)."""
    if not (REP / "energy.json").exists():
        return None
    en = json.loads((REP / "energy.json").read_text(encoding="utf-8"))
    pt = lambda r, lab: [round(100 * r["saving"], 2), round(r["reward"], 4), round(r["urllc_sla"], 4), lab]
    knob = {"rule_e": "u = ", "mpc_e": "beta = ", "mappo_e": "beta = "}
    out = {"curves": {c: sorted([pt(r, knob[c] + k) for k, r in v.items()]) for c, v in en["curves"].items() if v},
           "points": {k: pt(r, k) for k, r in en["points"].items()}, "city": None}
    if (REP / "energy_city.json").exists():
        ec = json.loads((REP / "energy_city.json").read_text(encoding="utf-8"))
        rows = {}
        for name, r in ec["controllers"].items():
            fam = name.rsplit("_s", 1)[0] if name.startswith("mappo") else name
            rows.setdefault(fam, []).append(r["city_10000"])
        out["city"] = {"beta": ec["beta"], "always_on_MWh_week": round(ec["always_on_MWh_week"], 1),
                       "rows": {f: {k: round(float(np.mean([x[k] for x in v])), 4) for k in v[0]} for f, v in rows.items()}}
    if (REP / "residual_plus.json").exists():                 # the residual actor on the energy rule (residual_plus.py)
        rs = json.loads((REP / "residual_plus.json").read_text(encoding="utf-8"))["summary"].get("res_e")
        if rs:
            w = rs["week"]
            out["points"]["res_e"] = [round(100 * w["saving"]["mean"], 2), round(w["reward"]["mean"], 4), round(w["urllc"]["mean"], 4), "res_e"]
    if out["city"] and (REP / "residual_plus_city.json").exists():
        rc = json.loads((REP / "residual_plus_city.json").read_text(encoding="utf-8"))["summary"]["city_10000"].get("res_e")
        if rc:
            out["city"]["rows"]["res_e"] = {"reward": round(rc["reward"]["mean"], 4), "urllc_sla": round(rc["urllc"]["mean"], 4),
                                            "saving": round(rc["saving"]["mean"], 4), "energy_MWh_week": round(rc["energy_MWh_week"]["mean"], 4)}
    return out


def main():
    t = time.time()
    data = {"generated": time.strftime("%Y-%m-%d"), "grid": GRID, "control": control_view(), "city": city_view(),
            "results": results_summary(), "whatif": whatif_view(), "energy": energy_view()}
    OUT.mkdir(exist_ok=True)
    js = "window.TWIN = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (OUT / "twin_data.js").write_text(js, encoding="utf-8")
    print("wrote demo/twin_data.js", round(len(js) / 1e6, 2), "MB", round(time.time() - t), "s")


if __name__ == "__main__":
    main()
