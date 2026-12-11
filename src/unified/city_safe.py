"""Zero-shot city-scale control by the residual, constrained and capacity-aware actors (marl_v2_safe.py, marl_v2_events.py).

The same protocol as city_control.py: every actor was trained on 25 central cells and runs unchanged on all 10,000
cells, with load-coupled interference, on the 16 test days (held-out week and holiday window). The tuned rule and
the ten original MAPPO seeds are re-run here as a check that the results match city_control.json; the MPC (about
two hours on the city) is taken from city_control.json.

Run: python src/unified/city_safe.py  ->  reports/unified/city_safe.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified.city_control import DAY, D0, D1, TUNED, WIN, build_env, learners, regions, rule, run_day  # noqa: E402
from unified.marl_v2_events import load as ev_load  # noqa: E402
from unified.marl_v2_safe import load as safe_load  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
FAMS = {"cap_events": "capmappo", "res": "resmappo", "res_ev": "resevmappo", "lag_ev": "lagmappo", "res_lag_ev": "reslagmappo"}


def main():
    torch.set_num_threads(8)
    torch.set_flush_denormal(True)
    t_start = time.time()
    env = build_env()
    z = np.zeros((25, 25))                               # the critic is unused at test time
    ctrls = [("rule_tuned", rule("forecast", TUNED))] + [(n, p) for n, p, _ in learners(env) if n.startswith("mappo_")]
    for f in sorted(CK.glob("marl_v2_events_cap_events_*.pt")):
        ctrls.append((f"capmappo_s{f.stem.split('_')[-1]}", ev_load(f, z)[0]))
    for f in sorted(CK.glob("marl_v2_safe_*.pt")):
        var, sd = f.stem.replace("marl_v2_safe_", "").rsplit("_", 1)
        ctrls.append((f"{FAMS[var]}_s{sd}", safe_load(f, z)[0]))
    regs = regions()
    res = {}
    for name, pol in ctrls:
        a = time.time()
        per = {r: {"reward": [], "urllc": []} for r in regs}
        for d in range(D0, D1):
            R, OK = run_day(env, pol, (d - D0) * DAY + 1)
            for r, m in regs.items():
                per[r]["reward"].append(round(float(R[:, m].mean()), 5))
                per[r]["urllc"].append(round(float(OK[:, m, 1].mean()), 5))
        res[name] = per
        print(name, {r: round(float(np.mean(per[r]["reward"])), 4) for r in regs}, f"({time.time() - a:.0f}s)", flush=True)

    ref = json.loads((REP / "city_control.json").read_text(encoding="utf-8"))
    summary = {}
    for wn, (a, b) in WIN.items():
        sl = slice(a - D0, b - D0)
        s = {}
        for r in regs:
            mean = lambda n, k: float(np.mean(res[n][r][k][sl]))
            row = {"rule_tuned": {"reward": round(mean("rule_tuned", "reward"), 4), "urllc": round(mean("rule_tuned", "urllc"), 4)},
                   "mpc_ref": {"reward": ref["summary"][wn][r]["mpc"],
                               "urllc": round(float(np.mean([x[1] for x in ref["controllers"]["mpc"]["per_day"][r]["sla"][sl]])), 4)}}
            for fam in ("mappo",) + tuple(FAMS.values()):
                names = [n for n in res if n.startswith(fam + "_s")]
                if not names:
                    continue
                rw = np.array([mean(n, "reward") for n in names]); ur = np.array([mean(n, "urllc") for n in names])
                row[fam] = {"reward": round(float(rw.mean()), 4), "reward_sd": round(float(rw.std(ddof=1)), 4),
                            "urllc": round(float(ur.mean()), 4), "seeds": len(names),
                            "min": round(float(rw.min()), 4), "max": round(float(rw.max()), 4)}
                if fam != "mappo":
                    # paired by day against the mean of the original MAPPO seeds
                    base = np.mean([res[n][r]["reward"][sl] for n in res if n.startswith("mappo_s")], axis=0)
                    g = [float(np.mean(np.array(res[n][r]["reward"][sl]) - base)) for n in names]
                    row[fam]["gain_over_mappo"] = round(float(np.mean(g)), 4)
                    row[fam]["seeds_above_mappo"] = int(sum(x > 0 for x in g))
                    row[fam]["gain_over_mpc"] = round(float(rw.mean() - ref["summary"][wn][r]["mpc"]), 4)
            s[r] = row
        summary[wn] = s
    check = {wn: {"rule_tuned": [summary[wn]["city_10000"]["rule_tuned"]["reward"], ref["summary"][wn]["city_10000"]["rule_tuned"]],
                  "mappo": [summary[wn]["city_10000"]["mappo"]["reward"], ref["summary"][wn]["city_10000"]["mappo"]["mean"]]} for wn in WIN}
    out = {"days": [D0, D1], "summary": summary, "check_against_city_control": check, "controllers": res,
           "seconds": round(time.time() - t_start)}
    (REP / "city_safe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(check), "\nwrote city_safe.json", out["seconds"], "s", flush=True)



if __name__ == "__main__":
    main()
