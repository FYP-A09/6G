"""What the code audit of December 2026 found, measured: how much each known imperfection of the evaluation moves the results.

  clock      in the test windows the environment's time-of-day input runs one interval (10 min) late against training
  outage     in the random-event window the forecast knows an outage one interval before it starts (every other event is seen late)
  insample   the learners are trained on forecasts of days the forecaster was fitted on, which are better than on the test days
  surface    share of decisions scored with a filled cell of the packet-level table, or below its lowest simulated load
  clusters   the 32 test blocks touch each other: the main comparisons again with the eight 10x10-cell squares they form as the unit
  gate       until this audit the twin gate knew a fault's capacity one interval early: its scores before and after the correction

Run: python src/unified/audit_checks.py [part ...]   ->  reports/unified/audit_checks.json (parts are merged into the file)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified import packet_surface as ps  # noqa: E402

DAY, REP, OUT = m.DAY, ps.REP, ps.REP / "audit_checks.json"
BEFORE = "b01bd81"                                       # the last commit with the gate that knew the next interval's capacity


def clock():
    from unified import env as E
    from unified.paper_stats import CACHE62, controllers, window_env
    D, F = m.build_data(days=62, cache=CACHE62)
    old, out = E.UnifiedSlicingEnv._obs, {}

    def aligned(self):
        o, k = old(self), ((self.t - 1) % DAY) / DAY      # the windows start one interval before midnight
        o[:, 12], o[:, 13] = np.sin(2 * np.pi * k), np.cos(2 * np.pi * k)
        return o
    for w in ("week", "holiday"):
        env, _, n = window_env(D, F, w)
        for name, obs in (("as_run", old), ("aligned", aligned)):
            E.UnifiedSlicingEnv._obs, res = obs, {}
            try:
                for fam, _, pol, _ in controllers(env):
                    res.setdefault(fam, []).append(np.mean([E.run_policy(env, pol, DAY * k + 1, DAY)["mean_reward"] for k in range(n)]))
            finally:
                E.UnifiedSlicingEnv._obs = old
            out.setdefault(w, {})[name] = {f: round(float(np.mean(x)), 5) for f, x in res.items()}
        out[w]["largest_change"] = round(max(abs(out[w]["aligned"][f] - out[w]["as_run"][f]) for f in out[w]["as_run"]), 5)
    return out


def insample():
    from unified.paper_stats import CACHE62
    D, F = m.build_data(days=62, cache=CACHE62)

    def better(days):
        t = np.concatenate([np.arange(d * DAY - 1, (d + 1) * DAY - 1) for d in days])
        return (1 - ((F[t] - D[t + 1]) ** 2).mean((0, 1)) / ((D[t] - D[t + 1]) ** 2).mean((0, 1))).round(4).tolist()
    return {"training_days": better([d for d in range(1, 41) if d not in (5, 6)]), "validation": better(range(41, 45)), "week": better(range(45, 52)), "holiday": better(range(52, 61))}


def outage():
    """The event window with the outage's forecast as published (known one interval ahead) and seen late like the other events."""
    import torch
    from unified import combined, smpc
    from unified import smpc_distill as sd
    from unified.marl_v2_events import EventEnv
    from unified.marl_v2_safe import load as safe_load
    from unified.residual_plus import MPC_P, _ppo, mpc_policy, plain_env, run, tuned_rule
    torch.set_num_threads(1)
    D, F, pl, p = sd.setup()
    a, z, CK = 45 * DAY - 1, np.zeros((25, 25)), ps.CK
    pols = {"rule_tuned": [tuned_rule], "mpc": [mpc_policy("forecast", MPC_P)], "smpc": [smpc.smpc_policy(pl, p, a)],
            "mappo": [_ppo(CK / f"marl_v2_ppo_mappo_{s}.pt", z) for s in range(10)], "res": [safe_load(CK / f"marl_v2_safe_res_{s}.pt", z)[0] for s in range(10)],
            "combined": [combined.wrap(*combined.load(CK / f"combined_one_{s}.pt")[:2], pl.mu, a) for s in range(10)]}
    draw, out = EventEnv._draw_event, {}

    def late(self):
        draw(self)
        kind, cells, w0, _ = self.last_event
        if kind == "outage":
            self.forecast[w0 - 1] = self.base_forecast[w0 - 1]
    for name, fn in (("published", draw), ("seen_late", late)):
        EventEnv._draw_event = fn
        try:
            env = plain_env(D, F, a, 52 * DAY, events=True)
            for f, ps_ in pols.items():
                r = []
                for pol in ps_:
                    env.ev_rng = np.random.default_rng(777)
                    r.append(np.mean([run(env, pol, 1 + 36 * k, 36)["reward"] for k in range(28)]))
                out.setdefault(f, {})[name] = round(float(np.mean(r)), 5)
        finally:
            EventEnv._draw_event = draw
    d = {f: x["seen_late"] - x["published"] for f, x in out.items()}
    order = lambda n: sorted(out, key=lambda f: -out[f][n])
    return {"reward": out, "largest_change": round(max(map(abs, d.values())), 5), "same_order": order("published") == order("seen_late")}


def surface():
    from unified import other_networks as on
    from unified import surface_check as sc
    on._init("base")
    s, out = json.loads(ps.SURFACE.read_text(encoding="utf-8")), {}
    rb, rh = np.array(s["rbs"]), np.array(s["rhos"])
    for name in ("smpc", "mappo"):
        x = sc.decisions(name)
        for c, cl in enumerate(ps.CLASSES):
            miss = np.array([[v is None for v in r] for r in s["classes"][cl]["p95_ms"]])
            n, r = x[:, :, c, 0].ravel(), x[:, :, c, 1].ravel()
            k = (n > 0) & (r > 0)
            n, r0 = n[k], r[k]
            r = np.clip(r0, rh[0], rh[-1])
            i, j = (np.clip(np.searchsorted(g, v, side="right") - 1, 0, len(g) - 2) for g, v in ((rb, n), (rh, r)))
            u, w = n > rb[i], r > rh[j]
            f = miss[i, j] | (u & miss[i + 1, j]) | (w & miss[i, j + 1]) | (u & w & miss[i + 1, j + 1])
            out.setdefault(name, {})[cl] = {"filled": round(float(f.mean()), 4), "below_lowest_load": round(float((r0 < rh[0]).mean()), 4)}
    out["largest_filled"] = max(v["filled"] for q in ("smpc", "mappo") for v in out[q].values())
    return out


def clusters():
    """Wilcoxon tests of the main packet-level comparisons with neighbouring blocks merged into 10x10-cell squares."""
    from scipy import stats
    side = 30
    corner = ps.tiles()[:, 0]                              # first cell of each block, in the 30x30 area
    group = corner // side // 10 * 3 + corner % side // 10
    L = lambda f: json.loads((REP / f).read_text(encoding="utf-8"))
    tab, out = {}, {"units": len(set(group.tolist())), "smallest_possible_p": round(2 * 0.5 ** len(set(group.tolist())), 5), "tests": {}}
    for w in ("week", "holiday"):
        t = L("packet_centre.json")["per_tile"]["packet"][w]
        for a, b in (("mappo", "smpc"), ("mappo", "mpc"), ("smpc_informed", "smpc"), ("mappo", "rule_retuned"), ("mappo_ft", "mappo"), ("mappo", "smpc_informed")):
            tab[f"base|{w}|{a}-{b}"] = np.array(t[a]) - np.array(t[b])
        for net in ("base", "burst", "slot", "maxci"):
            t = L(f"other_networks_{net}.json")["per_block"][w]
            tab[f"{net}|{w}|act:24-smpc"] = np.array(t["act:24"]) - np.array(t["smpc"])
            if net != "base":
                tab[f"{net}|{w}|mappo-smpc"] = np.array(t["mappo"]) - np.array(t["smpc"])
            t = L("self_correcting.json")["stay"][net][w]["per_block"]
            tab[f"{net}|{w}|careful-smpc"] = np.array(t["careful"]) - np.array(t["smpc"])
    D2 = (np.abs(corner // side - (corner // side)[:, None]) + np.abs(corner % side - (corner % side)[:, None])) == 5
    for k, g in tab.items():
        x = np.array([g[group == q].mean() for q in sorted(set(group.tolist()))])
        e = g - g.mean()
        out["tests"][k] = {"mean": round(float(g.mean()), 5), "blocks_p": float(stats.wilcoxon(g).pvalue), "squares_p": round(float(stats.wilcoxon(x).pvalue), 5),
                           "squares_same_sign": int((np.sign(x) == np.sign(g.mean())).sum()), "neighbour_correlation": round(float((D2 * np.outer(e, e)).sum() / D2.sum() / (e ** 2).mean()), 3)}
    s = [k for k, v in out["tests"].items() if v["blocks_p"] < 0.05]
    out["significant_by_block"] = len(s)
    out["still_significant"] = sum(out["tests"][k]["squares_p"] < 0.05 for k in s)
    out["lost"] = [k for k in s if out["tests"][k]["squares_p"] >= 0.05]
    return out


def gate():
    old = lambda f: json.loads(subprocess.run(["git", "show", f"{BEFORE}:reports/unified/{f}"], capture_output=True, check=True, cwd=ps.ROOT).stdout)
    new = lambda f: json.loads((REP / f).read_text(encoding="utf-8"))
    out = {}
    for fam in ("mappo_gate", "one_gate", "mappo_gate_informed"):
        out[f"packet events, {fam}"] = [q("packet_control.json")["summary"][fam]["events"]["reward"] for q in (old, new)]
    out["25 cells events, onegate"] = [round(q("combined.json")["summary"]["onegate"]["events"]["reward"]["mean"], 5) for q in (old, new)]
    for f, fam in (("whatif.json", "mappogate"), ("whatif_combined.json", "onegate")):
        a, b = old(f)["results"], new(f)["results"]
        for ev in a:
            for v in a[ev]:
                out[f"rehearsal {ev} {v}, {fam}"] = [round(q[ev][v]["summary"][fam]["reward"]["mean"], 5) for q in (a, b)]
    return {"before_after": out, "largest_change": round(max(abs(a - b) for a, b in out.values()), 5)}


PARTS = {"clock": clock, "insample": insample, "outage": outage, "surface": surface, "clusters": clusters, "gate": gate}


def main(names):
    for n in names or PARTS:
        r = PARTS[n]()
        out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        out[n] = r
        OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(n, json.dumps(r)[:3000], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
