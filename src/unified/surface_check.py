"""Is the packet-level judge right where the controllers actually went?

Every packet-level score of the papers reads a table: simulated partition sizes and loads, with interpolation in between
(packet_surface.PacketQoS). A controller never lands exactly on a simulated point. Here decisions are drawn at random from those that
three controllers really made on the 32 unseen blocks, and exactly these partitions are simulated in Simu5G with seeds that
the table never saw. The table's verdict (95th-percentile delay within the target) is compared with the new simulation's.

Fixed before any of these simulations was run: 90 decisions per class, 30 from each of three controllers (stochastic MPC on the plain
twin, the same on the twin corrected with 24 points, MAPPO), day 47, original network, three new seeds each. The delay of a decision is
the geometric mean over seeds, as in the table. The table PASSES as a judge if at least 95% of all 270 verdicts agree. Reported as well: agreement per class and
per controller, the error of the delay itself, the agreement of single runs with each other (what no table can beat), and whether errors favour one controller.

Run: python src/unified/surface_check.py sample <jobs.txt>       (writes reports/unified/surface_check_points.json too)
     VARIANT=base opp_env run simu5g-1.7.0 -c "bash slice_surface.sh jobs.txt out.jsonl 14"
     python src/unified/surface_check.py build <out.jsonl>       -> reports/unified/surface_check.json

The harder part, added on 25 December 2026 after the first came out at 270 of 270 (its mark is met, but no sampled decision had a delay above 65% of its
target: a table that always says "met" would have passed too). Where can the table be wrong? Near the limit. So, fixed before these simulations were run:
of all decisions of the same three controllers on the same day whose load lies within 10% of the table's own limit for that partition size, 16 below and 16 above
the limit are drawn per class (all, if there are fewer), three new seeds each (20-22). Nobody can agree always here, not even two runs of the simulator. The table is ADEQUATE
AT THE EDGE if its agreement is at most 5 points below that of a single run with the other two. Also reported: the share of all decisions that lie in this band, and from
both the share of all verdicts that would change.

     python src/unified/surface_check.py sample_edge <jobs.txt>;  ... ;  python src/unified/surface_check.py build_edge <out.jsonl>  -> surface_check_edge.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import other_networks as on  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402
from unified.env import ModelConfig  # noqa: E402

DAY47, PER, SEEDS, POINTS = 47, 30, (10, 11, 12), ps.REP / "surface_check_points.json"
EDGE = ps.REP / "surface_check_edge_points.json"
NAMES = {"smpc": "smpc", "corrected": "act:24:0", "mappo": "mappo:0"}


def decisions(name):
    """Blocks, load and class of every partition a controller chose on day 47 in the unseen blocks."""
    env, T = ps._C["envs"]["packet"], ps.tiles().ravel()
    pol = ps.optimiser("smpc", False) if name == "smpc" else rt.fast_smpc(rt.Ensemble(nets=[rt.calibrate(24, 0, True)])) if name == "corrected" else ps.make("mappo:0", 0)
    obs, out = env.reset(start=sc.start_of(DAY47)), []
    env.t_end = env.t + ps.DAY
    for _ in range(ps.DAY):
        obs, _, _, _, info = env.step(pol(env, obs))
        n = ps.PacketQoS.blocks(info["allocated_mbps"] / info["capacity_mbps"][:, None])
        out.append(np.stack([n[T], info["utilisation"][T]], axis=-1))
    return np.array(out)                                                        # [interval, cell, class, (n, load)]


def sample(path):
    on._init("base")
    rng, pts = np.random.default_rng(47), []
    for name in NAMES:
        x = decisions(name)
        for c, cls in enumerate(ps.CLASSES):
            n, rho = x[:, :, c, 0].ravel(), x[:, :, c, 1].ravel()
            top = ps.CLASSES[cls][2]
            # what can be simulated: a load the table covers, and no eMBB slice of one block (Simu5G loses its packets)
            can = np.flatnonzero((n >= (2 if cls == "embb" else 1)) & (rho >= ps.RHOS[0]) & (rho <= ps.RHOS[-1]) & (rho * n * ps.RATE_RB <= top))
            for i in rng.choice(can, PER, replace=False):
                pts.append({"id": len(pts), "controller": name, "cls": cls, "n": int(n[i]), "rho": float(rho[i]), "share_simulable": round(len(can) / max(int(((n > 0) | (rho > 0)).sum()), 1), 3)})
    POINTS.write_text(json.dumps(pts, indent=1), encoding="utf-8")
    jobs(pts, path, SEEDS)


def jobs(pts, path, seeds):
    rows = []
    for p in pts:
        msg, ues, _ = ps.CLASSES[p["cls"]]
        r = p["rho"] * p["n"] * ps.RATE_RB
        sim = round(min(max(1500 / (r * 1e6 / 8 / msg), 1.0), 10) + 0.5, 2)
        rows += [f"{p['cls']} {p['n']} {msg} {ues} {r:.4f} {s} {sim}" for s in seeds]
    rows = sorted(set(rows))                                                    # two decisions can be the same partition
    random.Random(0).shuffle(rows)
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(len(pts), "decisions,", len(rows), "simulations")


def edge_limits():
    """The highest load the table accepts for a partition of n blocks, on the delay alone: [class, n]."""
    px, tgt, grid = ps.PacketQoS(), ModelConfig().target_latency_ms, np.arange(0.05, 1.15, 0.001)
    out = np.full((3, 52), np.nan)
    for c in range(3):
        for n in range(1, 52):
            ok = px._look(px.p95[c], np.full(len(grid), float(n)), grid) <= tgt[c]
            if ok.any() and not ok.all():
                out[c, n] = grid[ok].max()
    return out


def sample_edge(path):
    on._init("base")
    rng, lim, pool, total, pts = np.random.default_rng(48), edge_limits(), {}, np.zeros(3), []
    for name in NAMES:
        x = decisions(name)
        for c, cls in enumerate(ps.CLASSES):
            n, rho = x[:, :, c, 0].ravel().astype(int), x[:, :, c, 1].ravel()
            total[c] += (n > 0).sum()
            q = rho / lim[c, n]
            can = (n >= (2 if cls == "embb" else 1)) & (rho >= ps.RHOS[0]) & (rho <= ps.RHOS[-1]) & (rho * n * ps.RATE_RB <= ps.CLASSES[cls][2])
            for side, m in (("below", (q >= 0.9) & (q <= 1.0)), ("above", (q > 1.0) & (q <= 1.1))):
                pool.setdefault((cls, side), [int(0), []])
                pool[cls, side][0] += int((m & (n > 0)).sum())
                pool[cls, side][1] += [(name, int(n[i]), float(rho[i]), round(float(q[i]), 4)) for i in np.flatnonzero(m & can)]
    for (cls, side), (count, z) in pool.items():
        for i in rng.permutation(len(z))[:16]:
            pts.append({"id": len(pts), "controller": z[i][0], "cls": cls, "n": z[i][1], "rho": z[i][2], "load_over_limit": z[i][3], "side": side,
                        "share_of_class": round(count / total[list(ps.CLASSES).index(cls)], 5)})
    EDGE.write_text(json.dumps(pts, indent=1), encoding="utf-8")
    print({f"{a} {b}": (c, len(z)) for (a, b), (c, z) in pool.items()}, "decisions in all", total.tolist())
    jobs(pts, path, (20, 21, 22))


def build_edge(path):
    out = build(path, EDGE, "surface_check_edge.json")
    rows, change = out["rows"], {}
    for c in ps.CLASSES:
        change[c] = {}
        for side in ("below", "above"):
            z = [r for r in rows if r["cls"] == c and r["side"] == side]
            if z:
                change[c][side] = {"decisions": len(z), "disagree": sum(not r["agree"] for r in z), "share_of_all_decisions": z[0]["share_of_class"],
                                   "verdicts_changed": round(z[0]["share_of_class"] * float(np.mean([not r["agree"] for r in z])), 5)}
    out["band"], out["passes"] = change, bool(out["all"]["agree"] >= out["all"]["single_run_agrees_with_the_others"] - 0.05)
    (ps.REP / "surface_check_edge.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(change, indent=1), "passes", out["passes"])


def build(path, points=POINTS, name="surface_check.json"):
    runs, tgt = {}, dict(zip(ps.CLASSES, ModelConfig().target_latency_ms))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        if "p95_ms" in j["r"]:
            runs.setdefault((j["cls"], j["n"], f"{j['r']['offered_mbps']:.4f}"), {})[j["seed"]] = j["r"]["p95_ms"]
    px, pts, rows = ps.PacketQoS(), json.loads(points.read_text(encoding="utf-8")), []
    for p in pts:
        c = list(ps.CLASSES).index(p["cls"])
        g = runs.get((p["cls"], p["n"], f"{p['rho'] * p['n'] * ps.RATE_RB:.4f}"), {})
        if not g:
            continue
        table, new = float(px._look(px.p95[c], np.array(float(p["n"])), np.array(p["rho"]))), float(np.exp(np.mean(np.log(list(g.values())))))
        t = tgt[p["cls"]]
        single = [(v <= t) == (float(np.exp(np.mean([np.log(w) for s, w in g.items() if s != k]))) <= t) for k, v in g.items()] if len(g) > 1 else []
        rows.append({**p, "table_ms": round(table, 3), "new_ms": round(new, 3), "runs_ms": [round(v, 3) for v in g.values()], "agree": (table <= t) == (new <= t),
                     "table_says_met": table <= t, "new_says_met": new <= t, "single": single})

    def summary(rs):
        if not rs:
            return {"decisions": 0}
        e = np.log([r["new_ms"] / r["table_ms"] for r in rs])
        return {"decisions": len(rs), "agree": round(float(np.mean([r["agree"] for r in rs])), 4), "too_kind": sum(r["table_says_met"] and not r["new_says_met"] for r in rs),
                "too_strict": sum(r["new_says_met"] and not r["table_says_met"] for r in rs), "median_abs_error": round(float(np.exp(np.median(np.abs(e))) - 1), 4),
                "bias": round(float(np.exp(e.mean()) - 1), 4), "single_run_agrees_with_the_others": round(float(np.mean([x for r in rs for x in r["single"]])), 4)}
    out = {"missing": len(pts) - len(rows), "all": summary(rows), "class": {c: summary([r for r in rows if r["cls"] == c]) for c in ps.CLASSES},
           "controller": {c: summary([r for r in rows if r["controller"] == c]) for c in NAMES}, "rows": rows}
    out["passes"] = out["all"]["agree"] >= 0.95
    (ps.REP / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in ("missing", "all", "class", "controller", "passes"):
        print(k, json.dumps(out[k], indent=1) if isinstance(out[k], dict) else out[k])
    return out


if __name__ == "__main__":
    {"sample": sample, "build": build, "sample_edge": sample_edge, "build_edge": build_edge}[sys.argv[1]](sys.argv[2])
