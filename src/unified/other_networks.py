"""Does the corrected twin also work on packet-level networks that were not known when the correction was designed?

robust_twin.py chose the form of its correction (a load factor and a small-partition penalty per slice) after the packet-level
surface had been seen, and measured and judged on that same surface. This file repeats the test, unchanged, on three other
networks. The protocol, docs/Protocol_Other_Networks.md, was committed before any of their surfaces was simulated.
  burst  packets arrive in 20 ms bursts at twice the mean rate instead of as a Poisson stream
  slot   15 kHz subcarriers: slots of 1 ms instead of 0.5 ms, half the rate per block
  maxci  the maximum-C/I scheduler instead of proportional fair
  base   the network of packet_surface.py, to check that this file reproduces robust_measure.json

Run: python src/unified/other_networks.py jobs <net> <jobs.txt>       write the simulation job list (slice_surface.sh with VARIANT=<net>)
     python src/unified/other_networks.py build <net> <points.jsonl>  -> reports/unified/packet_surface_<net>.json
     python src/unified/other_networks.py score <net> [workers]       -> reports/unified/other_networks_<net>.json
     python src/unified/other_networks.py train <net> <seed>          -> data/processed/unified/robust_cal_<net>_<seed>.pt
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified.env import ModelConfig  # noqa: E402

NETS = ("burst", "slot", "maxci")
BASE_SURFACE, RATE = ps.SURFACE, ps.RATE_RB
DRAWS = rt.DRAWS
CORRECTED = ["cal:0"] + [f"act:{k}" for k in rt.ACTIVE] + [f"cal:{rt.CAL_K}", f"one:{rt.CAL_K}", f"xfer:{rt.CAL_K}"]
OPTIMISERS = ("smpc", "smpc_informed", "mpc", "rule_block")
LEARNERS = ("mappo", "res", "mixft", "one")


def surface(net):
    return BASE_SURFACE if net == "base" else ps.REP / f"packet_surface_{net}.json"


def use(net):
    """Make `net` the packet-level network of this process."""
    ps.SURFACE, ps.RATE_RB, ps.PacketEnv.px = surface(net), RATE * (0.5 if net == "slot" else 1.0), None


def build(net, path):
    """packet_surface.build for this network, plus every run's 95th percentile (for corrections from single runs)."""
    use(net)
    ps.build(path)
    out, runs = json.loads(ps.SURFACE.read_text(encoding="utf-8")), {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        if "p95_ms" in j["r"]:
            rho = min(ps.RHOS, key=lambda x: abs(x - j["r"]["offered_mbps"] / j["n"] / ps.RATE_RB))
            runs[j["cls"], j["n"], rho, j["seed"]] = j["r"]["p95_ms"]
    for c, v in out["classes"].items():
        v["p95_runs_ms"] = [[[runs.get((c, n, rho, s)) for s in ps.SEEDS] for rho in ps.RHOS] for n in ps.RBS]
    ps.SURFACE.write_text(json.dumps(out, indent=1), encoding="utf-8")


def single_run_points(run):
    """measured_points with every verdict taken from one simulation run instead of the mean of three."""
    s, tgt = json.loads(ps.SURFACE.read_text(encoding="utf-8")), ModelConfig().target_latency_ms
    return [np.array([(n, rho, v["p95_runs_ms"][i][j][run] <= tgt[c]) for i, n in enumerate(s["rbs"]) for j, rho in enumerate(s["rhos"])
                      if rho <= 1.0 and v["p95_runs_ms"][i][j][run] is not None]) for c, v in enumerate(s["classes"].values())]


def base_points():
    keep, ps.SURFACE = ps.SURFACE, BASE_SURFACE
    try:
        return rt.measured_points()
    finally:
        ps.SURFACE = keep


def model(name):
    """The twin behind act/cal (chosen/random points of this network), one (chosen, single runs) and xfer (chosen on the base network)."""
    fam, k, d = name.split(":")
    pts = {"one": lambda: single_run_points(int(d) % len(ps.SEEDS)), "xfer": base_points}.get(fam, rt.measured_points)()
    return rt.calibrate(int(k), int(d), fam != "cal", pts)


def _init(net):
    use(net)
    ps._centre_init()
    del ps._C["envs"]["surrogate"]; ps._G["wins"].clear()          # not used here; frees a third of a worker's memory


_POL = {}


def _policy(name, net):
    """Policies that keep no state between days are built once per worker."""
    fam = name.split(":")
    if len(fam) == 3:
        return rt.fast_smpc(rt.Ensemble(nets=[model(name)]))
    if name == "smpc_informed":
        return rt.fast_smpc(ps.PacketQoS())
    if fam[0] == "calnet":
        from unified.residual_plus import _ppo
        return _ppo(ps.CK / f"robust_cal_{net}_{fam[1]}.pt", np.zeros((25, 25)))
    return None


def _job(job):
    name, net, d = job
    if name not in _POL:
        _POL[name] = _policy(name, net)
    keep = rt.policy
    if _POL[name] is not None:
        rt.policy = lambda *_: _POL[name]
    try:
        R, U = rt._run_day(name, ps._C["envs"]["packet"], (d - ps.CENTRE_DAYS[0] + 1) * ps.DAY + 1, None, "packet")
    finally:
        rt.policy = keep
    T = ps.tiles()
    return name, d, R[T].mean(axis=1), U[T].mean(axis=(0, 1))


def score(net, workers=4):
    from scipy.stats import wilcoxon
    use(net)
    t0, cache, acc, sla = time.time(), ps.CK / f"other_networks_{net}.npz", {}, {}
    corrected = [c for c in CORRECTED if net != "base" or c[:3] in ("act", "cal")]
    names = [f"{c}:{d}" for c in corrected for d in range(DRAWS if c != "cal:0" else 1)] + list(OPTIMISERS) + [f"{f}:{s}" for f in LEARNERS for s in range(10)]
    names += [f"calnet:{s}" for s in range(10) if (ps.CK / f"robust_cal_{net}_{s}.pt").exists()]
    if cache.exists():                                      # scores of an earlier call; delete the file to start afresh
        z = np.load(cache)
        for k in z.files:
            n, d = k.rsplit("|", 1)
            acc[n, int(d)], sla[n, int(d)] = z[k][:-3], z[k][-3:]
    jobs = [(n, net, d) for n in names for d in range(*ps.CENTRE_DAYS) if (n, d) not in acc]
    jobs.sort(key=lambda j: "smpc" not in j[0])
    with Pool(workers, initializer=_init, initargs=(net,)) as pool:
        for i, (n, d, r, u) in enumerate(pool.imap_unordered(_job, jobs)):
            acc[n, d], sla[n, d] = r, u
            if i % 100 == 0:
                print(f"{net} {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
                np.savez(cache, **{f"{a}|{b}": np.concatenate([x, sla[a, b]]) for (a, b), x in acc.items()})
    np.savez(cache, **{f"{a}|{b}": np.concatenate([x, sla[a, b]]) for (a, b), x in acc.items()})
    out = {"network": net, "blocks": len(ps.tiles()), "points_available": [len(p) for p in rt.measured_points()],
           "targets_met": [int(p[:, 2].sum()) for p in rt.measured_points()],
           "models": {n: [np.round(x, 3).tolist() for x in model(n)[:2]] for n in names if n.count(":") == 2}, "summary": {}, "per_block": {}, "comparisons": {}}
    for w, days in rt.WINS.items():
        groups = {}
        for n in names:
            groups.setdefault(n.rpartition(":")[0] or n, []).append(n)
        tab = {}
        for g, ms in groups.items():
            x = np.array([np.mean([acc[n, d] for d in days], axis=0) for n in ms])
            tab[g] = x.mean(axis=0)
            out["summary"].setdefault(w, {})[g] = {"reward": round(float(x.mean()), 4), "min": round(float(x.mean(axis=1).min()), 4), "max": round(float(x.mean(axis=1).max()), 4),
                                                   "runs": len(ms), "sla": np.mean([sla[n, d] for n in ms for d in days], axis=0).round(4).tolist()}
        gain = float((tab["smpc_informed"] - tab["smpc"]).mean())
        for g in corrected:
            out["summary"][w][g]["share_of_informed_gain"] = round(float((tab[g] - tab["smpc"]).mean()) / gain, 3)
        out["per_block"][w] = {g: x.round(5).tolist() for g, x in tab.items()}
        pairs = [(g, b) for g in corrected for b in ("smpc", "smpc_informed", "mappo")] + [("act:24", b) for b in ("cal:0", "cal:24", "one:24", "xfer:24")]
        pairs += [("smpc_informed", "smpc"), ("mappo", "smpc"), ("mappo", "mpc")] + [(f, "mappo") for f in ("res", "mixft", "one", "calnet")] + [("calnet", "smpc"), ("calnet", "act:24")]
        out["comparisons"][w] = {}
        for a, b in pairs:
            if a in tab and b in tab:
                g = tab[a] - tab[b]
                out["comparisons"][w][f"{a}-{b}"] = {"mean": round(float(g.mean()), 5), "blocks_above": int((g > 0).sum()), "p": float(wilcoxon(g).pvalue) if g.any() else 1.0}
    out["seconds"] = round(time.time() - t0)
    (ps.REP / f"other_networks_{net}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for w in rt.WINS:
        print("==", net, w)
        for g, v in sorted(out["summary"][w].items(), key=lambda kv: -kv[1]["reward"]):
            print(f"  {g:14s} {v['reward']:.4f} [{v['min']:.4f}, {v['max']:.4f}] {v.get('share_of_informed_gain', '')} {v['sla']}")
        print(json.dumps(out["comparisons"][w]))


def train(net, seed):
    """MAPPO trained further on the twin corrected with 24 points of `net`: robust_twin.train with another network's measurements."""
    use(net)
    rt.train("cal", seed, out=f"robust_cal_{net}_{seed}.pt")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "jobs":
        use(a[2]); ps.jobs(a[3])
    else:
        {"build": lambda: build(a[2], a[3]), "score": lambda: score(a[2], int(a[3]) if len(a) > 3 else 4), "train": lambda: train(a[2], int(a[3]))}[a[1]]()
