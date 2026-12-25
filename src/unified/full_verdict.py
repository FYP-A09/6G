"""Tell the self-correcting twin the whole verdict: was the delay target met AND was the traffic carried?

self_correcting.py shows the learner only whether the 95th-percentile delay was met. The SLA also asks that 99% of the demand is carried. The two
part ways under a maximum-C/I scheduler: users far from the cell are starved, their packets never arrive and so never appear in the delay. An mMTC
slice then looks fine up to about 94% load while it stops carrying its traffic at 79%. An operator sees both quantities.

This was noticed on 25 December 2026 AFTER the test, in the demo page of one test block (maxci), so this is a follow-up on the same 32 blocks and
days, not an independent test. Nothing is tuned: same learner, same noise draws, one line changed. Written and committed before the first run:
  1. On maxci the share of the informed gain over the week (days 45-51) rises, mean difference > 0 and Holm p < 0.05 over the four networks.
  2. On the other three networks nothing is lost: mean difference not significantly below zero.
Both arms are the mean of three noise seeds. Described afterwards, not among the questions: `belief`, how much mMTC load a 13-block slice is
believed to carry on maxci, against the 79.3% it can. Output: reports/unified/full_verdict.json.

  python src/unified/full_verdict.py test 4
  python src/unified/full_verdict.py report
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402

CACHE = ps.CK / "full_verdict"


class Full(sc.Learner):
    def observe(self, info, cfg):
        lost = info["served"] < 0.99 * info["demand_mbps"]
        super().observe({**info, "latency_p95_ms": np.where(lost, np.inf, info["latency_p95_ms"])}, cfg)


def _job(job):
    net, seed = job
    path = CACHE / f"{net}_{seed}.npz"
    if path.exists():
        return job
    ps.PacketEnv.px, env = ps._C["px"][net], ps._C["envs"]["packet"]
    L, days = Full(ps.tiles(), "careful", seed), list(range(*ps.CENTRE_DAYS))
    pol = rt.fast_smpc(sc._Model(L))
    out = [sc.day(env, pol, sc.start_of(d), L) for d in days]
    sc._save(path, days, [r for r, _ in out], [u for _, u in out], L.log)
    return job


def test(workers=4):
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    with Pool(workers, initializer=sc._test_init) as pool:
        for i, j in enumerate(pool.imap_unordered(_job, [(n, s) for s in range(3) for n in sc.TEST])):
            print(f"{i + 1}/12 {j} {time.time() - t0:.0f}s", flush=True)
    report()


def _full(net, seed):
    z = np.load(CACHE / f"{net}_{seed}.npz")
    return {int(d): z["R"][i] for i, d in enumerate(z["days"])}


def belief(truth=0.793, n=13):
    """Highest mMTC load believed safe on maxci at the end of days 47-51, by block and seed."""
    lim, load = rt.load_limits()[2], np.array(json.loads((ps.REP / "packet_centre.json").read_text(encoding="utf-8"))["tile_load_mbps"])
    out = {"truth": truth, "blocks": n}
    for arm in ("delay", "full"):
        logs = [sc._load("stay", "maxci", "careful", s)[2] if arm == "delay" else json.loads(str(np.load(CACHE / f"maxci_{s}.npz")["log"])) for s in range(3)]
        b = np.array([[lim / (np.array(g[d][0])[:, 2] * (1 + np.array(g[d][1])[:, 2] / n)) for d in range(2, 7)] for g in logs])
        out[arm] = {"busiest_block": round(float(b[..., load.argmax()].mean()), 3), "all": round(float(b.mean()), 3), "share_over_by_5_points": round(float((b > truth + 0.05).mean()), 3)}
    return out


def report():
    out = {}
    for net in sc.TEST:
        fixed, old, new, res = sc._cached(net), [sc._load("stay", net, "careful", s)[0] for s in range(3)], [_full(net, s) for s in range(3)], {}
        for w, days in rt.WINS.items():
            tab = {n: np.mean([fixed[n][d] for d in days], axis=0) for n in ("smpc", "smpc_informed")}
            for k, rs in (("delay", old), ("full", new)):
                tab[k] = np.mean([[r[d].mean(axis=0) for d in days] for r in rs], axis=(0, 1))
            gain = float((tab["smpc_informed"] - tab["smpc"]).mean())
            res[w] = {"reward": {k: round(float(v.mean()), 5) for k, v in tab.items()}, "share": {k: round(float((tab[k] - tab["smpc"]).mean()) / gain, 3) for k in ("delay", "full")},
                      "comparisons": rt.compare(tab, [("full", "delay"), ("full", "smpc"), ("full", "smpc_informed")]), "per_block": {k: v.round(5).tolist() for k, v in tab.items()}}
        out[net] = res
    out["holm_week"] = sc._holm({n: out[n]["week"]["comparisons"]["full-delay"]["p"] for n in sc.TEST})
    out["belief"] = belief()
    (ps.REP / "full_verdict.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n in sc.TEST:
        for w, x in out[n].items():
            print(n, w, x["reward"], x["share"], {k: (v["mean"], v["blocks_above"], float(f"{v['p']:.2g}")) for k, v in x["comparisons"].items()})
    print("Holm", out["holm_week"], "belief", out["belief"])


if __name__ == "__main__":
    test(int(sys.argv[2]) if len(sys.argv) > 2 else 4) if sys.argv[1] == "test" else report()
