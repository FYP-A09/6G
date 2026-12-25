"""Can the self-correcting twin notice that the network has changed, and forget what is no longer true?

self_correcting.py keeps one day of verdicts. After a sudden change that memory is wrong: under bursts the learner was worse than the
uncorrected twin for four hours. Two remedies are compared here:
  alarm   keeps the day of memory, but after every interval compares the model in use with the best model for the last h intervals, for a
          few short h. If the model in use makes TAU more wrong verdicts there, everything older than those h intervals is dropped,
          for that block and slice only. The shortest h that gives the alarm is used.
  short   no alarm, just a short memory (SHORT intervals).
Everything else (stochastic MPC, two numbers per slice, noise, one learner per 5x5 block) is as in self_correcting.py.

Run: python src/unified/change_alarm.py dev [workers]    -> design runs: 25 training cells, training days, synthetic changes
     python src/unified/change_alarm.py test [workers]   -> reports/unified/change_alarm.json (docs/Protocol_Change_Alarm.md)
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import other_networks as on  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402

DAY = ps.DAY
SPANS, TAU, SHORT = (1, 3, 6, 18), 5, 18


class Alarm(sc.Learner):
    """The careful learner with an alarm; tau=None switches the alarm off."""

    def __init__(self, blocks, seed=0, tau=TAU, window=sc.WINDOW):
        self.tau, self.alarms = tau, []
        super().__init__(blocks, "careful", seed, window=window)

    def refit(self):
        if self.tau is not None and self.hist:
            used = self.used
            h = list(self.hist)
            open_ = np.ones(self.err.shape[:2], bool)             # block and slice without an alarm so far
            for span in SPANS:
                if span >= len(h):
                    break
                e = np.sum(h[-span:], axis=0, dtype=np.int32)
                flat = e.reshape(*e.shape[:2], -1)
                extra = np.take_along_axis(flat, used[..., None], axis=-1)[..., 0] - flat.min(axis=-1)
                # memory already as short as this span has nothing older to drop
                hit = open_ & (extra >= self.tau) & (self.age > span)
                if hit.any():
                    for old in h[:-span]:
                        old[hit] = 0
                    self.err[hit] = e[hit]
                    self.age[hit] = span
                    self.alarms += [(self.steps, int(b), int(s), span) for b, s in zip(*np.nonzero(hit))]
                    open_ &= ~hit
        super().refit()
        self.used = (self.err + self.near).reshape(len(self.blocks), 3, -1).argmin(axis=-1)

    def observe(self, info, cfg):
        self.age = np.minimum(getattr(self, "age", np.zeros(self.err.shape[:2], int)) + 1, self.window)
        super().observe(info, cfg)


class Stretched(ps.PacketQoS):
    """A synthetic network for the design runs: the original surface read at `f` times the load, per slice."""

    def __init__(self, f):
        super().__init__()
        self.f = f

    def at_blocks(self, demand, n, cap, cfg):
        q = super().at_blocks(demand, n, cap, cfg)
        v = super().at_blocks(np.asarray(demand, float) * np.array(self.f), n, cap, cfg)
        ok = q["sla_ok"] & (v["latency_p95_ms"] <= np.array(cfg.target_latency_ms)) if max(self.f) > 1 else (v["latency_p95_ms"] <= np.array(cfg.target_latency_ms)) & (q["utilisation"] <= self.rho[-1])
        ok = np.where(np.asarray(demand) > 0, ok, True)
        return {**q, "latency_p95_ms": v["latency_p95_ms"], "latency_p50_ms": v["latency_p50_ms"], "sla_ok": ok}


class Blend(ps.PacketQoS):
    """A network on its way from a to b: delays interpolated on a log scale, w = 0 is a and w = 1 is b."""

    def __init__(self, a, b, w):
        self.__dict__.update(a.__dict__)
        self.a, self.b, self.w = a, b, w

    def at_blocks(self, demand, n, cap, cfg):
        x, y, w = self.a.at_blocks(demand, n, cap, cfg), self.b.at_blocks(demand, n, cap, cfg), self.w
        q = {k: (1 - w) * x[k] + w * y[k] for k in ("utilisation", "served", "loss")}
        for k in ("latency_p50_ms", "latency_p95_ms"):
            q[k] = np.exp((1 - w) * np.log(x[k]) + w * np.log(y[k]))
        q["jitter_ms"] = q["latency_p95_ms"] - q["latency_p50_ms"]
        d = np.asarray(demand)
        ok = (q["latency_p95_ms"] <= np.array(cfg.target_latency_ms)) & (q["served"] >= 0.99 * d) & (q["utilisation"] <= self.a.rho[-1])
        q["sla_ok"] = np.where(d > 0, ok, True)
        return q


# ---------- design: training cells, training days, synthetic changes ----------
DEV_DAYS = range(20, 34)
WORSE, BETTER, MIXED = (1.35, 1.35, 1.35), (0.75, 0.75, 0.75), (1.0, 1.5, 0.8)


def _dev_job(job):
    """14 days; `plan` names the network from noon of days 22, 25, 28 and 31 (None: the original one throughout)."""
    name, kw, plan = job
    nets = {"base": ps.PacketQoS(), "worse": Stretched(WORSE), "better": Stretched(BETTER), "mixed": Stretched(MIXED)}
    env, now = ps._C["env"], {"n": "base"}
    L = Alarm(np.arange(25)[None], **kw) if kw is not None else None
    if L is None:
        pols = {n: rt.fast_smpc(q) for n, q in nets.items()}
        pol = (lambda e, o: pols[now["n"]](e, o)) if name == "informed" else ps.optimiser("smpc", False)
    else:
        pol = rt.fast_smpc(sc._Model(L))
    R = []
    for d in DEV_DAYS:
        def step(i, d=d):
            if plan and i == DAY // 2 and d in plan:
                now["n"] = plan[d]
            ps.PacketEnv.px = nets[now["n"]]
        R.append(sc.day(env, pol, d * DAY, L, step)[0].mean(axis=1))
    R = np.concatenate(R)
    after = np.concatenate([np.arange((d - DEV_DAYS[0]) * DAY + DAY // 2, (d - DEV_DAYS[0]) * DAY + DAY // 2 + 24) for d in (22, 25, 28, 31)])
    return name, "changes" if plan else "none", R[2 * DAY:].mean(), R[after].mean(), len(L.alarms) if L else 0


def dev(workers=4):
    plan = {22: "worse", 25: "base", 28: "mixed", 31: "better"}
    arms = [("plain", None), ("informed", None), ("memory 144", dict(tau=None)), ("memory 72", dict(tau=None, window=72)), ("memory 36", dict(tau=None, window=36)),
            ("memory 18", dict(tau=None, window=18)), ("memory 6", dict(tau=None, window=6))] + [(f"alarm {t}", dict(tau=t)) for t in (3, 4, 5, 6, 8, 10, 14)]
    jobs, t0 = [(n, k, p) for p in (None, plan) for n, k in arms], time.time()
    with Pool(workers, initializer=sc._dev_init) as pool:
        for name, kind, r, a, al in pool.imap(_dev_job, jobs):
            print(f"{kind:8s} {name:12s} days 22-33 {r:.4f}  four hours after a change {a:.4f}  alarms {al:3d}  {time.time() - t0:.0f}s", flush=True)


# ---------- test: 32 unseen blocks; sudden changes in both directions and slow drift ----------
NETS = ("burst", "slot", "maxci")
CONDITIONS = [("sudden", "base", n) for n in NETS] + [("sudden", n, "base") for n in NETS] + [("drift", "base", n) for n in NETS]
ARMS = {"memory": dict(tau=None), "alarm": dict(tau=TAU), "short": dict(tau=None, window=SHORT)}
D0, LAST, DRIFT = 48, 50, 2 * DAY                                 # changes at noon of day 48; drift from its first interval over two days
CACHE = ps.CK / "change_alarm"


class _Now:
    """The packet-level network as it is at this moment: the internal model of the informed controller."""
    blocks = staticmethod(ps.PacketQoS.blocks)

    @staticmethod
    def at_blocks(*a):
        return ps.PacketEnv.px.at_blocks(*a)


def _run(L, pol, days, network, path):
    env, R, start = ps._C["envs"]["packet"], [], len(L.alarms) if L else 0
    for d in days:
        def step(i, d=d):
            ps.PacketEnv.px = network(d, i)
        R.append(sc.day(env, pol, sc.start_of(d), L, step)[0][:, ps.tiles()].mean(axis=-1))
    np.savez(path, R=np.array(R, np.float32), days=np.array(days), alarms=np.array(L.alarms[start:] if L else [], int).reshape(-1, 4),
             **({"hist": np.array(L.hist), "age": L.age, "step0": L.steps - len(days) * DAY} if L else {}))


def _job(job):
    kind, a, b, arm = job
    path, px = CACHE / ("_".join(job) + ".npz"), ps._C["px"]
    if path.exists():
        return job
    if kind == "stay":                                              # memory: only the three days before a change; its week is in self_correcting.json
        L = Alarm(ps.tiles(), 20, **ARMS[arm])
        pol = rt.fast_smpc(sc._Model(L))
        _run(L, pol, range(45, D0), lambda d, i: px[a], CACHE / f"before_{a}_{arm}.npz")
        if arm != "memory":
            _run(L, pol, range(D0, 52), lambda d, i: px[a], path)
        else:
            np.savez(path)
        return job
    if kind == "sudden":
        network = lambda d, i: px[a if d == D0 and i < DAY // 2 else b]
    else:
        network = lambda d, i: Blend(px[a], px[b], min(1.0, ((d - D0) * DAY + i + 1) / DRIFT))
    L = None
    if arm in ARMS:
        L, z = Alarm(ps.tiles(), 21, **ARMS[arm]), np.load(CACHE / f"before_{a}_{arm}.npz")
        for e in z["hist"]:
            L.hist.append(e.copy()); L.err += e
        L.steps, L.age, tau, L.tau = 3 * DAY, z["age"].copy(), L.tau, None
        L.refit(); L.tau = tau
    pol = rt.fast_smpc(sc._Model(L)) if L else rt.fast_smpc(_Now()) if arm == "informed" else ps.optimiser("smpc", False)
    _run(L, pol, range(D0, LAST + 1), network, path)
    return job


def test(workers=4):
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    first = [("stay", n, n, m) for m in ("alarm", "short", "memory") for n in sc.TEST]
    second = [(*c, m) for c in CONDITIONS for m in ("alarm", "memory", "short", "plain", "informed")]
    with Pool(workers, initializer=sc._test_init) as pool:
        for stage in (first, second):
            for i, j in enumerate(pool.imap_unordered(_job, stage)):
                print(f"{i + 1}/{len(stage)} {j} {time.time() - t0:.0f}s", flush=True)
    report()


def report():
    out = {"tau": TAU, "spans": SPANS, "short": SHORT, "noise": sc.NOISE, "stay": {}, "change": {}}
    for n in sc.TEST:
        fixed = sc._cached(n)
        tab = {k: np.mean([fixed[k][d] for d in range(45, 52)], axis=0) for k in ("smpc", "smpc_informed")}
        tab["memory"] = np.mean([sc._load("stay", n, "careful", s)[0][d].mean(axis=0) for s in range(3) for d in range(45, 52)], axis=0)
        al = {}
        for m in ("alarm", "short"):
            z = [np.load(CACHE / f) for f in (f"before_{n}_{m}.npz", f"stay_{n}_{n}_{m}.npz")]
            tab[m] = np.concatenate([x["R"] for x in z]).mean(axis=(0, 1))
            al[m] = sum(len(x["alarms"]) for x in z)
        g = float((tab["smpc_informed"] - tab["smpc"]).mean())
        out["stay"][n] = {"reward": {k: round(float(v.mean()), 5) for k, v in tab.items()}, "share": {k: round(float((tab[k] - tab["smpc"]).mean()) / g, 3) for k in ("memory", "alarm", "short")},
                          "comparisons": rt.compare(tab, [("alarm", "memory"), ("short", "memory"), ("alarm", "short"), ("alarm", "smpc")]),
                          "alarms_per_block_day": round(al["alarm"] / (32 * 7), 3), "per_block": {k: v.round(5).tolist() for k, v in tab.items()}}
    for c in CONDITIONS:
        kind, a, b = c
        z = {m: np.load(CACHE / ("_".join((*c, m)) + ".npz")) for m in (*ARMS, "plain", "informed")}
        R = {m: x["R"].reshape(-1, 32) for m, x in z.items()}
        t0, res = DAY // 2 if kind == "sudden" else 0, {}
        for w, (i, j) in {"first_4h": (t0, t0 + 24), "all": (t0, len(R["alarm"]))}.items():
            tab = {m: r[i:j].mean(axis=0) for m, r in R.items()}
            g = float((tab["informed"] - tab["plain"]).mean())
            res[w] = {"reward": {k: round(float(v.mean()), 5) for k, v in tab.items()}, "informed_gain": round(g, 5), "share": {k: round(float((tab[k] - tab["plain"]).mean()) / g, 3) for k in ARMS},
                      "comparisons": rt.compare(tab, [("alarm", "memory"), ("alarm", "plain"), ("memory", "plain"), ("alarm", "short"), ("short", "memory"), ("short", "plain")]),
                      "per_block": {k: v.round(5).tolist() for k, v in tab.items()}}
        res["hourly"] = {m: r.mean(axis=1).reshape(-1, sc.HOUR).mean(axis=1).round(5).tolist() for m, r in R.items()}
        al = z["alarm"]["alarms"]
        first = [min([int(x[0]) - 3 * DAY - t0 for x in al if x[1] == k and x[0] - 3 * DAY >= t0], default=None) for k in range(32)]
        res["intervals_to_first_alarm"], res["alarms"] = first, len(al)
        out["change"]["_".join(c)] = res
    P = lambda kind, w, pair: sc._holm({k: v[w]["comparisons"][pair]["p"] for k, v in out["change"].items() if k.startswith(kind)})
    out["holm"] = {f"{kind}_{w}_{pair}": P(kind, w, pair) for kind, w in (("sudden", "first_4h"), ("sudden", "all"), ("drift", "all")) for pair in ("alarm-memory", "alarm-short")}
    (ps.REP / "change_alarm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, x in out["stay"].items():
        print("==", n, x["reward"], x["share"], {k: (v["mean"], v["blocks_above"], float(f"{v['p']:.2g}")) for k, v in x["comparisons"].items()}, x["alarms_per_block_day"])
    for n, x in out["change"].items():
        for w in ("first_4h", "all"):
            print("==", n, w, x[w]["reward"], x[w]["share"], {k: (v["mean"], v["blocks_above"], float(f"{v['p']:.2g}")) for k, v in x[w]["comparisons"].items()})
        f = [i for i in x["intervals_to_first_alarm"] if i is not None]
        print("   first alarm: blocks", len(f), "median intervals", np.median(f) if f else None, "alarms", x["alarms"])
    print(json.dumps(out["holm"], indent=1))


if __name__ == "__main__":
    a = sys.argv
    n = int(a[2]) if len(a) > 2 else 4
    {"dev": lambda: dev(n), "test": lambda: test(n), "report": report}[a[1]]()
