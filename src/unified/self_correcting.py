"""Can the twin correct itself from what the network does in normal operation, and follow the network when it changes?

robust_twin.py corrects the twin with 24 operating points measured on purpose, before control starts. other_networks.py showed that
points measured on another network can be worse than none. Here nothing is measured on purpose. The one-step stochastic MPC starts
with the plain twin; after every ten-minute interval it sees, for each cell and slice, how many resource blocks the slice had, how
loaded they were and whether the 95th-percentile delay met the target. The same two numbers per slice (load factor k, penalty for
small partitions c) are refitted to the last WINDOW intervals of a 5x5 block, on that block's 25 cells alone.

Operation only shows what the controller dares to do: a twin that is too careful never loads a slice enough to find out. Three rules
for models that explain the observations equally well:
  careful   the model closest to the twin
  bold      the model that allows the highest load
  canary    24 cells use the careful model; one cell of the block, another one every hour, uses the bold model
Observed delays carry log-normal noise (sd NOISE); the outcome that is scored does not.

Run: python src/unified/self_correcting.py dev [workers]    -> design runs: the 25 training cells, training days, original network
     python src/unified/self_correcting.py test [workers]   -> reports/unified/self_correcting.json (docs/Protocol_Self_Correcting_Twin.md)
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import other_networks as on  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified.env import ModelConfig  # noqa: E402

DAY, N_RB = ps.DAY, ps.N_RB
NOISE, WINDOW, HOUR = 0.2, DAY, 6
K, C = np.meshgrid(rt.K_GRID, rt.C_GRID, indexing="ij")
NEAR = 1e-3 * (np.log(K) ** 2 + (C / 4.0) ** 2)                                  # as in robust_twin.calibrate
BOLD = 1e-3 * np.mean([np.log(K * (1.0 + C / n)) for n in (2, 6, 19)], axis=0)    # lower = more load allowed, over typical sizes


class Learner:
    """The corrected twin of every block; `blocks` lists the cells of each block, [B, 25]."""

    def __init__(self, blocks, mode="canary", seed=0, start=None, window=WINDOW):
        self.blocks, self.mode, self.rng, self.lim = blocks, mode, np.random.default_rng(900 + seed), rt.load_limits()
        self.hist, self.window = deque(), window
        self.err = np.zeros((len(blocks), 3, *K.shape), np.int32)
        k, c = start or (np.ones(3), np.zeros(3))
        self.near = np.stack([1e-3 * (np.log(K / k[s]) ** 2 + ((C - c[s]) / 4.0) ** 2) for s in range(3)])
        size = np.maximum(np.arange(N_RB + 1.0), 1.0)[:, None, None, None]
        self.top = (self.lim[:, None, None] / (K * (1.0 + C / size))).astype(np.float32)       # highest load each candidate accepts: [blocks, slice, k, c]
        self.n_cells, self.steps, self.log = int(blocks.max()) + 1, 0, []
        self.order = [self.rng.permutation(blocks.shape[1]) for _ in blocks]
        self.refit()

    def pick(self, tie):
        i = (self.err + tie).reshape(len(self.blocks), 3, -1).argmin(axis=-1)
        return K.ravel()[i], C.ravel()[i]

    def refit(self):
        """k and c of every cell, [N, 3]. Cells outside `blocks` keep the plain twin."""
        self.k, self.c = np.ones((self.n_cells, 3)), np.zeros((self.n_cells, 3))
        careful = self.pick(self.near)
        bold = self.pick(BOLD) if self.steps else careful
        base = bold if self.mode == "bold" else careful
        self.k[self.blocks], self.c[self.blocks] = base[0][:, None], base[1][:, None]
        if self.mode == "canary":
            j = np.array([o[(self.steps // HOUR) % len(o)] for o in self.order])
            cell = self.blocks[np.arange(len(j)), j]
            self.k[cell], self.c[cell] = bold
        self.theta = careful

    def observe(self, info, cfg):
        n, rho = np.rint(info["allocated_blocks"]).astype(int), info["utilisation"]
        p95 = info["latency_p95_ms"] * np.exp(self.rng.normal(0.0, NOISE, rho.shape))
        met, use = p95 <= np.array(cfg.target_latency_ms), (n > 0) & (rho > 0) & (rho <= 1.0)
        e = np.zeros_like(self.err)
        for s in range(3):
            pred = rho[self.blocks, s, None, None].astype(np.float32) <= self.top[n[self.blocks, s], s]
            e[:, s] = ((pred != met[self.blocks, s, None, None]) & use[self.blocks, s, None, None]).sum(axis=1, dtype=np.int32)
        self.hist.append(e.astype(np.int8)); self.err += e
        if len(self.hist) > self.window:
            self.err -= self.hist.popleft()
        self.steps += 1
        self.refit()

    def at_blocks(self, demand, n, cap, cfg):
        """The internal model of robust_twin.fast_smpc, with every cell's own k and c."""
        share = n / N_RB * cap[..., None]
        u = demand / np.maximum(share, 1e-9)
        ok = (u < 1.0) & (n > 0) & (u * self.k * (1.0 + self.c / np.maximum(n, 1.0)) <= self.lim)
        return {"served": np.minimum(demand, share), "sla_ok": np.where(demand > 0, ok, True)}


class _Model:
    """What fast_smpc needs of a model: whole-block rounding and the verdict table."""
    blocks = staticmethod(ps.PacketQoS.blocks)

    def __init__(self, learner):
        self.at_blocks = learner.at_blocks


def day(env, pol, start, learner=None, at_step=None):
    """One day of control; the learner, if any, sees every interval. Returns the reward [DAY, N] and the mean SLA [N, 3]."""
    obs = env.reset(start=start)
    env.t_end = env.t + DAY
    R, U = np.zeros((DAY, env.N)), np.zeros((env.N, 3))
    for i in range(DAY):
        if at_step:
            at_step(i)
        obs, R[i], _, _, info = env.step(pol(env, obs))
        U += info["sla_ok"] / DAY
        if learner:
            info["allocated_blocks"] = ps.PacketQoS.blocks(info["allocated_mbps"] / info["capacity_mbps"][:, None])
            learner.observe(info, env.cfg)
    if learner:
        learner.log.append([np.round(x, 3).tolist() for x in learner.theta])
    return R, U


def run(env, learner, starts):
    pol = rt.fast_smpc(_Model(learner))
    return [day(env, pol, s, learner) for s in starts]


# ---------- design: training cells, training days, original network ----------
DEV_DAYS = range(20, 34)


def _dev_init():
    ps._init()
    smpc, pl, D, F = ps._G["smpc"], ps._G["pl"], ps._G["D"], ps._G["F"]
    a, b = smpc.VAL
    ts = np.arange(a * DAY, b * DAY - 1)
    res = np.stack([(D[t + 1] - pl.fh(t, 1)) / pl.mu[t] for t in ts])
    blk = ((ts + 1) % DAY) * smpc.BLOCKS // DAY
    Rp = np.stack([np.quantile(res[blk == k].reshape(-1, 3), smpc.LEVELS, axis=0) for k in range(smpc.BLOCKS)], axis=-1)
    ps._C.update(mu=pl.mu, Rp=Rp, base=0, env=ps.PacketEnv(D, ps.m.nbrs(), ModelConfig(), episode_len=DAY, forecast=F, cap_obs=False, events=False))


def _dev_job(job):
    name, kw = job
    env, starts = ps._C["env"], [d * DAY for d in DEV_DAYS]
    if name in ("smpc", "smpc_informed", "act"):
        if name == "act":
            pol = rt.fast_smpc(rt.Ensemble(nets=[rt.calibrate(24, 0, True)]))
        elif name == "smpc":
            pol = ps.optimiser("smpc", False)
        else:
            pol = rt.fast_smpc(ps.PacketQoS())
        x = [ps.rollout(env, pol, s, DAY) for s in starts]
        return name, kw, [r for r, _ in x], np.mean([u for _, u in x], axis=0), None
    learner = Learner(np.arange(25)[None], **kw)
    x = run(env, learner, starts)
    return name, kw, [r.mean() for r, _ in x], np.mean([u.mean(0) for _, u in x], axis=0), learner.log[-1]


def dev(workers=4):
    jobs = [("smpc", {}), ("smpc_informed", {}), ("act", {})]
    jobs += [("self", dict(mode=mo, window=w, seed=0)) for mo in ("careful", "bold", "canary") for w in (DAY // 2, DAY, 3 * DAY)]
    with Pool(workers, initializer=_dev_init) as pool:
        for name, kw, r, u, log in pool.imap(_dev_job, jobs):
            print(f"{name:14s} {str(kw):52s} week1 {np.mean(r[:7]):.4f} week2 {np.mean(r[7:]):.4f} day1 {r[0]:.4f} SLA {np.round(u, 4)} {log}", flush=True)


# ---------- test: 32 unseen blocks, 16 test days, four networks ----------
TEST, CHANGE_DAY, CHANGE_STEP, LAST = ("base", "burst", "slot", "maxci"), 48, DAY // 2, 51
ARMS = [("careful", s) for s in range(3)] + [("bold", 0), ("canary", 0)]
CACHE = ps.CK / "self_correcting"
start_of = lambda d: (d - ps.CENTRE_DAYS[0] + 1) * DAY + 1


def _surfaces():
    """The four networks' surfaces, so that one environment can change its network between two intervals."""
    out = {}
    for net in TEST:
        on.use(net)
        out[net] = ps.PacketQoS()
    on.use("base")
    return out


def _test_init():
    on._init("base")
    ps._C["px"] = _surfaces()


def _save(path, days, R, U, log=None):
    T = ps.tiles()
    np.savez(path, days=np.array(days), R=np.array(R)[:, :, T].mean(axis=-1).astype(np.float32), U=np.array(U)[:, T].mean(axis=2).astype(np.float32), log=json.dumps(log))


def _test_job(job):
    """stay|net|mode|seed: 16 days on one network, from the plain twin. On the original network the careful learner's state at the end
    of day 47 is kept, and move|net|careful|seed continues from it: the network becomes `net` at noon of day 48.
    base|net|name: the same day 48 for a controller that does not learn; days 49-51 are those of other_networks.py."""
    kind, net, name, seed = job
    path, env, px = CACHE / f"{kind}_{net}_{name.replace(':', '-')}_{seed}.npz", ps._C["envs"]["packet"], ps._C["px"]
    if path.exists():
        return job
    if kind == "stay":
        ps.PacketEnv.px, days = px[net], list(range(*ps.CENTRE_DAYS))
        L = Learner(ps.tiles(), name, seed)
        pol, R, U = rt.fast_smpc(_Model(L)), [], []
        for d in days:
            r, u = day(env, pol, start_of(d), L)
            R.append(r); U.append(u)
            if net == "base" and name == "careful" and d == CHANGE_DAY - 1:
                np.savez(CACHE / f"state_{seed}.npz", hist=np.array(L.hist))
        _save(path, days, R, U, L.log)
        return job

    def change(i, d=CHANGE_DAY):
        ps.PacketEnv.px = px["base" if d == CHANGE_DAY and i < CHANGE_STEP else net]
    if kind == "move":
        L = Learner(ps.tiles(), name, seed + 10)
        for e in np.load(CACHE / f"state_{seed}.npz")["hist"]:
            L.hist.append(e); L.err += e
        L.steps = 3 * DAY
        L.refit()
        pol, days, R, U = rt.fast_smpc(_Model(L)), list(range(CHANGE_DAY, LAST + 1)), [], []
        for d in days:
            r, u = day(env, pol, start_of(d), L, lambda i, d=d: change(i, d))
            R.append(r); U.append(u)
        _save(path, days, R, U, L.log)
        return job
    on.use(net)                                                  # so that `act` and `one` read this network's measurements
    if name == "smpc":
        pol = ps.optimiser("smpc", False)
    elif name == "smpc_informed":                                # told of the change at once
        a, b = rt.fast_smpc(px["base"]), rt.fast_smpc(px[net])
        pol = lambda e, o: (a if e.t - start_of(CHANGE_DAY) < CHANGE_STEP else b)(e, o)
    elif name.startswith("act"):                                 # corrected with the old network's points, then at once with the new one's
        a, b = (rt.fast_smpc(rt.Ensemble(nets=[on.model(f"{f}:24:{name[-1]}")])) for f in ("xfer", "act"))
        pol = lambda e, o: (a if e.t - start_of(CHANGE_DAY) < CHANGE_STEP else b)(e, o)
    else:
        pol = rt.fast_smpc(rt.Ensemble(nets=[on.model(name)]))
    on.use("base")
    r, u = day(env, pol, start_of(CHANGE_DAY), None, change)
    _save(path, [CHANGE_DAY], [r], [u])
    return job


FIXED = ["smpc", "smpc_informed"] + [f"{f}:24:{d}" for f in ("xfer", "act") for d in range(3)]


def _cached(net):
    """Rewards per day and block of the controllers that do not learn, from other_networks.py: {name: {day: [32]}}."""
    z, out = np.load(ps.CK / f"other_networks_{net}.npz"), {}
    for k in z.files:
        n, d = k.rsplit("|", 1)
        out.setdefault(n, {})[int(d)] = z[k][:-3]
    return out


def _holm(p):
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k])); out[k] = top
    return out


def test(workers=4):
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    first = [("stay", n, m, s) for m, s in ARMS for n in TEST]
    second = [("move", n, "careful", s) for n in TEST[1:] for s in range(3)] + [("base", n, f, 0) for n in TEST[1:] for f in FIXED]
    with Pool(workers, initializer=_test_init) as pool:
        for stage in (first, second):
            for i, j in enumerate(pool.imap_unordered(_test_job, stage)):
                print(f"{i + 1}/{len(stage)} {j} {time.time() - t0:.0f}s", flush=True)
    report()


def _load(kind, net, name, seed=0):
    z = np.load(CACHE / f"{kind}_{net}_{name.replace(':', '-')}_{seed}.npz")
    return {int(d): z["R"][i] for i, d in enumerate(z["days"])}, z["U"], json.loads(str(z["log"]))


def report():
    out, load = {"noise": NOISE, "window": WINDOW, "stay": {}, "change": {}}, np.array(json.loads((ps.REP / "packet_centre.json").read_text(encoding="utf-8"))["tile_load_mbps"])
    for net in TEST:
        fixed, res = _cached(net), {}
        runs = {m: [_load("stay", net, m, s) for mm, s in ARMS if mm == m] for m in ("careful", "bold", "canary")}
        for w, days in {"first_day": [45], **{k: list(v) for k, v in rt.WINS.items()}}.items():
            tab = {n: np.mean([fixed[n][d] for d in days], axis=0) for n in ("smpc", "smpc_informed", "mappo:0") if n in fixed}
            tab["mappo"] = np.mean([[fixed[f"mappo:{s}"][d] for d in days] for s in range(10)], axis=(0, 1)); tab.pop("mappo:0", None)
            tab["act:24"] = np.mean([[fixed[f"act:24:{s}"][d] for d in days] for s in range(3)], axis=(0, 1))
            for m, rs in runs.items():
                tab[m] = np.mean([[r[0][d].mean(axis=0) for d in days] for r in rs], axis=(0, 1))
            gain = float((tab["smpc_informed"] - tab["smpc"]).mean())
            pairs = [(m, b) for m in runs for b in ("smpc", "act:24", "smpc_informed", "mappo")] + [("bold", "careful"), ("canary", "careful"), ("act:24", "smpc"), ("smpc_informed", "smpc")]
            res[w] = {"reward": {k: round(float(v.mean()), 4) for k, v in tab.items()}, "informed_gain": round(gain, 5),
                      "share": {k: round(float((tab[k] - tab["smpc"]).mean()) / gain, 3) for k in ("act:24", *runs)},
                      "comparisons": rt.compare(tab, pairs), "worst_block": {k: round(float((tab[k] - tab["smpc"]).min()), 5) for k in ("act:24", *runs)},
                      "busy_quiet": {k: [round(float((tab[k] - tab["smpc"])[q].mean()), 5) for q in (load >= np.median(load), load < np.median(load))] for k in ("act:24", "smpc_informed", *runs)},
                      "per_block": {k: v.round(5).tolist() for k, v in tab.items()}}
        res["sla"] = {m: np.mean([r[1][:7] for r in rs], axis=(0, 1, 2)).round(4).tolist() for m, rs in runs.items()}
        res["models_day51"] = {m: [np.median(np.array(r[2][6])[i], axis=0).round(3).tolist() for r in rs[:1] for i in (0, 1)] for m, rs in runs.items()}
        out["stay"][net] = res
    for net in TEST[1:]:
        fixed, late = _cached(net), range(CHANGE_DAY + 1, LAST + 1)
        w = np.array([DAY - CHANGE_STEP] + [DAY] * len(late), float); w /= w.sum()
        groups = {"smpc": ["smpc"], "smpc_informed": ["smpc_informed"], "stale": [f"xfer:24:{d}" for d in range(3)], "fresh": [f"act:24:{d}" for d in range(3)]}
        tab, half = {}, {}
        for g, ns in groups.items():
            h = [_load("base", net, n)[0][CHANGE_DAY] for n in ns]
            half[g] = np.mean(h, axis=0)
            tab[g] = np.mean([np.tensordot(w, np.array([a[CHANGE_STEP:].mean(axis=0)] + [fixed[n][d] for d in late]), 1) for a, n in zip(h, ns)], axis=0)
        mv = [_load("move", net, "careful", s)[0] for s in range(3)]
        half["self"] = np.mean([r[CHANGE_DAY] for r in mv], axis=0)
        tab["self"] = np.mean([np.tensordot(w, np.array([r[CHANGE_DAY][CHANGE_STEP:].mean(axis=0)] + [r[d].mean(axis=0) for d in late]), 1) for r in mv], axis=0)
        gain = {g: np.array([v[CHANGE_STEP:].mean() - half["smpc"][CHANGE_STEP:].mean()] + [np.mean([r[d].mean() for r in src]) - fixed["smpc"][d].mean() for d in late])
                for g, v in half.items() if g != "smpc" for src in [mv if g == "self" else [fixed[k] for k in groups[g]]]}
        out["change"][net] = {"reward": {k: round(float(v.mean()), 4) for k, v in tab.items()},
                              "comparisons": rt.compare(tab, [("self", b) for b in ("stale", "smpc", "fresh", "smpc_informed")] + [("fresh", "stale"), ("stale", "smpc")]),
                              "hourly_day48": {k: v.mean(axis=1).reshape(-1, HOUR).mean(axis=1).round(5).tolist() for k, v in half.items()}, "per_block": {k: v.round(5).tolist() for k, v in tab.items()},
                              # described only, not among the questions of the protocol: the afternoon of the change, then days 49 to 51
                              "gain_by_day": {g: v.round(5).tolist() for g, v in gain.items()}}
    out["holm"] = {"stay_week_vs_plain": _holm({n: out["stay"][n]["week"]["comparisons"]["careful-smpc"]["p"] for n in TEST}),
                   "change_vs_stale": _holm({n: out["change"][n]["comparisons"]["self-stale"]["p"] for n in TEST[1:]})}
    (ps.REP / "self_correcting.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for net in TEST:
        for w in ("first_day", "week", "holiday"):
            x = out["stay"][net][w]
            print("==", net, w, x["reward"], "share", x["share"], "worst", x["worst_block"], "busy/quiet", x["busy_quiet"])
            print("   ", {k: (v["mean"], v["blocks_above"], float(f"{v['p']:.2g}")) for k, v in x["comparisons"].items()})
        print("   SLA", out["stay"][net]["sla"], "models", out["stay"][net]["models_day51"])
    for net, x in out["change"].items():
        print("== change to", net, x["reward"], {k: (v["mean"], v["blocks_above"], float(f"{v['p']:.2g}")) for k, v in x["comparisons"].items()})
    print("Holm", out["holm"])


if __name__ == "__main__":
    a = sys.argv
    n = int(a[2]) if len(a) > 2 else 4
    {"dev": lambda: dev(n), "test": lambda: test(n), "report": report}[a[1]]()
