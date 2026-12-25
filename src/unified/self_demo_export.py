"""Export the data behind the demo "Watch the twin correct itself" (demo/self_twin/index.html).

Everything on the page is a result of docs/Protocol_Self_Correcting_Twin.md or an exact replay of one of its runs:

  gains    reports/unified/self_correcting.json: hourly rewards of day 48, gains from noon of day 48 to day 51, shares on the held-out week.
           Days 45-47 (and all days if the network never changes) are day means over the 32 blocks from the caches of
           self_correcting.py and other_networks.py. The learner is the mean of its three noise seeds.
  twin     the learned k and c after every interval, from a replay of the `careful` runs with noise seed 0 (one process, one thread).
           The replay controls all 900 cells, because neighbouring cells interfere, but only three blocks are exported: the busiest,
           the 16th busiest and the quietest of the 32. It stops with an error unless the rewards of every block and interval and the
           k and c of every block at every midnight equal the ones cached by the test.
  truth    per network, slice and partition size the highest load at which the packet-level surface (packet_surface.PacketQoS) still
           meets the delay target and carries the traffic, and the simulated points it interpolates.

Run: python src/unified/self_demo_export.py    -> demo/self_twin/data.js (window.SELF), about two minutes and 1 GB of memory
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import marl_v2 as m  # noqa: E402
from unified import other_networks as on  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "demo" / "self_twin" / "data.js"
DAY, N_RB, NOON = sc.DAY, sc.N_RB, sc.CHANGE_STEP
DAYS, NETS = list(range(45, sc.LAST + 1)), sc.TEST[1:]


# ---------- replay ----------
def controller(L):
    """robust_twin.fast_smpc(self_correcting._Model(L)): the same arithmetic in the same order, with each table evaluated once per
    distinct (blocks, share) pair instead of once per candidate split. replay() checks that the results are identical."""
    smpc, p = ps._G["smpc"], ps._G["p"]
    n_of, level = ps.PacketQoS.blocks(smpc.CANDS).astype(int), np.rint(smpc.CANDS * 40).astype(int)
    pairs = [np.unique(np.stack([n_of[:, s], level[:, s]]), axis=1, return_inverse=True) for s in range(3)]
    pairs = [(a, np.ravel(i)) for a, i in pairs]

    def pol(env):
        cfg, cap, f, t = env.cfg, env.capacity_at(env.t), env.forecast[env.t].astype(np.float64), env.t
        w = cfg.w_sla * np.array(cfg.slice_weight)
        b = ((ps._C["base"] + t + 1) % DAY) * smpc.BLOCKS // DAY
        dS = np.maximum(f[None] + p["kappa"] * ps._C["mu"][t][None] * ps._C["Rp"][:, None, :, b], 0.0)
        tot = dS.sum(axis=-1)
        gain = np.where(tot > 0, cfg.w_served / np.maximum(tot, 1e-9), 0.0) - p["lam"] / cap[None]
        r = 0
        for s, (uniq, back) in enumerate(pairs):
            d, k, c, tab = dS[..., s], L.k[:, s], L.c[:, s], {}
            for n in np.unique(uniq[0]):
                share = n / N_RB * cap
                u = d / np.maximum(share, 1e-9)
                ok = (u < 1.0) & (n > 0) & (u * k * (1.0 + c / max(n, 1.0)) <= L.lim[s])
                tab[n] = (w[s] * np.where(d > 0, ok, True) + gain * np.minimum(d, share)).mean(axis=0)
            v = np.stack([tab[n] + -cfg.w_churn * 0.5 * np.abs(a / 40 - env.prev_action[:, s]) for n, a in uniq.T])
            r = r + v[back]
        return smpc.A4[r.argmax(axis=0)]
    return pol


def replay():
    """k and c of every block after every interval, [steps, 32, 3], for days 45-51 without a change and for day 48-51 with each change."""
    sc._test_init()
    env, px, T, t0 = ps._C["envs"]["packet"], ps._C["px"], ps.tiles(), time.time()

    def steps(L, pol, idx, net, trace, R, size=None):
        ps.PacketEnv.px = px[net]
        for _ in idx:
            _, r, _, _, info = env.step(pol(env))
            info["allocated_blocks"] = ps.PacketQoS.blocks(info["allocated_mbps"] / info["capacity_mbps"][:, None])
            L.observe(info, env.cfg)
            trace.append(np.stack(L.theta)); R.append(r[T].mean(axis=1))
            if size is not None:
                size.append(info["allocated_blocks"][T])

    def check(name, trace, R, days, first):
        """The replay must be the run that the test scored."""
        cached, _, log = sc._load(*name)
        for i, d in enumerate(days):
            if not (np.abs(np.array(R[i * DAY:(i + 1) * DAY]) - cached[d]).max() < 1e-6 and np.allclose(np.round(trace[(i + 1) * DAY - 1], 3), log[i + first])):
                raise SystemExit(f"replay of {name} differs from the cached run on day {d}")
        print(f"{name}: {len(days)} days identical to the cached run, {time.time() - t0:.0f}s", flush=True)

    out, L = {}, sc.Learner(ps.tiles(), "careful", 0)
    pol, trace, R, size = controller(L), [], [], []
    for d in DAYS:
        if d == sc.CHANGE_DAY:
            hist = np.array(L.hist)
        env.reset(start=sc.start_of(d)); env.t_end = env.t + DAY
        steps(L, pol, range(DAY), "base", trace, R, size)
    check(("stay", "base", "careful", 0), trace, R, DAYS, 0)
    out["base"], size = np.array(trace), np.median(np.array(size), axis=(0, 2))
    if not np.array_equal(hist, np.load(sc.CACHE / "state_0.npz")["hist"]):
        raise SystemExit("the learner's memory at the end of day 47 differs from the cached one")
    L = sc.Learner(ps.tiles(), "careful", 10)                         # as in self_correcting._test_job, kind `move`
    for e in hist:
        L.hist.append(e); L.err += e
    L.steps = 3 * DAY
    L.refit()
    morning, R0 = [], []
    env.reset(start=sc.start_of(sc.CHANGE_DAY)); env.t_end = env.t + DAY
    steps(L, controller(L), range(NOON), "base", morning, R0)
    noon = env.t, env.load.copy(), env.prev_action.copy(), env.prev_ok.copy()
    for net in NETS:
        A, trace, R = copy.deepcopy(L), list(morning), list(R0)
        pol = controller(A)
        env.t, env.load, env.prev_action, env.prev_ok = noon
        env.t_end = env.t + DAY - NOON
        steps(A, pol, range(NOON, DAY), net, trace, R)
        for d in range(sc.CHANGE_DAY + 1, sc.LAST + 1):
            env.reset(start=sc.start_of(d)); env.t_end = env.t + DAY
            steps(A, pol, range(DAY), net, trace, R)
        check(("move", net, "careful", 0), trace, R, range(sc.CHANGE_DAY, sc.LAST + 1), 0)
        out[net] = np.array(trace)
    return out, size


def changes(k, c):
    """[steps] arrays as a list of [first step after which it holds, k, c]; step 0 is the uncorrected twin."""
    out = [[0, 1.0, 0.0]]
    for i, (a, b) in enumerate(zip(k, c)):
        a, b = round(float(a), 4), round(float(b), 4)
        if [a, b] != out[-1][1:]:
            out.append([i + 1, a, b])
    return out


# ---------- gains, shares and truth from the stored results ----------
def gains(rep):
    """Per network a list of periods [first step, last step + 1, {controller: gain over the uncorrected twin}], steps counted from day 45."""
    r5, fixed = lambda x: round(float(x), 5), sc._cached("base")
    stay = [sc._load("stay", "base", "careful", s)[0] for s in range(3)]
    act = [f"act:24:{i}" for i in range(3)]

    def whole_day(d):
        ref = fixed["smpc"][d].mean()
        return {"self": r5(np.mean([x[d].mean() for x in stay]) - ref), "old": r5(np.mean([fixed[a][d].mean() for a in act]) - ref), "full": r5(fixed["smpc_informed"][d].mean() - ref)}
    span = lambda d: [(d - DAYS[0]) * DAY, (d - DAYS[0] + 1) * DAY]
    out = {"base": [[*span(d), whole_day(d)] for d in DAYS]}
    names = {"self": "self", "old": "stale", "new": "fresh", "full": "smpc_informed"}
    for net in NETS:
        x, a = rep["change"][net], span(sc.CHANGE_DAY)[0]
        h, g = x["hourly_day48"], x["gain_by_day"]
        rows = [[*span(d), whole_day(d)] for d in DAYS if d < sc.CHANGE_DAY]
        for i in range(24):                                          # before noon the 24 new points do not exist yet
            rows.append([a + i * sc.HOUR, a + (i + 1) * sc.HOUR, {k: r5(h[v][i] - h["smpc"][i]) for k, v in names.items() if k != "new" or i >= 12}])
        for k, v in names.items():
            assert abs(np.mean([q[2][k] for q in rows[-12:]]) - g[v][0]) < 2e-5, (net, k)          # hours and half day agree
        rows += [[*span(sc.CHANGE_DAY + j), {k: g[v][j] for k, v in names.items()}] for j in range(1, 4)]
        out[net] = rows
    return out


def truth():
    """Highest load that the packet-level surface accepts, per slice and 1..51 blocks (at most 1 = full), and its simulated points."""
    out, rho, n = {}, np.arange(1, 1001) / 1000, np.arange(1.0, N_RB + 1)
    from unified.env import ModelConfig
    for net in sc.TEST:
        on.use(net)
        nn = np.broadcast_to(n[:, None, None], (N_RB, len(rho), 3))
        ok = ps.PacketQoS().at_blocks(rho[None, :, None] * nn, nn, np.full((N_RB, len(rho)), float(N_RB)), ModelConfig())["sla_ok"]
        assert (np.diff(ok.astype(int), axis=1) <= 0).all()            # one limit per size: every load below it is fine, every load above it is not
        lim = ok.sum(axis=1) / 1000                                   # [51, 3]
        out[net] = {"limit": [lim[:, s].tolist() for s in range(3)], "points": [[[int(a), round(float(b), 2), int(c)] for a, b, c in p] for p in rt.measured_points()]}
        out[net]["limit"][0][0] = None                                # eMBB on a single block was not simulated
    on.use("base")
    return out


def main():
    assert m.CACHE.exists() and ps.CENTRE.exists(), "the cached demand is missing"        # never rebuild it from the raw data here
    t0, rep = time.time(), json.loads((ps.REP / "self_correcting.json").read_text(encoding="utf-8"))
    data = {"day0": DAYS[0], "steps_per_day": DAY, "change": (sc.CHANGE_DAY - DAYS[0]) * DAY + NOON, "noise": rep["noise"], "window": rep["window"],
            "plain_limit": [round(float(x), 4) for x in rt.load_limits()], "gain": gains(rep), "truth": truth()}
    data["week"] = {n: {**{k: rep["stay"][n]["week"]["share"][v] for k, v in (("self", "careful"), ("new", "act:24"))},
                        "gain": rep["stay"][n]["week"]["comparisons"]["careful-smpc"]["mean"], "above": rep["stay"][n]["week"]["comparisons"]["careful-smpc"]["blocks_above"],
                        "vs_new": rep["stay"][n]["week"]["comparisons"]["careful-act:24"]["mean"], "worst": rep["stay"][n]["week"]["worst_block"]["careful"]} for n in sc.TEST}
    trace, size = replay()
    load, order = np.array(ps.tile_load()), np.argsort(-np.array(ps.tile_load()), kind="stable")
    data["blocks"] = []
    for label, rank in (("busiest", 1), ("middle", 16), ("quietest", 32)):
        b = int(order[rank - 1])
        kc = lambda x: [changes(x[:, 0, b, s], x[:, 1, b, s]) for s in range(3)]
        twin = {"base": kc(trace["base"])}
        for net in NETS:
            twin[net] = kc(np.concatenate([trace["base"][:3 * DAY], trace[net]]))
        data["blocks"].append({"id": label, "rank": rank, "load": round(float(load[b]), 1), "size": [int(x) for x in size[b]], "twin": twin})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("// Written by src/unified/self_demo_export.py. Do not edit.\nwindow.SELF=" + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} KB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
