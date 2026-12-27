"""Do the controller rankings survive when the network answers with packet-level QoS instead of the twin's own formula?

Every controller of the papers is scored by the calibrated surrogate of env.py, which is also the model inside the MPC and
inside the digital-twin gate. That favours them. Here the network's response is replaced by delays measured packet by
packet in Simu5G, while every controller and the gate keep the surrogate they were built on.

Surface. With hard slicing, a slice that owns n resource blocks behaves like a cell of n resource blocks. Each partition
is simulated on its own (slicesurface.ini: one NR gNodeB, 30 kHz subcarriers, 51 blocks = a 20 MHz carrier, proportional
fair, Poisson downlink arrivals) for three traffic classes, partition sizes n and offered loads rho:
  eMBB   1000-byte packets to 10 UEs      URLLC  200-byte packets to 10 UEs      mMTC  100-byte packets to 30 UEs
giving the 50th and 95th percentile delay and the throughput. Unlike the surrogate, which depends on utilisation only,
the measured delay also depends on n: a small partition serialises a packet over several slots and pools few packets.

Mapping. The twin's nominal cell (100 Mbps) is the simulated 51-block cell, so one block carries 100/51 twin-Mbps, scaled by
the cell's current capacity (interference, faults). Shares are rounded to whole blocks (largest remainder).

SLA (fixed before any controller was scored): p95 delay within the slice's target (50 / 5 / 100 ms) and at least 99% of the
demand carried. The surrogate's jitter target and 1e-5 loss target are not used, because a run of a few thousand packets
cannot resolve them.

Run: python src/unified/packet_surface.py jobs <jobs.txt>              write the simulation job list
     python src/unified/packet_surface.py build <points.jsonl>         -> reports/unified/packet_surface.json
     python src/unified/packet_surface.py report [workers]             -> reports/unified/packet_control.json
     python src/unified/packet_surface.py finetune <seed>              -> data/processed/unified/packet_mappo_<seed>.pt
     python src/unified/packet_surface.py centre [workers]             -> reports/unified/packet_centre.json
     python src/unified/packet_surface.py gate                         -> reports/unified/packet_gate.json
     python src/unified/packet_surface.py why [workers]                -> reports/unified/packet_why.json

centre is a spatial replication: every controller unchanged on the 900 central cells for the 16 test days, under the
surrogate and under the packet-level surface. The unit is the place, not the day: the 5x5 tiles of the 30x30 area that
share no cell with the 25 training cells, so none of them was used to train, tune or select any controller.
gate repeats the decision audit of gate_eval.py with the packet-level outcome as the truth: the gate still predicts with
the surrogate, so its errors now include the twin's own model error.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified.env import ModelConfig  # noqa: E402
from unified.marl_v2_events import EventEnv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "unified"
CK = ROOT / "data" / "processed" / "unified"
SURFACE = REP / "packet_surface.json"
DAY = m.DAY
N_RB = 51
RATE_RB = 2.243                       # Mbps one block carries in Simu5G with 1000-byte packets (114.4 Mbps / 51)
CLASSES = {"embb": (1000, 10, 1e9), "urllc": (200, 10, 50.0), "mmtc": (100, 30, 30.0)}      # packet bytes, UEs, highest load simulated
RBS = (1, 2, 3, 4, 6, 9, 13, 19, 27, 37, 51)
RHOS = (0.05, 0.15, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0, 1.15)
SEEDS = (0, 1, 2)


# ---------- surface ----------
def jobs(path):
    rows = []
    for c, (msg, ues, top) in CLASSES.items():
        for n in RBS:
            for rho in RHOS:
                r = rho * n * RATE_RB
                if r > top or (c, n) == ("embb", 1):       # Simu5G loses 1000-byte packets on a single block; see PacketQoS
                    continue
                sim = round(min(max(1500 / (r * 1e6 / 8 / msg), 1.0), 10) + 0.5, 2)
                rows += [f"{c} {n} {msg} {ues} {r:.4f} {s} {sim}" for s in SEEDS]
    random.Random(0).shuffle(rows)
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), "jobs")


def build(path):
    pts = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        if "p95_ms" in j["r"]:
            rho = min(RHOS, key=lambda x: abs(x - j["r"]["offered_mbps"] / j["n"] / RATE_RB))
            pts.setdefault((j["cls"], j["n"], rho), []).append(j["r"])
    out = {"n_rb": N_RB, "rate_per_rb_mbps": RATE_RB, "rbs": RBS, "rhos": RHOS, "classes": {}}
    for c, (msg, ues, _) in CLASSES.items():
        p50, p95, carried, runs = [], [], [], 0
        for n in RBS:
            a, b, k = [], [], []
            for rho in RHOS:
                g = pts.get((c, n, rho), [])
                runs += len(g)
                a.append(float(np.exp(np.mean([np.log(x["p50_ms"]) for x in g]))) if g else None)
                b.append(float(np.exp(np.mean([np.log(x["p95_ms"]) for x in g]))) if g else None)
                k.append(float(np.mean([x["received_mbps"] for x in g]) / (n * RATE_RB)) if g else None)
            p50.append(a); p95.append(b); carried.append(k)
        out["classes"][c] = {"packet_bytes": msg, "ues": ues, "p50_ms": p50, "p95_ms": p95, "carried": carried, "runs": runs}
    SURFACE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c, v in out["classes"].items():
        print(c, "p95 [ms], rows = blocks, columns = load", RHOS)
        for n, row, k in zip(RBS, v["p95_ms"], v["carried"]):
            print(f"  {n:3d}", " ".join("     -" if x is None else f"{x:6.1f}" for x in row), "  max carried", round(max((x for x in k if x), default=0.0), 2))


class PacketQoS:
    """The measured surface as a drop-in for env.qos: arrays [..., N, 3], cap [N]."""

    def __init__(self):
        s = json.loads(SURFACE.read_text(encoding="utf-8"))
        self.rho, self.ln = np.array(s["rhos"]), np.log(np.array(s["rbs"], float))
        self.p95, self.p50, self.kmax = [], [], []
        for c in CLASSES:
            v = s["classes"][c]
            for key, dst in (("p95_ms", self.p95), ("p50_ms", self.p50)):
                a = np.array([[np.nan if x is None else np.log(x) for x in r] for r in v[key]])
                if np.isnan(a[0]).all():                 # eMBB on one block (not simulated): twice the two-block delay
                    a[0] = a[1] + np.log(2.0)
                for i in range(1, len(a)):               # loads not simulated for a large partition: the next smaller partition's value
                    miss = np.isnan(a[i])
                    a[i, miss] = a[i - 1, miss]
                dst.append(a)
            k = np.array([np.nan if v["p95_ms"][i][-1] is None else max(v["carried"][i]) for i in range(len(s["rbs"]))])
            k[0] = k[1] if np.isnan(k[0]) else k[0]
            for i in range(1, len(k)):
                k[i] = k[i - 1] if np.isnan(k[i]) else k[i]
            self.kmax.append(k)

    @staticmethod
    def blocks(share):
        """Shares [..., N, 3] (the rest is idle) to whole blocks by largest remainder."""
        full = np.concatenate([share, np.maximum(1.0 - share.sum(axis=-1, keepdims=True), 0.0)], axis=-1) * N_RB
        base = np.floor(full + 1e-9)
        left = np.rint(N_RB - base.sum(axis=-1)).astype(int)
        order = np.argsort(np.argsort(-(full - base), axis=-1, kind="stable"), axis=-1, kind="stable")
        return (base + (order < left[..., None]))[..., :3]

    def _look(self, tab, n, rho):
        x = np.interp(np.log(np.maximum(n, 1.0)), self.ln, np.arange(len(self.ln)))
        y = np.interp(rho, self.rho, np.arange(len(self.rho)))
        i, j = np.minimum(x.astype(int), len(self.ln) - 2), np.minimum(y.astype(int), len(self.rho) - 2)
        u, w = x - i, y - j
        return np.exp((1 - u) * ((1 - w) * tab[i, j] + w * tab[i, j + 1]) + u * ((1 - w) * tab[i + 1, j] + w * tab[i + 1, j + 1]))

    def __call__(self, demand, allocated, cap, cfg):
        return self.at_blocks(demand, self.blocks(np.clip(allocated / np.maximum(cap, 1e-9)[..., None], 0.0, 1.0)), cap, cfg)

    def at_blocks(self, demand, n, cap, cfg):
        """QoS of slices that own n whole blocks."""
        demand = np.asarray(demand, float)
        alloc = n / N_RB * cap[..., None]
        rho = np.where(demand > 0, demand / np.maximum(alloc, 1e-9), 0.0)
        p95, p50, kap = np.empty_like(rho), np.empty_like(rho), np.empty_like(rho)
        for c in range(3):
            p95[..., c] = self._look(self.p95[c], n[..., c], rho[..., c])
            p50[..., c] = self._look(self.p50[c], n[..., c], rho[..., c])
            kap[..., c] = np.interp(np.log(np.maximum(n[..., c], 1.0)), self.ln, self.kmax[c])
        served = np.minimum(demand, np.minimum(kap, 1.0) * alloc)
        ok = (p95 <= np.array(cfg.target_latency_ms)) & (served >= 0.99 * demand) & (rho <= self.rho[-1])
        ok = np.where(demand > 0, ok, True)
        loss = np.where(demand > 0, 1.0 - served / np.maximum(demand, 1e-9), 0.0)
        return {"utilisation": rho, "served": served, "latency_p50_ms": p50, "latency_p95_ms": p95, "jitter_ms": p95 - p50, "loss": loss, "sla_ok": ok}


class PacketEnv(EventEnv):
    """EventEnv whose outcome (QoS, SLA, reward, load) comes from the packet-level surface."""
    px = None

    def step(self, action):
        if PacketEnv.px is None:
            PacketEnv.px = PacketQoS()
        cap, keep = self.capacity_at(self.t + 1), envmod.qos
        envmod.qos = lambda d, alloc, cfg, rng=None: PacketEnv.px(d, alloc, cap, cfg)
        try:
            return super().step(action)
        finally:
            envmod.qos = keep


def informed(module, policy):
    """Run an optimiser (or gate) of `module` with the packet-level surface as its internal model."""
    def pol(env, obs):
        px, keep, cap = PacketEnv.px or PacketQoS(), module.qos, env.capacity_at(env.t)
        module.qos = lambda d, alloc, cfg, rng=None: px(d, alloc, cap, cfg)
        try:
            return policy(env, obs)
        finally:
            module.qos = keep
    return pol


# ---------- evaluation ----------
_G = {}


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from unified import smpc
    from unified import smpc_distill as sd
    D, F, pl, p = sd.setup()
    a = 45 * DAY - 1
    env = lambda x, y, ev=False: PacketEnv(D[x:y], m.nbrs(), ModelConfig(), episode_len=36, forecast=F[x:y], cap_obs=False, events=ev, p_event=1.0)
    _G.update(D=D, F=F, pl=pl, p=p, smpc=smpc, env=env,
              wins={"week": (env(a, 52 * DAY), a, 7), "holiday": (env(52 * DAY - 1, 61 * DAY), 52 * DAY - 1, 9), "events": (env(a, 52 * DAY, True), a, 28)})


def rule(util, source="forecast"):
    """The headroom rule with targets util = (URLLC, mMTC) or (URLLC, mMTC, min_blocks): the third entry reserves that many
    whole blocks for every slice, as an operator would, so that a small share is not rounded away on a real carrier."""
    def pol(env, obs):
        envmod.HEADROOM_UTILISATION = (0.65, *util[:2])
        try:
            a = envmod.headroom(env, obs, source)
        finally:
            envmod.HEADROOM_UTILISATION = (0.65, 0.50, 0.65)
        if len(util) > 2 and util[2]:
            a[:, :3] = np.maximum(a[:, :3], util[2] / N_RB)
            a = a / a.sum(axis=1, keepdims=True)
        return a
    return pol


def make(name, base, retuned=None):
    """The policy called `name` for a window that starts at absolute interval `base`."""
    from unified import combined, marl_v2_gate, mpc_baseline, smpc_distill
    from unified.marl_v2_safe import load as safe_load
    from unified.residual_plus import _ppo
    from unified.whatif import gated
    z, pl, p, smpc = np.zeros((25, 25)), _G["pl"], _G["p"], _G["smpc"]
    fam, _, seed = name.partition(":")
    if fam == "equal":
        return envmod.equal_split
    if fam == "rule_default":
        return rule((0.50, 0.65))
    if fam == "rule_tuned":
        return rule((0.40, 0.40))
    if fam == "rule_block":
        return rule((0.40, 0.40, 1))
    if fam == "rule_retuned":
        return rule(tuple(retuned))
    mp = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    if fam == "mpc":
        return mpc_baseline.mpc_policy("forecast", mp)
    if fam == "mpc_informed":
        return informed(mpc_baseline, mpc_baseline.mpc_policy("forecast", mp))
    if fam == "bound":
        return informed(mpc_baseline, mpc_baseline.mpc_policy("oracle", {"m_e": 0.0, "m_u": 0.0, "m_m": 0.0, "lam": 0.0}))
    if fam == "smpc":
        return smpc.smpc_policy(pl, p, base)
    if fam == "smpc_informed":
        return informed(smpc, smpc.smpc_policy(pl, p, base))
    mappo = CK / f"marl_v2_ppo_mappo_{seed}.pt"
    if fam == "mappo":
        return _ppo(mappo, z)
    if fam == "mappo_ft":
        return _ppo(CK / f"packet_mappo_{seed}.pt", z)
    if fam == "mappo_gate":
        return gated(_ppo(mappo, z))
    if fam == "mappo_gate_informed":
        return informed(marl_v2_gate, gated(_ppo(mappo, z)))
    if fam == "res":
        return safe_load(CK / f"marl_v2_safe_res_{seed}.pt", z)[0]
    if fam == "mixft":
        return smpc_distill.with_mu(smpc_distill.actor_policy(CK / f"smpc_distill_mixft_{seed}.pt")[0], pl.mu, base)
    q = combined.load(CK / f"combined_one_{seed}.pt")
    pol = combined.wrap(q[0], q[1], pl.mu, base)
    return gated(pol) if fam == "one_gate" else pol


def rollout(env, pol, start, steps):
    obs = env.reset(start=start)
    env.t_end = min(start + steps, env.T - 1)
    R, OK, done = [], [], False
    while not done:
        obs, r, _, done, info = env.step(pol(env, obs))
        R.append(r.mean()); OK.append(info["sla_ok"])
    return float(np.mean(R)), np.mean(OK, axis=(0, 1))


def _job(job):
    name, retuned = job
    t0, out = time.time(), {}
    for w, (env, base, n) in _G["wins"].items():
        pol = make(name, base, retuned)
        env.ev_rng = np.random.default_rng(777)
        rows = [rollout(env, pol, 1 + 36 * k, 36) if w == "events" else rollout(env, pol, DAY * k + 1, DAY) for k in range(n)]
        out[w] = {"reward": float(np.mean([x[0] for x in rows])), "sla": np.mean([x[1] for x in rows], axis=0).round(4).tolist(),
                  "per": [round(x[0], 4) for x in rows]}
    print(name, {w: round(v["reward"], 4) for w, v in out.items()}, out["week"]["sla"], f"{time.time() - t0:.0f}s", flush=True)
    return name, out


def _tune(util):
    """The rule's two targets on the packet-level network, on the training days used for the original tuning."""
    env = _G.setdefault("train", _G["env"](0, 41 * DAY))
    return util, float(np.mean([rollout(env, rule(util), d * DAY, DAY - 2)[0] for d in range(1, 41, 3)]))


def finetune(seed, episodes=4000):
    """MAPPO's trained actor adapted to the packet-level network by further MAPPO episodes on the training days: the learner's
    counterpart of giving the optimisers the packet-level model. Checkpoint on validation days 41-44, the start included."""
    import copy

    import torch
    from unified.marl_v2_ppo import EP_PER_UPDATE, PPO, VAL_EVERY
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    D, F = m.build_data()
    a, b = m.TRAIN_DAYS[0] * DAY, m.TRAIN_DAYS[1] * DAY
    kw = dict(cap_obs=False, events=False, episode_len=36)
    env = PacketEnv(D[a:b], m.nbrs(), ModelConfig(), start_range=(0, b - a - 41), forecast=F[a:b], seed=seed, **kw)
    val = PacketEnv(D[41 * DAY - 1:45 * DAY], m.nbrs(), ModelConfig(), forecast=F[41 * DAY - 1:45 * DAY], **kw)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    agent.actor.load_state_dict(torch.load(CK / f"marl_v2_ppo_mappo_{seed}.pt", weights_only=False)["actor"])
    with torch.no_grad():
        agent.actor.log_std.fill_(-1.5)
    score = lambda: float(np.mean([rollout(val, agent.policy, DAY * i + 1, DAY)[0] for i in range(4)]))
    best, t0 = score(), time.time()
    state, curve = copy.deepcopy(agent.actor.state_dict()), [(0, round(best, 4))]
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            v = score()
            curve.append((ep + EP_PER_UPDATE, round(v, 4)))
            if v > best:
                best, state = v, copy.deepcopy(agent.actor.state_dict())
            print(f"seed {seed} ep {ep + EP_PER_UPDATE}: val {v:.4f} (best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim}, CK / f"packet_mappo_{seed}.pt")
    print("saved", seed, flush=True)


def report(workers=12):
    t0 = time.time()
    if len(sys.argv) > 3:                                     # report <workers> <family,...>: score only these and merge them into the file
        old = json.loads((REP / "packet_control.json").read_text(encoding="utf-8"))
        with Pool(workers, initializer=_init) as pool:
            names = [n if n in NO_SEED else f"{n}:{s}" for n in sys.argv[3].split(",") for s in ([0] if n in NO_SEED else range(10))]
            old["runs"].update(pool.map(_job, [(n, old["retuned_targets"]) for n in names], chunksize=1))
        write_report(old["retuned_targets"], old["retuned_train_reward"], old["runs"], old["seconds"])
        return
    grid = [(u, v, k) for u in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7) for k in (0, 1, 2)]
    with Pool(workers, initializer=_init) as pool:
        tuned = pool.map(_tune, grid, chunksize=2)
        best = max(tuned, key=lambda x: x[1])
        print("rule re-tuned on the packet-level network:", best, flush=True)
        names = ["equal", "rule_default", "rule_tuned", "rule_block", "rule_retuned", "mpc", "mpc_informed", "smpc", "smpc_informed", "bound"]
        names += [f"{f}:{s}" for f in ("mappo", "res", "mixft", "one", "mappo_gate", "one_gate", "mappo_gate_informed") for s in range(10)]
        if all((CK / f"packet_mappo_{s}.pt").exists() for s in range(10)):
            names += [f"mappo_ft:{s}" for s in range(10)]
        names.sort(key=lambda n: "smpc" not in n)                 # the slow ones first
        res = dict(pool.map(_job, [(n, best[0]) for n in names], chunksize=1))
    write_report(best[0], best[1], res, time.time() - t0)


NO_SEED = ("equal", "rule_default", "rule_tuned", "rule_block", "rule_retuned", "mpc", "mpc_informed", "smpc", "smpc_informed", "bound")


def write_report(targets, train_reward, res, seconds):
    fams = {}
    for n, r in res.items():
        fams.setdefault(n.partition(":")[0], []).append(r)
    from scipy import stats
    summary = {}
    for f, rs in fams.items():
        summary[f] = {"seeds": len(rs)}
        for w in ("week", "holiday", "events"):
            x = np.array([r[w]["reward"] for r in rs])
            ci = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
            summary[f][w] = {"reward": round(float(x.mean()), 4), "ci95": round(ci, 4), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4),
                             "sla": np.mean([r[w]["sla"] for r in rs], axis=0).round(4).tolist()}
    out = {"retuned_targets": targets, "retuned_train_reward": round(train_reward, 4), "summary": summary, "runs": res, "seconds": round(seconds)}
    (REP / "packet_control.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for f, s in sorted(summary.items(), key=lambda kv: -kv[1]["week"]["reward"]):
        print(f"{f:20s}", " ".join(f"{w} {s[w]['reward']:.4f}+-{s[w]['ci95']:.4f}" for w in ("week", "holiday", "events")), s["week"]["sla"])


# ---------- spatial replication on the 900 central cells ----------
CENTRE = CK / "packet_centre_data.npz"
CENTRE_DAYS = (45, 61)
_C = {}


def centre_data():
    """Demand and TGNN forecast of the 900 central cells for days 44-60, index 0 = the last interval of day 43 (cached)."""
    if not CENTRE.exists():
        from unified import city_control as cc
        from unified.whatif import CELLS
        cc.D0, cc.D1 = CENTRE_DAYS[0] - 1, CENTRE_DAYS[1]
        e = cc.build_env()
        np.savez_compressed(CENTRE, demand=e.demand[:, CELLS], forecast=e.forecast[:, CELLS])
    z = np.load(CENTRE)
    return z["demand"], z["forecast"]


def _centre_init():
    _init()
    from unified.whatif import NB
    D, F = centre_data()
    smpc, pl = _G["smpc"], _G["pl"]
    a, b = smpc.VAL
    ts = np.arange(a * DAY, b * DAY - 1)                    # residual quantiles pooled over the 25 training cells, as in smpc.city
    res = np.stack([(_G["D"][t + 1] - pl.fh(t, 1)) / pl.mu[t] for t in ts])
    blk = ((ts + 1) % DAY) * smpc.BLOCKS // DAY
    Rp = np.stack([np.quantile(res[blk == k].reshape(-1, 3), smpc.LEVELS, axis=0) for k in range(smpc.BLOCKS)], axis=-1)
    kw = dict(episode_len=DAY, forecast=F, cap_obs=False, events=False)
    _C.update(mu=smpc.trailing_mean(F), Rp=Rp, base=(CENTRE_DAYS[0] - 1) * DAY - 1,
              envs={"packet": PacketEnv(D, NB, ModelConfig(), **kw), "surrogate": EventEnv(D, NB, ModelConfig(), **kw)})


def separable_stage(dS, cap, lam, cfg, px=None):
    """smpc.stage for any number of cells. The stage reward is a sum over slices, so each slice is evaluated once per share
    level (or, with the packet-level model px, per number of blocks) instead of once per candidate split. [K, N]"""
    cands = _G["smpc"].CANDS
    if px is None:
        idx, L = np.rint(cands * 40).astype(int), 41
        d = np.broadcast_to(dS[None], (L, *dS.shape))
        q = envmod.qos(d, np.broadcast_to((np.arange(L) / 40)[:, None, None, None] * cap[None, None, :, None], d.shape), cfg)
    else:
        idx, L = px.blocks(cands).astype(int), N_RB + 1
        d = np.broadcast_to(dS[None], (L, *dS.shape))
        q = px.at_blocks(d, np.broadcast_to(np.arange(L, dtype=float)[:, None, None, None], d.shape), cap, cfg)
    tot = dS.sum(axis=-1)
    v = cfg.w_sla * np.array(cfg.slice_weight) * q["sla_ok"] - lam * q["served"] / cap[None, None, :, None]
    v = (v + np.where(tot > 0, cfg.w_served / np.maximum(tot, 1e-9), 0.0)[None, :, :, None] * q["served"]).mean(axis=1)      # [L, N, 3]
    return sum(v[idx[:, c], :, c] for c in range(3)) + cfg.w_served * (tot <= 0).mean(axis=0)[None]


def optimiser(kind, use_surface):
    """The MPC, the one-step stochastic MPC or the perfect-information bound for any number of cells, on either internal model."""
    smpc, p = _G["smpc"], _G["p"]
    mp = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    margin = 1.0 + np.array([mp["m_e"], mp["m_u"], mp["m_m"]])
    px = PacketQoS() if use_surface else None

    def pol(env, obs):
        cap, f, lam = env.capacity_at(env.t), env.forecast[env.t].astype(np.float64), mp["lam"]
        if kind == "mpc":
            dS = (f * margin)[None]
        elif kind == "smpc":
            b, lam = ((_C["base"] + env.t + 1) % DAY) * smpc.BLOCKS // DAY, p["lam"]
            dS = np.maximum(f[None] + p["kappa"] * _C["mu"][env.t][None] * _C["Rp"][:, None, :, b], 0.0)
        else:
            dS, lam = env.demand[env.t + 1][None].astype(np.float64), 0.0
        r = separable_stage(dS, cap, lam, env.cfg, px)
        c0 = 0.5 * np.abs(smpc.CANDS[:, None, :] - env.prev_action[None, :, :3]).sum(axis=2) + 0.5 * env.prev_action[None, :, 3]
        return smpc.A4[(r - env.cfg.w_churn * c0).argmax(axis=0)]
    return pol


def _centre_job(job):
    name, net, d, retuned = job
    fam = name.partition(":")[0]
    opt = {"mpc": ("mpc", False), "mpc_informed": ("mpc", True), "smpc": ("smpc", False), "smpc_informed": ("smpc", True), "bound": ("bound", net == "packet")}
    keep = _G["pl"].mu
    try:
        _G["pl"].mu = _C["mu"]                              # the actors that read the recent traffic level index it from the env's start
        pol = optimiser(*opt[fam]) if fam in opt else make(name, 0, retuned)
        env = _C["envs"][net]
        obs = env.reset(start=(d - CENTRE_DAYS[0] + 1) * DAY + 1)
        env.t_end = env.t + DAY
        R, U = np.zeros(env.N), np.zeros((env.N, 3))
        for _ in range(DAY):
            obs, r, _, _, info = env.step(pol(env, obs))
            R += r / DAY; U += info["sla_ok"] / DAY
    finally:
        _G["pl"].mu = keep
    return name, net, d, R.astype(np.float32), U.astype(np.float32)


def tiles():
    """Index of each clean 5x5 tile's cells in the 30x30 area: tiles without any of the 25 training cells."""
    from unified.data import block_cells
    from unified.whatif import LOCAL, SIDE
    used = {LOCAL[c - 1] for c in block_cells(5)}
    out = []
    for r in range(0, SIDE, 5):
        for c in range(0, SIDE, 5):
            ix = [(r + i) * SIDE + c + j for i in range(5) for j in range(5)]
            if not used & set(ix):
                out.append(ix)
    return np.array(out)


def tile_load():
    """Mean demand per cell [Mbps] of each clean tile over the held-out week."""
    a = (45 - CENTRE_DAYS[0] + 1) * DAY + 1
    return centre_data()[0][a:a + 7 * DAY].sum(-1).mean(0)[tiles()].mean(1).round(3).tolist()


def centre(workers=12):
    from scipy import stats
    t0 = time.time()
    centre_data()
    ret = json.loads((REP / "packet_control.json").read_text(encoding="utf-8"))["retuned_targets"]
    names = ["equal", "rule_default", "rule_tuned", "rule_block", "rule_retuned", "mpc", "mpc_informed", "smpc", "smpc_informed", "bound"]
    names += [f"{f}:{s}" for f in ("mappo", "res", "mixft", "one", "mappo_gate", "one_gate", "mappo_ft") for s in range(10)]
    only_packet = {"rule_retuned", "mpc_informed", "smpc_informed", "mappo_ft"}
    jobs_ = [(n, net, d, ret) for n in names for net in ("packet", "surrogate") for d in range(*CENTRE_DAYS) if net == "packet" or n.partition(":")[0] not in only_packet]
    jobs_.sort(key=lambda j: ("smpc" not in j[0], "mpc" not in j[0] and j[0] != "bound"))
    acc = {}
    with Pool(workers, initializer=_centre_init) as pool:
        for k, (n, net, d, R, U) in enumerate(pool.imap_unordered(_centre_job, jobs_, chunksize=1)):
            acc[n, net, d] = (R, U)
            if k % 100 == 0:
                print(f"{k}/{len(jobs_)} {time.time() - t0:.0f}s", flush=True)
    T = tiles()
    wins = {"week": range(45, 52), "holiday": range(52, 61)}
    fams = list(dict.fromkeys(n.partition(":")[0] for n in names))
    out = {"tiles": len(T), "cells": 900, "tile_load_mbps": tile_load(), "summary": {}, "per_tile": {}}
    for net in ("packet", "surrogate"):
        for w, days in wins.items():
            tab = {}
            for f in fams:
                ms = [n for n in names if n.partition(":")[0] == f]
                if (ms[0], net, 45) not in acc:
                    continue
                R = np.array([np.mean([acc[n, net, d][0] for d in days], axis=0) for n in ms])          # [seeds, 900]
                U = np.array([np.mean([acc[n, net, d][1] for d in days], axis=0) for n in ms])
                tab[f] = R[:, T].mean(axis=(0, 2))                                                        # [tiles]
                out["summary"].setdefault(net, {}).setdefault(w, {})[f] = {
                    "reward_clean_tiles": round(float(tab[f].mean()), 4), "reward_900": round(float(R.mean()), 4), "seeds": len(ms),
                    "seed_sd": round(float(R[:, T].mean(axis=(1, 2)).std(ddof=1)), 4) if len(ms) > 1 else 0.0,
                    "sla_clean_tiles": U[:, T].mean(axis=(0, 1, 2)).round(4).tolist()}
            out["per_tile"].setdefault(net, {})[w] = {f: x.round(5).tolist() for f, x in tab.items()}
    comp = {}
    for net in ("packet", "surrogate"):
        for w in wins:
            tab = {f: np.array(x) for f, x in out["per_tile"][net][w].items()}
            for a, b in (("mappo", "rule_tuned"), ("mappo", "mpc"), ("mappo", "smpc"), ("res", "rule_tuned"), ("res", "mappo"), ("res", "smpc"),
                         ("mixft", "smpc"), ("mixft", "mappo"), ("one", "mappo"), ("one", "res"), ("one", "smpc"), ("one", "mixft"),
                         ("smpc", "mpc"), ("one", "rule_retuned"), ("mappo", "rule_retuned"), ("smpc", "rule_retuned"), ("mappo_ft", "mappo"), ("mappo_ft", "mpc_informed"), ("mappo_ft", "smpc_informed"), ("mappo", "mpc_informed"), ("mappo", "smpc_informed"), ("one", "smpc_informed"), ("smpc_informed", "smpc"), ("res", "rule_retuned")):
                if a in tab and b in tab:
                    g = tab[a] - tab[b]
                    comp[f"{net}|{w}|{a}-{b}"] = {"mean": round(float(g.mean()), 4), "tiles_above": int((g > 0).sum()), "tiles": len(g),
                                                  "p": float(stats.wilcoxon(g).pvalue)}
    out["comparisons"] = comp
    same = [f for f in out["per_tile"]["surrogate"]["week"]]
    out["rank_correlation_surrogate_vs_packet"] = {w: round(float(stats.spearmanr([out["summary"]["packet"][w][f]["reward_clean_tiles"] for f in same],
                                                   [out["summary"]["surrogate"][w][f]["reward_clean_tiles"] for f in same]).statistic), 3) for w in wins}
    out["seconds"] = round(time.time() - t0)
    (REP / "packet_centre.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for w in wins:
        print("==", w, "clean tiles", len(T), "| rank correlation", out["rank_correlation_surrogate_vs_packet"][w])
        for f, x in sorted(out["summary"]["packet"][w].items(), key=lambda kv: -kv[1]["reward_clean_tiles"]):
            y = out["summary"]["surrogate"][w].get(f, {})
            print(f"  {f:14s} packet {x['reward_clean_tiles']:.4f} {x['sla_clean_tiles']}  surrogate {y.get('reward_clean_tiles')}")
    for k, v in comp.items():
        print(k, v)


# ---------- the gate judged by packet-level outcomes ----------
def _gate_job(job):
    """One proposer over the two windows: how often the gate's verdict agrees with the packet-level truth."""
    from unified import marl_v2_gate as g
    seed, sigma, model = job
    pol, fb, rng, out = make(f"mappo:{seed}", 0), rule((0.40, 0.40)), np.random.default_rng(1000 * seed + int(10 * sigma)), {}
    px = PacketEnv.px or PacketQoS()
    PacketEnv.px = px

    def value(env, a, d, packet, truth=False):
        cap, keep = env.capacity_at(env.t + int(truth)), g.qos
        if packet:
            g.qos = lambda dd, alloc, cfg, rng=None: px(dd, alloc, cap, cfg)
        try:
            return g.predicted_reward(env, a, d, truth)
        finally:
            g.qos = keep
    for w in ("week", "holiday"):
        env, base, n = _G["wins"][w]
        app = fa = fr = tot = 0
        rew = []
        for k in range(n):
            obs = env.reset(start=DAY * k + 1)
            env.t_end, done = min(DAY * k + 1 + DAY, env.T - 1), False
            while not done:
                a = np.clip(pol(env, obs), 1e-6, None)
                if sigma:
                    a = a * np.exp(rng.normal(0, sigma, a.shape)); a = a / a.sum(axis=1, keepdims=True)
                b = fb(env, obs)
                f, d = env.forecast[env.t].astype(float), env.demand[env.t + 1].astype(float)
                ok = value(env, a, f, model == "packet") >= value(env, b, f, model == "packet")
                good = value(env, a, d, True, True) >= value(env, b, d, True, True)
                app += ok.sum(); fa += (ok & ~good).sum(); fr += (~ok & good).sum(); tot += len(ok)
                obs, r, _, done, _ = env.step(np.where(ok[:, None], a, b))
                rew.append(r.mean())
        out[w] = {"reward": float(np.mean(rew)), "approved": app / tot, "false_approval": fa / tot, "false_rejection": fr / tot}
    return job, out


def gate(workers=12):
    with Pool(workers, initializer=_init) as pool:
        rows = pool.map(_gate_job, [(s, x, mod) for mod in ("surrogate", "packet") for x in (0.0, 1.0) for s in range(10)], chunksize=1)
    out = {}
    for (s, x, mod), r in rows:
        for w, v in r.items():
            for k, y in v.items():
                out.setdefault(f"twin={mod}", {}).setdefault(f"sigma={x}", {}).setdefault(w, {}).setdefault(k, []).append(y)
    out = {a: {b: {w: {k: round(float(np.mean(y)), 4) for k, y in v.items()} for w, v in c.items()} for b, c in d.items()} for a, d in out.items()}
    (REP / "packet_gate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def why(workers=3):
    """What separates the controllers at packet level: how much of the cell they use, how many blocks each slice gets, and
    which SLA misses are 'near' (the decision would have met the SLA on the twin's own surrogate)."""
    ret = json.loads((REP / "packet_control.json").read_text(encoding="utf-8"))["retuned_targets"]
    names = ["mpc", "smpc", "rule_retuned"] + [f"{f}:{s}" for f in ("mappo", "one", "mixft", "res", "mappo_ft") for s in range(3)]
    with Pool(workers, initializer=_init) as pool:
        rows = dict(pool.map(_why_job, [(n, ret) for n in names], chunksize=1))
    out = {}
    for f in dict.fromkeys(n.partition(":")[0] for n in names):
        ms = [r for n, r in rows.items() if n.partition(":")[0] == f]
        out[f] = {k: np.mean([r[k] for r in ms], axis=0).round(4).tolist() for k in ms[0]}
        print(f"{f:13s}", out[f], flush=True)
    (REP / "packet_why.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def _why_job(job):
    name, ret = job
    env, base, n = _G["wins"]["week"]
    pol, A, B, OK, OKS = make(name, base, ret), [], [], [], []
    for k in range(n):
        obs, done = env.reset(start=DAY * k + 1), False
        env.t_end = min(DAY * k + 1 + DAY, env.T - 1)
        while not done:
            a = pol(env, obs)
            cap = env.capacity_at(env.t + 1)
            obs, _, _, done, info = env.step(a)
            d = env.demand[env.t]
            A.append(a); B.append(PacketQoS.blocks(a[:, :3])); OK.append(info["sla_ok"])
            OKS.append(envmod.qos(d, a[:, :3] * cap[:, None], env.cfg)["sla_ok"])
    A, B, OK, OKS = (np.array(x) for x in (A, B, OK, OKS))
    return name, {"idle_share": float((1 - A[..., :3].sum(-1)).mean()), "blocks": B.mean(axis=(0, 1)), "sla_packet": OK.mean(axis=(0, 1)),
                  "sla_surrogate": OKS.mean(axis=(0, 1)), "ok_on_twin_missed_at_packet": (OKS & ~OK).mean(axis=(0, 1)),
                  "missed_on_twin_ok_at_packet": (~OKS & OK).mean(axis=(0, 1))}


if __name__ == "__main__":
    a = sys.argv
    n_workers = int(a[2]) if len(a) > 2 and a[2].isdigit() else 12
    {"jobs": lambda: jobs(a[2]), "build": lambda: build(a[2]), "report": lambda: report(n_workers),
     "finetune": lambda: finetune(int(a[2])), "centre": lambda: centre(n_workers), "gate": lambda: gate(n_workers), "why": lambda: why(n_workers)}[a[1]]()
