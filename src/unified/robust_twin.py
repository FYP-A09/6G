"""Can robustness to the twin's model error be learned on the twin itself, and does the ranking hold outside the city centre?

1. Training on an ensemble of network models. MAPPO's trained actor is fine-tuned by further MAPPO episodes; every episode draws
   its own network model. No arm, and no checkpoint choice, ever uses the packet-level surface.
     cont    the calibrated surrogate, unchanged: the control for simply training longer
     ens     each slice's load limit is wrong by a random factor, log-uniform in [1/1.5, 1.5]
     ens_s   the same, plus whole resource blocks and a random penalty for small partitions: load x (1 + c/n), c uniform in [0, 3]
   The budget, start and validation days are those of packet_surface.finetune, which trains on the packet-level surface instead.
   The ranges were fixed before any arm was scored. That small partitions are worse is general queueing knowledge, but the
   packet-level surface was known to us when ens_s was designed, so ens_s is not a blind test; ens does not use that knowledge.
   smpc_ens is the optimiser's counterpart: the one-step stochastic MPC averaging its stage reward over eight ens_s models.

2. Outside the centre. The central study covers 900 of 10,000 cells. Here every controller, unchanged, runs on the four 30x30
   corners of the Milan grid (144 disjoint 5x5 blocks), under the surrogate and under the packet-level surface:
     raw     the traffic as it is, on the same 100 Mbps cells: lightly loaded
     sized   each block's slices scaled so that their 95th percentile over days 0-4 equals the central block's, i.e. a network
             dimensioned for its area; only the shape of the traffic differs

3. A few measurements instead of an ensemble. Planned after the ensemble's result on the training block was known, and fixed
   before any of its own scores were. K operating points (slice, partition size, load) are drawn at random from those simulated
   in Simu5G, a third per slice; the only thing used is whether the slice's delay target was met at each. They fit the two
   numbers per slice of the ens_s family (load factor k, small-partition penalty c), which correct the twin:
     smpc_cal:K:draw   the one-step stochastic MPC planning with the corrected twin (K = 0 is the twin with whole blocks only)
     smpc_act:K:draw   the same, but each next point is the one on which the models still consistent with the data disagree most
     cal               MAPPO fine-tuned as above on the twin corrected with K = 24 such chosen points, another draw for every seed

Run: python src/unified/robust_twin.py train <cont|ens|ens_s|cal> <seed> -> data/processed/unified/robust_<arm>_<seed>.pt
     python src/unified/robust_twin.py data                              -> outer-Milan demand and forecast (FYP_TWIN_BASE)
     python src/unified/robust_twin.py block [workers]                   -> reports/unified/robust_block.json   (25 training cells)
     python src/unified/robust_twin.py centre [workers]                  -> reports/unified/robust_centre.json  (32 clean central blocks)
     python src/unified/robust_twin.py measure [workers]                 -> reports/unified/robust_measure.json (32 clean central blocks)
     python src/unified/robust_twin.py outer [workers]                   -> reports/unified/robust_outer.json   (144 outer blocks)
"""
from __future__ import annotations

import copy
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import env as envmod  # noqa: E402
from unified import marl_v2 as m  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified.env import ModelConfig  # noqa: E402
from unified.marl_v2_events import EventEnv  # noqa: E402
from unified.twin_dataset import BASE  # noqa: E402

DAY, REP, CK, N_RB = m.DAY, ps.REP, ps.CK, ps.N_RB
ARMS = ("cont", "ens", "ens_s")
SPAN, SMALL = np.log(1.5), 3.0
NOMINAL = (np.ones(3), 0.0, False)


def draw(arm, rng):
    """One network model: (load factor per slice, small-partition penalty, whole blocks)."""
    k = np.exp(rng.uniform(-SPAN, SPAN, 3))
    return (k, float(rng.uniform(0.0, SMALL)), True) if arm == "ens_s" else (k, 0.0, False)


K_GRID, C_GRID = np.exp(np.linspace(np.log(0.4), np.log(2.0), 41)), np.linspace(0.0, 4.0, 21)
BUDGETS, ACTIVE, DRAWS, CAL_K = (6, 12, 24, 48), (6, 12, 24), 3, 24


def load_limits(cfg=None):
    """The highest load at which the surrogate still meets each slice's delay and jitter targets."""
    u = np.linspace(0.0, 1.5, 15001)
    q = envmod.qos(np.repeat(u[:, None], 3, axis=1), np.ones((len(u), 3)), cfg or ModelConfig())
    c = cfg or ModelConfig()
    ok = (q["latency_p95_ms"] <= np.array(c.target_latency_ms)) & (q["jitter_ms"] <= np.array(c.target_jitter_ms))
    return u[ok.shape[0] - 1 - ok[::-1].argmax(axis=0)]


def measured_points():
    """Per slice, the simulated operating points up to full load: (blocks, load, delay target met)."""
    s, tgt = json.loads(ps.SURFACE.read_text(encoding="utf-8")), ModelConfig().target_latency_ms
    return [np.array([(n, rho, v["p95_ms"][i][j] <= tgt[c]) for i, n in enumerate(s["rbs"]) for j, rho in enumerate(s["rhos"])
                      if rho <= 1.0 and v["p95_ms"][i][j] is not None]) for c, v in enumerate(s["classes"].values())]


def calibrate(k_points, draw_seed, active=False, points=None):
    """The network model fitted to k_points measurements (None: all), drawn at random or chosen one by one where the models with the
    fewest wrong verdicts so far are most divided. The fit takes the fewest wrong verdicts; ties go to the model closest to the twin.
    `points` replaces the simulated operating points of packet_surface.json."""
    rng, lim, ks, cs = np.random.default_rng(300 + draw_seed), load_limits(), np.ones(3), np.zeros(3)
    K, C = np.meshgrid(K_GRID, C_GRID, indexing="ij")
    near = 1e-3 * (np.log(K) ** 2 + (C / 4.0) ** 2)
    for c, pts in enumerate(points or measured_points()):
        n = len(pts) if k_points is None else k_points // 3
        if n == 0:
            continue
        ok = pts[:, 1] * K[..., None] * (1.0 + C[..., None] / pts[:, 0]) <= lim[c]
        wrong = ok != pts[:, 2].astype(bool)
        if active:
            idx = []
            for _ in range(n):
                err = wrong[..., idx].sum(axis=-1)
                split = np.abs(ok[err == err.min()].mean(axis=0) - 0.5) + 1e-6 * rng.random(len(pts))
                split[idx] = np.inf
                idx.append(int(split.argmin()))
        else:
            idx = rng.choice(len(pts), n, replace=False)
        i = np.unravel_index((wrong[..., idx].sum(axis=-1) + near).argmin(), K.shape)
        ks[c], cs[c] = K_GRID[i[0]], C_GRID[i[1]]
    return ks, cs, True


def from_name(name):
    """The model behind smpc_cal:K:draw or smpc_act:K:draw."""
    fam, k, d = name.split(":")
    return calibrate(None if k == "all" else int(k), int(d), fam == "smpc_act")


def model_qos(theta, demand, allocated, cap, cfg):
    """env.qos with the delay read at a distorted load; NOMINAL reproduces env.qos exactly."""
    k, c, whole = theta
    load = k
    if whole:
        n = ps.PacketQoS.blocks(np.clip(allocated / np.maximum(cap, 1e-9)[..., None], 0.0, 1.0))
        allocated, load = n / N_RB * cap[..., None], k * (1.0 + c / np.maximum(n, 1.0))
    eps, tgt = 1e-9, np.array(cfg.target_latency_ms)
    d = envmod.qos(demand, allocated / load, cfg)                # the delay of a partition that behaves as if it were smaller
    served = np.minimum(demand, allocated)                       # what is carried and lost does not depend on the delay model
    loss = np.minimum(1.0, np.where(demand > 0, np.maximum(0.0, 1.0 - allocated / np.maximum(demand, eps)), 0.0) + np.array(cfg.residual_loss))
    ok = ((d["latency_p95_ms"] <= tgt) & (d["jitter_ms"] <= np.array(cfg.target_jitter_ms))
          & (1.0 - loss >= np.array(cfg.target_reliability)) & (served >= 0.99 * demand))
    return {**d, "utilisation": np.where(demand > 0, demand / np.maximum(allocated, eps), 0.0), "served": served, "loss": loss,
            "sla_ok": np.where(demand > 0, ok, True)}


class ModelEnv(EventEnv):
    """EventEnv whose network is `theta`; with an arm, a new one is drawn at every reset."""
    theta, arm, model_rng = NOMINAL, None, None

    def reset(self, start=None):
        if self.arm:
            self.theta = draw(self.arm, self.model_rng)
        return super().reset(start=start)

    def step(self, action):
        cap, keep = self.capacity_at(self.t + 1), envmod.qos

        def q(d, alloc, cfg, rng=None):
            envmod.qos = keep
            return model_qos(self.theta, d, alloc, cap, cfg)
        envmod.qos = q
        try:
            return super().step(action)
        finally:
            envmod.qos = keep


def train(arm, seed, episodes=4000, out=None):
    fixed = calibrate(CAL_K, seed, True) if arm == "cal" else NOMINAL if arm == "cont" else None
    import torch
    from unified.marl_v2_ppo import EP_PER_UPDATE, PPO, VAL_EVERY
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    D, F = m.build_data()
    a, b = m.TRAIN_DAYS[0] * DAY, m.TRAIN_DAYS[1] * DAY
    kw = dict(cap_obs=False, events=False, episode_len=36)
    env = ModelEnv(D[a:b], m.nbrs(), ModelConfig(), start_range=(0, b - a - 41), forecast=F[a:b], seed=seed, **kw)
    env.arm, env.model_rng, env.theta = None if fixed else arm, np.random.default_rng(5000 + seed), fixed or NOMINAL
    val = ModelEnv(D[41 * DAY - 1:45 * DAY], m.nbrs(), ModelConfig(), forecast=F[41 * DAY - 1:45 * DAY], **kw)
    rng = np.random.default_rng(99)                              # the same validation networks for every seed
    nets = [fixed] if fixed else [draw(arm, rng) for _ in range(8)]
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", seed)
    agent.actor.load_state_dict(torch.load(CK / f"marl_v2_ppo_mappo_{seed}.pt", weights_only=False)["actor"])
    with torch.no_grad():
        agent.actor.log_std.fill_(-1.5)

    def score():
        out = []
        for th in nets:
            val.theta = th
            out += [ps.rollout(val, agent.policy, DAY * i + 1, DAY)[0] for i in range(4)]
        return float(np.mean(out))
    best, t0 = score(), time.time()
    state, curve = copy.deepcopy(agent.actor.state_dict()), [(0, round(best, 4))]
    for ep in range(0, episodes, EP_PER_UPDATE):
        agent.update(agent.rollout(env, EP_PER_UPDATE))
        if (ep + EP_PER_UPDATE) % VAL_EVERY == 0:
            v = score()
            curve.append((ep + EP_PER_UPDATE, round(v, 4)))
            if v > best:
                best, state = v, copy.deepcopy(agent.actor.state_dict())
            print(f"{arm} {seed} ep {ep + EP_PER_UPDATE}: val {v:.4f} (best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    torch.save({"actor": state, "val": best, "curve": curve, "n": env.N, "f": env.obs_dim}, CK / (out or f"robust_{arm}_{seed}.pt"))
    print("saved", arm, seed, flush=True)


# ---------- evaluation ----------
class Ensemble:
    """Internal model of smpc_ens: SLA probability and carried traffic averaged over fixed ens_s draws."""
    blocks = staticmethod(ps.PacketQoS.blocks)
    BINS, table = 4000, None

    def __init__(self, k=8, nets=None):
        rng = np.random.default_rng(7)
        self.nets = nets or [draw("ens_s", rng) for _ in range(k)]

    def exact(self, demand, n, cap, cfg):
        """Mean SLA over the members, evaluated directly."""
        return np.mean([model_qos(th, demand, n / N_RB * cap[..., None], cap, cfg)["sla_ok"] for th in self.nets], axis=0)

    def at_blocks(self, demand, n, cap, cfg):
        """The same from a table: a member's verdict depends only on the partition's size and its load."""
        if self.table is None:                                      # [blocks, load, slice], capacity one block = 1 Mbps
            u, size = (np.arange(self.BINS) + 0.5) / self.BINS, np.arange(N_RB + 1.0)
            nn = np.broadcast_to(np.maximum(size, 1.0)[:, None, None], (N_RB + 1, self.BINS, 3))
            self.table = np.zeros(nn.shape, np.float32)
            for i in range(N_RB + 1):
                self.table[i] = self.exact(u[:, None] * nn[i], nn[i], np.full(self.BINS, float(N_RB)), cfg)
            self.table[0] = 0.0
        share = n / N_RB * cap[..., None]
        u = demand / np.maximum(share, 1e-9)
        ok = self.table[n.astype(int), np.minimum(u * self.BINS, self.BINS - 1).astype(int), np.arange(3)]
        return {"served": np.minimum(demand, share), "sla_ok": np.where(demand > 0, np.where(u < 1.0, ok, 0.0), 1.0)}


def fast_smpc(model):
    """packet_surface.optimiser("smpc", True) with `model` inside: the same decisions, with the reward and the churn cost both
    summed over slices from small tables instead of evaluated per candidate split."""
    smpc, p = ps._G["smpc"], ps._G["p"]
    cands = smpc.CANDS
    n_of, level = model.blocks(cands).astype(int), np.rint(cands * 40).astype(int)
    w = np.array(ModelConfig().slice_weight)

    def pol(env, obs):
        cfg, cap, f, t = env.cfg, env.capacity_at(env.t), env.forecast[env.t].astype(np.float64), env.t
        b = ((ps._C["base"] + t + 1) % DAY) * smpc.BLOCKS // DAY
        dS = np.maximum(f[None] + p["kappa"] * ps._C["mu"][t][None] * ps._C["Rp"][:, None, :, b], 0.0)            # [S, N, 3]
        tot = dS.sum(axis=-1)
        gain = np.where(tot > 0, cfg.w_served / np.maximum(tot, 1e-9), 0.0) - p["lam"] / cap[None]                  # [S, N]
        sizes = np.arange(N_RB + 1.0)
        V = np.empty((N_RB + 1, dS.shape[1], 3))
        for i, n in enumerate(sizes):
            q = model.at_blocks(dS, np.broadcast_to(n, dS.shape), cap, cfg)
            V[i] = (cfg.w_sla * w * q["sla_ok"] + gain[..., None] * q["served"]).mean(axis=0)
        W = -cfg.w_churn * 0.5 * np.abs((np.arange(41) / 40)[:, None, None] - env.prev_action[None, :, :3])
        r = sum(V[n_of[:, c], :, c] + W[level[:, c], :, c] for c in range(3))
        return smpc.A4[r.argmax(axis=0)]
    return pol


def policy(name, net, ret):
    fam, _, seed = name.partition(":")
    if fam in (*ARMS, "cal"):
        from unified.residual_plus import _ppo
        return _ppo(CK / f"robust_{fam}_{seed}.pt", np.zeros((25, 25)))
    if fam in ("smpc_ens", "smpc_cal", "smpc_act"):
        return fast_smpc(Ensemble(nets=None if fam == "smpc_ens" else [from_name(name)]))
    opt = {"mpc": ("mpc", False), "mpc_informed": ("mpc", True), "smpc": ("smpc", False), "smpc_informed": ("smpc", True), "bound": ("bound", net == "packet")}
    return ps.optimiser(*opt[fam]) if fam in opt else ps.make(name, 0, ret)


def _block_job(name):
    pol, out = policy(name, "packet", None), {}
    for w in ("week", "holiday"):
        env, _, n = ps._G["wins"][w]
        rows = [ps.rollout(env, pol, DAY * k + 1, DAY) for k in range(n)]
        out[w] = {"reward": float(np.mean([x[0] for x in rows])), "sla": np.mean([x[1] for x in rows], axis=0).round(4).tolist(), "per": [round(x[0], 4) for x in rows]}
    print(name, {w: round(v["reward"], 4) for w, v in out.items()}, flush=True)
    return name, out


def block(workers):
    from scipy import stats
    arms, path, runs = (*ARMS, "cal"), REP / "robust_block.json", {}
    if path.exists():                                       # scores of an earlier call; delete the file to start afresh
        runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    with Pool(workers, initializer=ps._init) as pool:
        runs.update(pool.imap_unordered(_block_job, [f"{a}:{s}" for a in arms for s in range(10) if f"{a}:{s}" not in runs]))
    old = json.loads((REP / "packet_control.json").read_text(encoding="utf-8"))["runs"]
    out = {"summary": {}, "runs": runs}
    for a in arms:
        for w in ("week", "holiday"):
            x = np.array([runs[f"{a}:{s}"][w]["reward"] for s in range(10)])
            y = np.array([old[f"mappo:{s}"][w]["reward"] for s in range(10)])
            out["summary"].setdefault(a, {})[w] = {"reward": round(float(x.mean()), 4), "ci95": round(float(stats.t.ppf(0.975, 9) * x.std(ddof=1) / 10 ** 0.5), 4),
                                                   "vs_mappo": round(float((x - y).mean()), 4), "seeds_above_mappo": int((x > y).sum())}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


def _run_day(name, env, start, ret, net):
    keep = ps._G["pl"].mu
    try:
        ps._G["pl"].mu = ps._C["mu"]
        pol, obs = policy(name, net, ret), env.reset(start=start)
        env.t_end = env.t + DAY
        R, U = np.zeros(env.N), np.zeros((env.N, 3))
        for _ in range(DAY):
            obs, r, _, _, info = env.step(pol(env, obs))
            R += r / DAY; U += info["sla_ok"] / DAY
    finally:
        ps._G["pl"].mu = keep
    return R.astype(np.float32), U.astype(np.float32)


def _centre_job(job):
    name, net, d, ret = job
    return (*job[:3], *_run_day(name, ps._C["envs"][net], (d - ps.CENTRE_DAYS[0] + 1) * DAY + 1, ret, net))


WINS = {"week": range(45, 52), "holiday": range(52, 61)}


def compare(tab, pairs):
    from scipy.stats import wilcoxon
    out = {}
    for a, b in pairs:
        if a in tab and b in tab:
            g = np.array(tab[a]) - np.array(tab[b])
            out[f"{a}-{b}"] = {"mean": round(float(g.mean()), 5), "blocks_above": int((g > 0).sum()), "blocks": len(g), "p": float(wilcoxon(g).pvalue) if g.any() else 1.0}
    return out


PAIRS = [(a, b) for a in (*ARMS, "smpc_ens") for b in ("mappo", "cont", "ens", "smpc", "smpc_informed", "mappo_ft", "rule_retuned") if a != b]
PAIRS += [("mappo", "smpc"), ("mappo", "mpc"), ("mappo", "rule_retuned"), ("res", "mappo"), ("one", "mappo"), ("mixft", "mappo"), ("mappo_ft", "mappo"), ("smpc_informed", "smpc")]


def centre(workers):
    t0 = time.time()
    old = json.loads((REP / "packet_centre.json").read_text(encoding="utf-8"))
    names = [f"{a}:{s}" for a in ARMS for s in range(10)] + ["smpc_ens"]
    jobs = [(n, net, d, None) for n in names for net in ("packet", "surrogate") for d in range(*ps.CENTRE_DAYS)]
    jobs.sort(key=lambda j: j[0] != "smpc_ens")
    acc, T = {}, ps.tiles()
    with Pool(workers, initializer=ps._centre_init) as pool:
        for k, (n, net, d, R, U) in enumerate(pool.imap_unordered(_centre_job, jobs)):
            acc[n, net, d] = R[T].mean(axis=1)
            if k % 100 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    out = {"tiles": len(T), "summary": {}, "per_tile": {}, "comparisons": {}}
    for net in ("packet", "surrogate"):
        for w, days in WINS.items():
            tab = dict(old["per_tile"][net][w])
            for f in (*ARMS, "smpc_ens"):
                ms = [n for n in names if n.partition(":")[0] == f]
                x = np.array([np.mean([acc[n, net, d] for d in days], axis=0) for n in ms])
                tab[f] = x.mean(axis=0).round(5).tolist()
                out["summary"].setdefault(net, {}).setdefault(w, {})[f] = {"reward": round(float(x.mean()), 4), "seed_sd": round(float(x.mean(axis=1).std(ddof=1)), 4) if len(ms) > 1 else 0.0}
                out["per_tile"].setdefault(net, {}).setdefault(w, {})[f] = tab[f]
            out["comparisons"].setdefault(net, {})[w] = compare(tab, PAIRS)
    out["seconds"] = round(time.time() - t0)
    (REP / "robust_centre.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"summary": out["summary"], "packet": out["comparisons"]["packet"]}, indent=0))


def measure(workers):
    """The corrected twin on the clean central blocks, packet level: how much of the informed controllers' gain do K points buy?"""
    t0, old, T = time.time(), json.loads((REP / "packet_centre.json").read_text(encoding="utf-8")), ps.tiles()
    names = ["smpc_cal:0:0", "smpc_cal:all:0"] + [f"smpc_cal:{k}:{d}" for k in BUDGETS for d in range(DRAWS)] + [f"smpc_act:{k}:{d}" for k in ACTIVE for d in range(DRAWS)] + [f"cal:{s}" for s in range(10)]
    cache, acc = CK / "robust_measure_acc.npz", {}
    if cache.exists():                                      # scores of an earlier call; delete the file to start afresh
        z = np.load(cache)
        acc = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): z[k] for k in z.files}
    ready = [n for n in names if not n.startswith("cal") or (CK / f"robust_cal_{n[4:]}.pt").exists()]
    jobs = [(n, "packet", d, None) for n in ready for d in range(*ps.CENTRE_DAYS) if (n, d) not in acc]
    with Pool(workers, initializer=ps._centre_init) as pool:
        for k, (n, _, d, R, U) in enumerate(pool.imap_unordered(_centre_job, jobs)):
            acc[n, d] = R[T].mean(axis=1)
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    np.savez(cache, **{f"{n}|{d}": x for (n, d), x in acc.items()})
    if len(ready) < len(names):
        print("scored what exists; run again when all ten `cal` seeds are trained")
        return
    out = {"tiles": len(T), "points_available": [len(p) for p in measured_points()], "surrogate_limits": load_limits().round(3).tolist(),
           "models": {n: [np.round(x, 3).tolist() for x in from_name(n)[:2]] for n in names if n.startswith("smpc")},
           "cal_models": {s: [np.round(x, 3).tolist() for x in calibrate(CAL_K, s, True)[:2]] for s in range(10)}, "summary": {}, "per_tile": {}, "comparisons": {}}
    for w, days in WINS.items():
        tab, groups = dict(old["per_tile"]["packet"][w]), {}
        for n in names:
            groups.setdefault("cal" if n.startswith("cal") else ":".join(n.split(":")[:2]), []).append(np.mean([acc[n, d] for d in days], axis=0))
        for g, x in groups.items():
            x = np.array(x); tab[g] = x.mean(axis=0).round(5).tolist()
            gain = np.mean(tab["smpc_informed"]) - np.mean(tab["smpc"]) if g != "cal" else np.mean(tab["mappo_ft"]) - np.mean(tab["mappo"])
            base = np.mean(tab["smpc" if g != "cal" else "mappo"])
            out["summary"].setdefault(w, {})[g] = {"reward": round(float(x.mean()), 4), "min": round(float(x.mean(axis=1).min()), 4), "max": round(float(x.mean(axis=1).max()), 4),
                                                   "share_of_informed_gain": round(float((x.mean() - base) / gain), 3), "runs": len(x)}
            out["per_tile"].setdefault(w, {})[g] = tab[g]
        ks = [g for g in groups if g != "cal"]
        out["comparisons"][w] = compare(tab, [(g, b) for g in ks for b in ("smpc", "smpc_informed", "mappo")] + [("cal", b) for b in ("mappo", "mappo_ft", "smpc", f"smpc_act:{CAL_K}")])
    out["seconds"] = round(time.time() - t0)
    (REP / "robust_measure.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("points_available", "surrogate_limits", "models", "summary", "comparisons")}))


# ---------- the four corners of the grid ----------
OUTER = BASE / "milan_corners_days44_60.npz"
CORNERS = ((0, 0), (0, 70), (70, 0), (70, 70))
OUTER_FAMS = ("rule_retuned", "mpc", "smpc", "mpc_informed", "smpc_informed", "smpc_ens", "bound", "mappo", "res", "mixft", "one", "mappo_ft", "cont", "ens", "ens_s")
SEEDED = ("mappo", "res", "mixft", "one", "mappo_ft", *ARMS)


def corner_cells(k):
    r0, c0 = CORNERS[k]
    return np.array([r * 100 + c for r in range(r0, r0 + 30) for c in range(c0, c0 + 30)])


def corner_blocks():
    return np.array([[(r + i) * 30 + c + j for i in range(5) for j in range(5)] for r in range(0, 30, 5) for c in range(0, 30, 5)])


def outer_data():
    """Demand and TGNN forecast of the corners for days 44-60, and the factors of the `sized` network. Same alignment as
    packet_surface.centre_data (index 0 = the last interval of day 43); only the corners are kept in memory."""
    import torch
    from unified import forecast_ablation as fa
    from unified import forecast_city_v2 as v2
    torch.set_num_threads(2)
    grid, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    model = v2.CityTGNN(); model.load_state_dict(ck["state"])
    ref = np.percentile((np.asarray(grid[:5 * DAY][:, [c - 1 for c in m.block_cells(5)]]) * scale).reshape(-1, 3), 95, axis=0)
    cells, base = np.concatenate([corner_cells(k) for k in range(4)]), (ps.CENTRE_DAYS[0] - 1) * DAY - 1
    ts = np.arange(base, ps.CENTRE_DAYS[1] * DAY + 1)
    F, t0 = np.zeros((len(ts), len(cells), 3), np.float32), time.time()
    for i in range(0, len(ts), DAY):
        first = ts[i] - DAY - 20                                    # one day of traffic at a time, plus the model's look-back
        F[i:i + DAY] = v2.predict(model, v2.load_range(grid, scale, first, ts[min(i + DAY, len(ts)) - 1] + 2), first, ts[i:i + DAY], ck["cell_scale"])[:, cells]
        print(f"day {i // DAY + 1}/{-(-len(ts) // DAY)} {time.time() - t0:.0f}s", flush=True)
    D = (np.asarray(grid[ts[0]:ts[-1] + 1])[:, cells] * scale).astype(np.float32)
    early = np.asarray(grid[:5 * DAY])[:, cells] * scale
    out = {}
    for k in range(4):
        s, f = slice(900 * k, 900 * (k + 1)), np.ones((900, 3), np.float32)
        for ix in corner_blocks():
            f[ix] = ref / np.maximum(np.percentile(early[:, s][:, ix].reshape(-1, 3), 95, axis=0), 1e-6)
        out |= {f"demand{k}": D[:, s], f"forecast{k}": F[:, s], f"factor{k}": f}
        print("corner", CORNERS[k], "Mbps/cell", D[:, s].mean(axis=(0, 1)).round(3), "median factor", np.median(f, axis=0).round(1), "max", f.max(axis=0).round(1), flush=True)
    np.savez(OUTER, **out)


def _outer_init():
    ps._centre_init()
    from unified import smpc
    from unified.data import grid_neighbours
    nb = grid_neighbours([int(c) + 1 for c in corner_cells(0)])      # every corner has the same adjacency
    z, ps._C["outer"] = np.load(OUTER), {}
    kw = dict(episode_len=DAY, cap_obs=False, events=False)
    for k in range(4):
        for mode in ("raw", "sized"):
            f = z[f"factor{k}"] if mode == "sized" else 1.0
            D, F = (z[f"demand{k}"] * f).astype(np.float32), (z[f"forecast{k}"] * f).astype(np.float32)
            ps._C["outer"][k, mode] = {"mu": smpc.trailing_mean(F), "packet": ps.PacketEnv(D, nb, ModelConfig(), forecast=F, **kw), "surrogate": EventEnv(D, nb, ModelConfig(), forecast=F, **kw)}


def _outer_job(job):
    name, net, d, k, mode, ret = job
    c, keep = ps._C["outer"][k, mode], ps._C["mu"]
    try:
        ps._C["mu"] = c["mu"]
        R, U = _run_day(name, c[net], (d - ps.CENTRE_DAYS[0] + 1) * DAY + 1, ret, net)
    finally:
        ps._C["mu"] = keep
    B = corner_blocks()
    return job[:5], R[B].mean(axis=1), U[B].mean(axis=1)


def outer(workers):
    t0 = time.time()
    ret = json.loads((REP / "packet_control.json").read_text(encoding="utf-8"))["retuned_targets"]
    # three seeds per learner and the held-out week: the unit is the block, and the seed spread is an order of magnitude below the gaps between blocks
    names = [n for f in OUTER_FAMS for n in ([f"{f}:{s}" for s in range(3)] if f in SEEDED else [f])]
    jobs = [(n, net, d, k, mode, ret) for n in names for net in ("packet", "surrogate") for d in WINS["week"] for k in range(4) for mode in ("raw", "sized")
            if net == "packet" or not n.startswith(("rule_retuned", "mpc_informed", "smpc_informed", "mappo_ft"))]
    jobs.sort(key=lambda j: ("smpc_ens" not in j[0], "mpc" not in j[0]))
    acc = {}
    with Pool(workers, initializer=_outer_init) as pool:
        for i, (key, R, U) in enumerate(pool.imap_unordered(_outer_job, jobs)):
            acc[key] = (R, U)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    z, B, a = np.load(OUTER), corner_blocks(), (45 - ps.CENTRE_DAYS[0] + 1) * DAY + 1
    out = {"blocks": 144, "seeds": 3, "block_load_mbps": {mode: np.concatenate([(z[f"demand{k}"][a:a + 7 * DAY] * (z[f"factor{k}"] if mode == "sized" else 1.0)).sum(-1).mean(0)[B].mean(1) for k in range(4)]).round(3).tolist() for mode in ("raw", "sized")}}
    for mode in ("raw", "sized"):
        for net in ("packet", "surrogate"):
            tab = {}
            for f in OUTER_FAMS:
                ms = [n for n in names if n.partition(":")[0] == f]
                if (ms[0], net, 45, 0, mode) not in acc:
                    continue
                g = lambda i: np.concatenate([np.mean([acc[n, net, d, k, mode][i] for n in ms for d in WINS["week"]], axis=0) for k in range(4)])
                tab[f] = g(0).round(5).tolist()
                out.setdefault("summary", {}).setdefault(mode, {}).setdefault(net, {})[f] = {"reward": round(float(np.mean(tab[f])), 4), "sla": g(1).mean(axis=0).round(4).tolist()}
            out.setdefault("per_block", {}).setdefault(mode, {})[net] = tab
            out.setdefault("comparisons", {}).setdefault(mode, {})[net] = compare(tab, PAIRS)
    out["seconds"] = round(time.time() - t0)
    (REP / "robust_outer.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for mode in ("raw", "sized"):
        print(mode, {f: v["reward"] for f, v in sorted(out["summary"][mode]["packet"].items(), key=lambda kv: -kv[1]["reward"])})
        print(json.dumps(out["comparisons"][mode]["packet"], indent=0))


if __name__ == "__main__":
    a = sys.argv
    n = int(a[2]) if len(a) > 2 and a[2].isdigit() else 4
    {"train": lambda: train(a[2], int(a[3])), "data": outer_data, "block": lambda: block(n), "centre": lambda: centre(n), "measure": lambda: measure(n), "outer": lambda: outer(n)}[a[1]]()
