"""What-if stress tests in the twin: how each controller copes with events it was never trained on.

A digital twin's main use to an operator is rehearsal: play an event that has not happened yet, see which
controller holds up, and choose before the event. This script runs four events on the central 30x30 block of
the Milan grid (900 cells, load-coupled interference, the city TGNN forecast) on the test day Wed 18 Dec 2013:

  flash      a 3x3 cluster (the busiest at night) has a stadium-sized crowd 19:00-22:00 (ramps of 30 min):
             eMBB x3, URLLC x3, mMTC x1.5
  outage     a 2x2 site (the busiest at midday) is off 12:00-15:00; its traffic is re-homed to its live neighbours
  degrade    a 5x5 area (the learners' training block) loses 40% of its capacity 08:00-20:00 (backhaul or energy saving)
  interfere  a 5x5 area sees three times the inter-cell coupling 08:00-20:00 (external interference)

For demand events the forecast is either 'reactive' (the TGNN run on the event traffic: it sees the event only
as it happens) or 'informed' (a planned event the twin knows about: the nominal forecast with the event applied).
Controllers: equal split, expert rule and tuned rule on the forecast, the forecast MPC, and the ten IPPO and ten
MAPPO seeds trained on 25 cells of ordinary traffic, all unchanged. Metrics are taken on the affected cells
(event cells that are up, plus their first ring) during the event and the hour after it.

Run: python src/unified/whatif.py  ->  reports/unified/whatif.json, data/processed/unified/whatif_demo.npz
     python src/unified/whatif.py combined  ->  reports/unified/whatif_combined.json: the same events for the stochastic MPC and
     the taught actors of smpc_mix.py and combined.py, with MAPPO and the residual actor as references
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import forecast_ablation as fa  # noqa: E402
from unified import forecast_city_v2 as v2  # noqa: E402
from unified.city_control import DEFAULT_UTIL, learners, mpc_city, rule, run_day  # noqa: E402
from unified.data import GRID, grid_neighbours  # noqa: E402
from unified.env import ModelConfig, UnifiedSlicingEnv, equal_split  # noqa: E402
from unified.marl_v2_events import load as ev_load  # noqa: E402
from unified.marl_v2_safe import load as safe_load  # noqa: E402
from unified.energy import actor as energy_actor  # noqa: E402
from unified.residual_plus import BETA_E, _RULE_E, floored, tuned_rule  # noqa: E402
from unified.residual_plus import load as rp_load  # noqa: E402
from unified.marl_v2_gate import MARGIN, TUNED, predicted_reward  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
REP = ROOT / "reports" / "unified"
SAFE_FAM = {"res": "resmappo", "res_ev": "resevmappo", "lag_ev": "lagmappo", "res_lag_ev": "reslagmappo"}
RP_FAM = {"res_mpc": "resmpc", "res_e": "rese"}          # residual on the MPC and on the energy rule (residual_plus.py)
DAY, DAYX = 144, 47
R0, SIDE = 35, 30
CELLS = np.array([r * GRID + c for r in range(R0, R0 + SIDE) for c in range(R0, R0 + SIDE)])
LOCAL = {g: i for i, g in enumerate(CELLS)}
NB = grid_neighbours([int(c) + 1 for c in CELLS])
STEP = 10  # minutes per interval


def slot(h, m=0):
    return (h * 60 + m) // STEP


def shape(on, off, ramp=0):
    """Event intensity per interval of the day (0..1), with linear ramps of `ramp` intervals."""
    s = np.zeros(DAY + 2)
    for k in range(DAY + 2):
        if on <= k < off:
            s[k] = 1.0
        elif ramp and on - ramp <= k < on:
            s[k] = (k - on + ramp + 1) / (ramp + 1)
        elif ramp and off <= k < off + ramp:
            s[k] = 1 - (k - off + 1) / (ramp + 1)
    return s


def square(r, c, n):
    return [(r + i) * GRID + (c + j) for i in range(n) for j in range(n)]


def busiest(D, n, k0, k1, avoid=()):
    """Top-left (r, c) of the n x n square inside the block with the highest demand in intervals k0..k1."""
    tot = D[k0:k1].sum(axis=(0, 2))
    best, arg = -1.0, None
    for r in range(R0 + 1, R0 + SIDE - n - 1):
        for c in range(R0 + 1, R0 + SIDE - n - 1):
            sq = square(r, c, n)
            if any(g in avoid for g in sq):
                continue
            v = tot[sq].sum()
            if v > best:
                best, arg = v, (r, c)
    return arg


def ring(gl):
    """Local indices of the cells in gl and their first ring, inside the block."""
    s = {LOCAL[g] for g in gl}
    return sorted(s | {j for i in list(s) for j in NB[i]})


def gated(pol):
    """The digital-twin gate of marl_v2_gate.py: keep the learner's split where the twin predicts it does at
    least as well as the tuned rule's (within the margin), otherwise fall back to the rule."""
    fallback = rule("forecast", TUNED)

    def g(env, obs):
        cand, fb = pol(env, obs), fallback(env, obs)
        dem = env.forecast[env.t].astype(np.float64)
        ok = predicted_reward(env, cand, dem) >= predicted_reward(env, fb, dem) - MARGIN
        return np.where(ok[:, None], cand, fb)
    return g


def predict_block(model, D, t0, ts, cs):
    """TGNN forecast for t+1 at every t in ts, for the block's rows (one strip with a one-row halo)."""
    lo, hi = R0 - 1, R0 + SIDE + 1
    cells = np.array([r * GRID + c for r in range(lo, hi) for c in range(GRID)])
    ei = v2.edge_index_for(range(lo, hi), range(GRID))
    keep = np.array([(r - lo) * GRID + c for r in range(R0, R0 + SIDE) for c in range(R0, R0 + SIDE)])
    out = np.zeros((len(ts), len(CELLS), 3), np.float32)
    with torch.no_grad():
        for k, t in enumerate(ts):
            out[k] = (model(v2.make_window(D, t, cells, cs, t0), ei).numpy() * cs[cells])[keep]
    return out


def taught(mu):
    """MAPPO, the residual actor, the mix-taught actor and the combined actors, for the trailing mean mu of the environment."""
    from unified import combined, smpc_distill
    z = np.zeros((25, 25))
    out = [(f"resmappo_s{f.stem.split('_')[-1]}", safe_load(f, z)[0]) for f in sorted(CK.glob("marl_v2_safe_res_[0-9]*.pt"))]
    out += [(f"mixft_s{f.stem.split('_')[-1]}", smpc_distill.with_mu(smpc_distill.actor_policy(f)[0], mu, 0)) for f in sorted(CK.glob("smpc_distill_mixft_*.pt"))]
    out += [(f"{v}_s{s}", combined.wrap(*combined.load(f)[:2], mu, 0)) for v, s, f in combined.files()]
    return out + [(n.replace("one_", "onegate_"), gated(p)) for n, p in out if n.startswith("one_")]


def main(mode="all", only=()):
    """The rehearsals; `only` (name prefixes) rescores those controllers and keeps the others from the existing report."""
    torch.set_num_threads(8)
    torch.set_flush_denormal(True)
    t_start = time.time()
    grid, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    tg = v2.CityTGNN(); tg.load_state_dict(ck["state"]); tg.eval()
    cs = ck["cell_scale"]
    t0 = DAYX * DAY - DAY - 20
    base = DAYX * DAY - 1                       # env index 0 = absolute interval base; env index 1 = 00:00
    L = DAY + 2
    D = v2.load_range(grid, scale, t0, base + L + 1)
    day0 = DAYX * DAY - t0                      # row of 00:00 of the event day in D

    # event places, chosen on the nominal traffic of the day
    Dd = D[day0:day0 + DAY]
    fr, fc = busiest(Dd, 3, slot(19), slot(22))
    flash = square(fr, fc, 3)
    orr, oc = busiest(Dd, 2, slot(12), slot(15), avoid=set(flash))
    down = square(orr, oc, 2)
    degrade = square(48, 48, 5)                 # the learners' 25-cell training block
    interfere = square(40, 55, 5)
    places = {"flash": [fr, fc, 3], "outage": [orr, oc, 2], "degrade": [48, 48, 5], "interfere": [40, 55, 5]}
    print("event places", places, flush=True)

    s_flash = shape(slot(19), slot(22), ramp=3)
    s_out = shape(slot(12), slot(15))
    s_day = shape(slot(8), slot(20))

    def apply_demand(X, which, row0):
        """Apply a demand event to X (absolute-time array whose row row0 is 00:00 of the event day)."""
        X = X.copy()
        ix = (lambda g: LOCAL[g]) if X.shape[1] == len(CELLS) else (lambda g: g)
        if which == "flash":
            mult = np.array([3.0, 3.0, 1.5]) - 1.0
            for k in range(DAY + 2):
                if s_flash[k] > 0 and 0 <= row0 + k < len(X):
                    X[row0 + k][[ix(g) for g in flash]] *= 1.0 + s_flash[k] * mult
        elif which == "outage":
            for k in range(DAY + 2):
                if s_out[k] > 0 and 0 <= row0 + k < len(X):
                    for g in down:
                        live = [int(CELLS[j]) for j in NB[LOCAL[g]] if int(CELLS[j]) not in down]
                        for h in live:
                            X[row0 + k][ix(h)] += X[row0 + k][ix(g)] / len(live)
                        X[row0 + k][ix(g)] = 0.0
        return X

    ts = np.arange(base, base + L)
    t_nom = time.time()
    F_nom = predict_block(tg, D, t0, ts, cs)
    print(f"nominal forecast {time.time() - t_nom:.0f}s", flush=True)

    if mode == "combined":                      # the day before, for the trailing mean of the forecast
        from unified import smpc
        F_prev = predict_block(tg, D, t0, np.arange(base - DAY + 1, base), cs)
        sc = json.loads((REP / "smpc_city.json").read_text(encoding="utf-8"))

    def trailing(F):
        return smpc.trailing_mean(np.concatenate([F_prev, F]))[len(F_prev):].astype(np.float32)

    def scenario(which):
        """(demand [L, 900, 3], forecasts {variant: [L, 900, 3]}, capacity factor, coupling factor)."""
        cap = np.ones((L, len(CELLS))); cpl = np.ones((L, len(CELLS)))
        if which in ("flash", "outage"):
            De = apply_demand(D, which, day0)
            F_re = predict_block(tg, De, t0, ts, cs)
            # informed: env index i forecasts absolute base+i+1, i.e. interval i of the day (row 0 = 00:00)
            F_in = apply_demand(F_nom, which, 0)
            fcs = {"reactive": F_re, "informed": F_in}
        else:
            De, fcs = D, {"reactive": F_nom}
        if which == "outage":
            for k in range(DAY + 2):
                if s_out[k] > 0:
                    cap[1 + k, [LOCAL[g] for g in down]] = 1e-3    # env index 1 + k = interval k of the day
        if which == "degrade":
            cap[1:1 + DAY + 1] -= 0.4 * s_day[:DAY + 1, None] * np.isin(CELLS, degrade)[None]
        if which == "interfere":
            cpl[1:1 + DAY + 1] += 2.0 * s_day[:DAY + 1, None] * np.isin(CELLS, interfere)[None]
        dem = np.ascontiguousarray(De[base - t0:base - t0 + L][:, CELLS])
        return dem, {k: np.ascontiguousarray(v) for k, v in fcs.items()}, cap, cpl

    # affected cells and windows (reward index k is the step into interval k+1 of the day)
    affected = {"flash": ring(flash), "outage": [i for i in ring(down) if int(CELLS[i]) not in down],
                "degrade": ring(degrade), "interfere": ring(interfere)}
    windows = {"flash": (slot(18, 30), slot(23)), "outage": (slot(12), slot(16)), "degrade": (slot(8), slot(21)),
               "interfere": (slot(8), slot(21))}
    up = np.ones(len(CELLS), bool); up[[LOCAL[g] for g in down]] = False

    mpc_p = json.loads((REP / "mpc_baseline.json").read_text(encoding="utf-8"))["tuning"]["forecast"]["params"]
    base_ctrls = [("equal", lambda e, o: equal_split(e, o)), ("rule_fc", rule("forecast", DEFAULT_UTIL)),
                  ("rule_tuned", rule("forecast", TUNED)), ("mpc", mpc_city(mpc_p, chunk=450))]
    extra_ctrls = [("rule_tuned_floor", lambda e, o: floored(tuned_rule(e))), ("rule_e", _RULE_E)]   # not candidates for "best"

    out = {"day": DAYX, "cells": len(CELLS), "block": [R0, SIDE], "places": places,
           "affected_cells": {k: len(v) for k, v in affected.items()}, "windows": windows, "results": {}}
    demo, nominal = {}, {}
    name_out = "whatif.json" if mode == "all" else "whatif_combined.json"
    old = json.loads((REP / name_out).read_text(encoding="utf-8")) if only else None
    if only and mode == "all":
        demo = dict(np.load(CK / "whatif_demo.npz"))
    nom = UnifiedSlicingEnv(np.ascontiguousarray(D[base - t0:base - t0 + L][:, CELLS]), NB, ModelConfig(),
                            episode_len=DAY, forecast=np.ascontiguousarray(F_nom))
    for which in ("flash", "outage", "degrade", "interfere"):
        dem, fcs, cap, cpl = scenario(which)
        A = np.array(affected[which]); k0, k1 = windows[which]
        for variant, F in fcs.items():
            env = UnifiedSlicingEnv(dem, NB, ModelConfig(), episode_len=DAY, forecast=F,
                                    capacity_factor=cap, coupling_factor=cpl)
            res = old["results"][which][variant]["per_controller"] if only else {}
            learned = [(n, p) for n, p, _ in learners(env)]
            learned += [(n.replace("mappo_", "mappogate_"), gated(p)) for n, p in learned if n.startswith("mappo_")]
            for f in sorted(CK.glob("marl_v2_events_*.pt")):           # capacity-aware / event-trained actors
                var, sd = f.stem.replace("marl_v2_events_", "").rsplit("_", 1)
                learned.append(({"cap_events": "capmappo", "events_only": "evmappo"}[var] + f"_s{sd}", ev_load(f, env.nbr_matrix)[0]))
            for f in sorted(CK.glob("marl_v2_safe_*.pt")):             # residual / constrained actors (marl_v2_safe.py)
                var, sd = f.stem.replace("marl_v2_safe_", "").rsplit("_", 1)
                learned.append((SAFE_FAM[var] + f"_s{sd}", safe_load(f, env.nbr_matrix)[0]))
            for f in sorted(CK.glob("residual_plus_*.pt")):
                var, sd = f.stem.replace("residual_plus_", "").rsplit("_", 1)
                learned.append((RP_FAM[var] + f"_s{sd}", rp_load(f, env.nbr_matrix)[0]))
            for f in sorted(CK.glob(f"energy_mappo_{BETA_E}_*.pt")):      # energy-aware MAPPO (energy.py)
                learned.append((f"mappoe_s{f.stem.split('_')[-1]}", energy_actor(f, env.nbr_matrix)[0]))
            todo = base_ctrls + extra_ctrls + learned
            if mode == "combined":
                def make(mu):
                    return [("smpc", smpc.pooled_policy(sc["params"], np.array(sc["pooled_quantiles"]), mu, base))] + taught(mu)
                todo = base_ctrls[2:] + [x for x in learned if x[0].startswith("mappo_")] + make(trailing(F))
                for name, pol in [x for x in base_ctrls[2:] + make(trailing(F_nom)) if not only or x[0].startswith(only)] if not nominal else []:
                    nominal[name] = run_day(nom, pol, 1)         # the ordinary day, with its own trailing mean
            for name, pol in todo:
                if only and not name.startswith(only):
                    continue
                a = time.time()
                R, OK = run_day(env, pol, 1)
                if name not in nominal:
                    nominal[name] = run_day(nom, pol, 1)
                Rn, OKn = nominal[name]
                row = {"reward": float(R[k0:k1][:, A].mean()), "urllc_sla": float(OK[k0:k1][:, A, 1].mean()),
                       "nominal_reward": float(Rn[k0:k1][:, A].mean()), "nominal_urllc_sla": float(OKn[k0:k1][:, A, 1].mean()),
                       "block_day_reward": float(R[:, up].mean())}
                row["drop"] = row["nominal_reward"] - row["reward"]
                res[name] = row
                if name in ("equal", "rule_fc", "rule_tuned", "mpc", "mappo_s0", "mappogate_s0", "capmappo_s0", "resmappo_s0", "lagmappo_s0",
                            "resmpc_s0"):
                    demo[f"{which}_{variant}_{name}"] = R[:, A].mean(axis=1).astype(np.float32)
                    demo[f"{which}_{variant}_{name}_nominal"] = Rn[:, A].mean(axis=1).astype(np.float32)
                print(which, variant, name, {k: round(v, 4) for k, v in row.items()}, f"({time.time() - a:.0f}s)", flush=True)
            summ = {n: res[n] for n, _ in todo if "_s" not in n}
            for fam in ("ippo", "mappo", "mappogate", "capmappo", "evmappo") + tuple(SAFE_FAM.values()) + tuple(RP_FAM.values()) + ("mappoe", "mixft", "one", "oneres", "onedir", "onegate"):
                rs = [res[n] for n in res if n.startswith(fam + "_")]
                if len(rs) < 2:
                    continue
                summ[fam] = {k: {"mean": float(np.mean([r[k] for r in rs])), "sd": float(np.std([r[k] for r in rs], ddof=1)),
                                 "min": float(np.min([r[k] for r in rs])), "max": float(np.max([r[k] for r in rs]))}
                             for k in rs[0]}
                best_base = max((n for n in ("equal", "rule_fc", "rule_tuned", "mpc") if n in res), key=lambda n: res[n]["reward"])
                summ[fam + "_vs_best"] = {"best": best_base, "gain": float(np.mean([r["reward"] for r in rs]) - res[best_base]["reward"]),
                                          "seeds_positive": int(sum(r["reward"] > res[best_base]["reward"] for r in rs)), "seeds": len(rs)}
            out["results"].setdefault(which, {})[variant] = {"summary": summ, "per_controller": res}
        if mode == "all":
            np.savez_compressed(CK / "whatif_demo.npz", **demo)
        (REP / name_out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    out["seconds"] = round(time.time() - t_start)
    (REP / name_out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", name_out, out["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all", tuple(sys.argv[2:]))
