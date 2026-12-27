"""Do the results hold in other places? Milan outside its centre now, the province of Trentino once its data can be downloaded.

Everything is fixed in docs/Protocol_Other_Regions.md before any controller is scored: controllers and weights, the correction of the
twin, the packet-level network, the residual quantiles and the forecaster all come from Milan's centre unchanged.

Run: python src/unified/other_region.py fetch                      -> the Trentino files, one day at a time, checked against their MD5 sums
     python src/unified/other_region.py data <region>              -> demand and forecast of the 32 busiest blocks (outer | trentino)
     python src/unified/other_region.py rehearse                   -> reproduces known scores of Milan's centre with this file's code
     python src/unified/other_region.py score <region> [workers]   -> reports/unified/other_region_<region>.json
Set FYP_TWIN_BASE to the folder that holds milan_full_grid_62d.npy.
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import other_networks as on  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402
from unified.env import ModelConfig  # noqa: E402

DAY, SIZE, BLOCKS, DAYS = ps.DAY, 5, 32, 62
MODES = ("same", "sized")
RAW = ps.CK.parent.parent / "raw" / "trentino_telecom_italia"
GRID_FILE, ACTIVITY = RAW / "trentino-grid.geojson", ps.CK.parent / "unified_twin_local" / "trentino_grid_62d.npy"
SERVER, DATASETS = "https://dataverse.harvard.edu", {"traffic": "doi:10.7910/DVN/QLCABU", "grid": "doi:10.7910/DVN/FZRVSX"}
NAMES = ["smpc", "smpc_informed", "cal:0:0", "mpc", "rule_tuned", "rule_block"] + [f"act:24:{d}" for d in range(3)] + [f"self:{s}" for s in range(3)]
NAMES += [f"{f}:{s}" for f in ("mappo", "res", "mixft", "one", "cal") for s in range(10)]
PAIRS = [("act:24", "smpc"), ("self", "smpc"), ("smpc_informed", "smpc"), ("cal:0", "smpc"), ("act:24", "cal:0"), ("act:24", "self"), ("mappo", "smpc"), ("mappo", "mpc"),
         ("mappo", "rule_tuned"), ("res", "mappo"), ("mixft", "mappo"), ("one", "mappo"), ("cal", "mappo"), ("cal", "act:24"), ("mappo", "act:24")]


def cache(region):
    return ps.CK / f"other_region_{region}.npz"


# ---------- download ----------
def web(url, timeout):
    """Opens an address; certificates are checked against certifi's list where it is installed, because Python's own can be out of date."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    return urllib.request.urlopen(url, timeout=timeout, context=ctx)


def listing(doi):
    """[{id, name, bytes, md5}] of a Dataverse dataset."""
    with web(f"{SERVER}/api/datasets/:persistentId/?persistentId={doi}", timeout=60) as r:
        files = json.load(r)["data"]["latestVersion"]["files"]
    return [{"id": f["dataFile"]["id"], "name": f["dataFile"]["filename"], "bytes": f["dataFile"]["filesize"], "md5": f["dataFile"]["md5"]} for f in files]


def download(entry, path):
    """Stores the file gzipped (the disk is small) and returns its text; the MD5 sum is that of the original bytes."""
    if not path.exists():
        with web(f"{SERVER}/api/access/datafile/{entry['id']}", timeout=120) as r:
            raw = r.read()
        if hashlib.md5(raw).hexdigest() != entry["md5"]:
            raise OSError(f"{entry['name']}: MD5 sum differs")
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(gzip.compress(raw, 6))
        tmp.replace(path)
    return path


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    grid = next(f for f in listing(DATASETS["grid"]) if f["name"].endswith("geojson"))
    GRID_FILE.write_bytes(gzip.decompress(download(grid, RAW / (grid["name"] + ".gz")).read_bytes()))
    days = sorted((f for f in listing(DATASETS["traffic"]) if f["name"].startswith("sms-call-internet-tn")), key=lambda f: f["name"])
    print(len(days), "daily files,", round(sum(f["bytes"] for f in days) / 1e9, 2), "GB before compression", flush=True)
    if len(days) != DAYS:
        raise SystemExit(f"expected {DAYS} daily files")
    (RAW / "files.json").write_text(json.dumps([grid, *days], indent=1), encoding="utf-8")
    for i, f in enumerate(days):
        t0 = time.time()
        download(f, RAW / (f["name"] + ".gz"))
        print(f"{i + 1}/{DAYS} {f['name']} {time.time() - t0:.0f}s", flush=True)
    build_activity()


def build_activity(files=None, ids=None):
    """[62 * 144, cells, 3] activity (internet, call, SMS), as twin_dataset.full_grid does for Milan."""
    from milan_features import aggregate_one_day
    from unified.twin_dataset import START
    ids = lattice(GRID_FILE)[0] if ids is None else ids
    files = sorted(RAW.glob("sms-call-internet-tn-*.gz")) if files is None else files
    col = np.full(max(ids) + 1, -1); col[ids] = np.arange(len(ids))
    ACTIVITY.parent.mkdir(parents=True, exist_ok=True)
    tmp = ACTIVITY.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(files) * DAY, len(ids), 3))
    for k, f in enumerate(files):
        day = aggregate_one_day(str(f))
        midnight = dt.datetime.combine(START + dt.timedelta(k), dt.time(), dt.timezone.utc) - dt.timedelta(hours=1)          # CET
        i = ((day["time_interval_ms"].to_numpy() - int(midnight.timestamp() * 1000)) // 600_000).astype(int)
        sq = day["square_id"].to_numpy()
        ok = (i >= 0) & (i < DAY) & (sq < len(col))
        ok[ok] &= col[sq[ok]] >= 0
        if ok.mean() < 0.95:
            raise ValueError(f"{f}: {1 - ok.mean():.0%} of the rows are outside the day or the grid")
        for c, v in enumerate((day["internet_traffic"], day["call_in"] + day["call_out"], day["sms_in"] + day["sms_out"])):
            out[k * DAY + i[ok], col[sq[ok]], c] = v.to_numpy()[ok]
    out.flush()
    del out
    tmp.replace(ACTIVITY)


def lattice(path):
    """Cell ids of a grid file and their (row, column), found from the edges that neighbouring squares share."""
    cells = {}
    for f in json.loads(Path(path).read_text(encoding="utf-8"))["features"]:
        ring = np.array(f["geometry"]["coordinates"][0], float).reshape(-1, 2)[:4]
        cells[int(f["properties"].get("cellId", f.get("id")))] = ring
    ids = sorted(cells)
    width = np.median([np.ptp(cells[i][:, 0]) for i in ids])
    key = lambda p: (round(p[0] / width * 20), round(p[1] / width * 20))
    edges = {}
    for i in ids:
        ring = cells[i]
        for a in range(4):
            mid = (ring[a] + ring[(a + 1) % 4]) / 2
            for dx in (-1, 0, 1):                                    # rounding may put the two copies of a midpoint into adjacent bins
                for dy in (-1, 0, 1):
                    k = key(mid)
                    edges.setdefault((k[0] + dx, k[1] + dy), set()).add(i)
    near = {i: set() for i in ids}
    for i in ids:
        for a in range(4):
            near[i] |= edges[key((cells[i][a] + cells[i][(a + 1) % 4]) / 2)] - {i}
    centre = {i: cells[i].mean(axis=0) for i in ids}
    pos, groups = {}, []
    for s in ids:
        if s in pos:
            continue
        pos[s], todo, group = (0, 0), [s], [s]
        while todo:
            i = todo.pop()
            for j in near[i] - pos.keys():
                d = centre[j] - centre[i]
                step = (0, int(np.sign(d[0]))) if abs(d[0]) > abs(d[1]) else (int(np.sign(d[1])), 0)
                pos[j] = (pos[i][0] + step[0], pos[i][1] + step[1])
                todo.append(j); group.append(j)
        groups.append(group)
    main = sorted(max(groups, key=len))                              # cells not joined to the main part cannot belong to a full block with it
    rc = np.array([pos[i] for i in main])
    return np.array(main), rc - rc.min(axis=0)


# ---------- the 32 blocks ----------
def neighbours(rc):
    at = {tuple(p): i for i, p in enumerate(rc)}
    return [[at[q] for q in ((r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c)) if q in at] for r, c in rc.tolist()]


def busiest(rc, load, blocked=None):
    """The BLOCKS busiest 5x5 tiles whose 25 cells all exist, as indices into rc [32, 25], busiest first."""
    at = {tuple(p): i for i, p in enumerate(rc.tolist())}
    tiles = []
    for r in range(0, rc[:, 0].max() + 1, SIZE):
        for c in range(0, rc[:, 1].max() + 1, SIZE):
            ix = [at.get((r + i, c + j), -1) for i in range(SIZE) for j in range(SIZE)]
            if min(ix) >= 0 and not (blocked is not None and blocked[ix].any()):
                tiles.append(ix)
    tiles = np.array(tiles)
    return tiles[np.argsort(-load[tiles].mean(axis=1), kind="stable")[:BLOCKS]]


def grow(cells, nb):
    return sorted(set(cells) | {j for i in cells for j in nb[i]})


def data(region):
    import torch
    from unified import forecast_ablation as fa
    from unified import forecast_city_v2 as v2
    from unified.data import GRID, block_cells
    torch.set_num_threads(4)
    t0 = time.time()
    milan, scale = fa.setup()
    ck = torch.load(v2.MODEL, weights_only=False)
    model = v2.CityTGNN(); model.load_state_dict(ck["state"]); model.eval()
    if region == "outer":
        act, rc = milan, np.array([divmod(i, GRID) for i in range(GRID * GRID)])
        blocked = ((rc >= 35) & (rc < 65)).all(axis=1)
        cs = ck["cell_scale"]
    else:
        act, (_, rc), blocked, cs = np.load(ACTIVITY, mmap_mode="r"), lattice(GRID_FILE), None, None
    load, p95 = np.zeros(len(rc)), []
    days = [d for d in range(*v2.TRAIN_DAYS) if d not in v2.EXCLUDE_DAYS]
    for d in days:
        x = np.asarray(act[d * DAY:(d + 1) * DAY]) * scale
        load += x.sum(axis=(0, 2)) / DAY / len(days)
        if cs is None:
            p95.append(np.percentile(x, 95, axis=0))
    if cs is None:                                                  # the forecaster's per-cell scale, by forecast_city_v2's rule
        p = np.median(np.stack(p95), axis=0)
        cs = np.maximum(p, 0.01 * np.percentile(p, 95, axis=0)).astype(np.float32)
    nb = neighbours(rc)
    T = busiest(rc, load, blocked)
    inside = T.ravel().tolist()
    ring = [i for i in grow(inside, nb) if i not in set(inside)]     # one ring of neighbours, so that the blocks' edges see interference
    cells = np.array(ring + inside)                                  # blocks last: self_correcting.Learner takes the largest index as the last cell
    wide = np.array(grow(grow(cells.tolist(), nb), nb))              # two more rings, all that two graph layers can see
    at = {g: i for i, g in enumerate(wide.tolist())}
    edges = torch.tensor([[at[j] for i in wide.tolist() for j in nb[i] if j in at], [at[i] for i in wide.tolist() for j in nb[i] if j in at]])
    keep = np.array([at[g] for g in cells.tolist()])
    base = (ps.CENTRE_DAYS[0] - 1) * DAY - 1                         # index 0 = the last interval of day 43, as in packet_surface.centre_data
    ts, first = np.arange(base, ps.CENTRE_DAYS[1] * DAY + 1), base - DAY - v2.WINDOW
    D = np.asarray(act[first:ts[-1] + 2])[:, wide] * scale
    F = np.zeros((len(ts), len(cells), 3), np.float32)
    with torch.no_grad():
        for k, t in enumerate(ts):
            F[k] = (model(v2.make_window(D, t, np.arange(len(wide)), cs[wide], first), edges).numpy() * cs[wide])[keep]
    local = np.full(len(rc), -1); local[cells] = np.arange(len(cells))
    blocks = local[T]
    early = np.asarray(act[:5 * DAY])[:, cells] * scale
    centre = np.asarray(milan[:5 * DAY])[:, [c - 1 for c in block_cells(5)]] * scale
    ref, factor = np.percentile(centre.reshape(-1, 3), 95, axis=0), np.ones((len(cells), 3), np.float32)
    f = np.array([ref / np.maximum(np.percentile(early[:, b].reshape(-1, 3), 95, axis=0), 1e-6) for b in blocks])
    dist = np.abs(rc[cells][:, None] - rc[T][:, 12][None]).max(axis=2)
    factor[:] = f[dist.argmin(axis=1)]                               # a ring cell takes the factor of the nearest block
    for b, v in zip(blocks, f):
        factor[b] = v
    x = D[base - first:base - first + len(ts)][:, keep].astype(np.float32)
    per = lambda y: 1 - ((F[:-1][:, blocks] - y[1:][:, blocks]) ** 2).mean(axis=(0, 1, 2)) / ((y[:-1][:, blocks] - y[1:][:, blocks]) ** 2).mean(axis=(0, 1, 2))
    np.savez_compressed(cache(region + "_data"), demand=x, forecast=F, factor=factor, blocks=blocks, rc=rc[cells], load=load[T].mean(axis=1), better_than_persistence=per(x))
    print(region, len(rc), "cells,", len(cells), "in the environment; Mbps per cell of the blocks", np.round(load[T].mean(axis=1), 1).tolist(), "factors", np.round(np.median(f, axis=0), 2),
          "forecast error below persistence", per(x).round(3), f"{time.time() - t0:.0f}s")


# ---------- scoring ----------
_E = {}


def _init(region):
    on._init("base")
    if region == "centre":
        _E.update(T=ps.tiles(), same=(ps._C["envs"]["packet"], ps._C["mu"]))
        return
    ps._C["envs"].clear()
    z = np.load(cache(region + "_data"))
    nb = neighbours(z["rc"])
    _E["T"] = z["blocks"]
    for mode in MODES:
        k = z["factor"] if mode == "sized" else np.float32(1.0)
        D, F = (z["demand"] * k).astype(np.float32), (z["forecast"] * k).astype(np.float32)
        _E[mode] = (ps.PacketEnv(D, nb, ModelConfig(), episode_len=DAY, forecast=F, cap_obs=False, events=False), ps._G["smpc"].trailing_mean(F))


def _job(job):
    """All days of one controller in one setting: rewards [days, 32] and SLA [days, 3]."""
    name, mode, days = job
    env, ps._C["mu"] = _E[mode]
    fam, T, R, U = name.split(":"), _E["T"], [], []
    if fam[0] == "self":
        L = sc.Learner(T, "careful", int(fam[1]))
        pol = rt.fast_smpc(sc._Model(L))
        for d in days:
            r, u = sc.day(env, pol, sc.start_of(d), L)
            R.append(r[:, T].mean(axis=(0, 2))); U.append(u[T].mean(axis=(0, 1)))
        return name, mode, np.array(R), np.array(U)
    keep, pol = rt.policy, on._policy(name, "base")
    if pol is not None:
        rt.policy = lambda *_: pol
    try:
        for d in days:
            r, u = rt._run_day(name, env, sc.start_of(d), None, "packet")
            R.append(r[T].mean(axis=1)); U.append(u[T].mean(axis=(0, 1)))
    finally:
        rt.policy = keep
    return name, mode, np.array(R), np.array(U)


def rehearse():
    """The same code on the 32 blocks of Milan's centre has to give the scores that were published before."""
    _init("centre")
    old, day = np.load(ps.CK / "other_networks_base.npz"), 45
    for name in ("smpc", "smpc_informed", "act:24:0", "mappo:0", "one:3"):
        _, _, R, _ = _job((name, "same", [day]))
        gap = float(np.abs(R[0] - old[f"{name}|{day}"][:-3]).max())
        print(name, "largest difference over the 32 blocks", gap)
        assert gap < 1e-6
    _, _, R, _ = _job(("self:0", "same", [45, 46]))
    gap = float(np.abs(R - np.load(sc.CACHE / "stay_base_careful_0.npz")["R"][:2].mean(axis=1)).max())
    print("self:0 largest difference", gap)
    assert gap < 1e-6


def score(region, workers=4):
    from scipy.stats import wilcoxon
    t0, path, acc = time.time(), cache(region), {}
    if path.exists():
        with np.load(path) as z:                                 # closed again, or Windows would not let it be replaced
            acc = {k: z[k] for k in z.files}
    days = list(range(*ps.CENTRE_DAYS))
    jobs = [(n, m, days) for n in NAMES for m in MODES if f"{n}|{m}" not in acc]
    jobs.sort(key=lambda j: (j[0][:4] != "self", j[0].split(":")[0] not in ("smpc", "smpc_informed", "act") and j[0] != "cal:0:0"))
    with Pool(workers, initializer=_init, initargs=(region,)) as pool:
        for i, (n, m, R, U) in enumerate(pool.imap_unordered(_job, jobs)):
            acc[f"{n}|{m}"] = np.concatenate([R, U], axis=1)
            tmp = path.with_suffix(".tmp.npz")                      # a run that stops while writing must not damage the finished scores
            np.savez(tmp, **acc)
            tmp.replace(path)
            print(f"{i + 1}/{len(jobs)} {n} {m} {time.time() - t0:.0f}s", flush=True)
    z = np.load(cache(region + "_data"))
    square = [tuple(p) for p in (z["rc"][z["blocks"][:, 12]] // 10).tolist()]
    names = sorted(set(square))
    group = np.array([names.index(q) for q in square])
    out = {"region": region, "blocks": BLOCKS, "squares": len(names), "cells": len(z["rc"]), "load_mbps_per_cell": z["load"].round(2).tolist(),
           "forecast_better_than_persistence": z["better_than_persistence"].round(3).tolist(), "median_factor": np.median(z["factor"][z["blocks"][:, 0]], axis=0).round(2).tolist(), "settings": {}}
    for mode in MODES:
        for w, wd in rt.WINS.items():
            ix, groups, tab, res = [days.index(d) for d in wd], {}, {}, {"summary": {}, "comparisons": {}}
            for n in NAMES:
                groups.setdefault(n.rpartition(":")[0] or n, []).append(acc[f"{n}|{mode}"][ix])
            for g, x in groups.items():
                x = np.array(x)                                      # [runs, days, 32 + 3]
                tab[g] = x[:, :, :BLOCKS].mean(axis=(0, 1))
                res["summary"][g] = {"reward": round(float(tab[g].mean()), 4), "runs": len(x), "min": round(float(x[:, :, :BLOCKS].mean(axis=(1, 2)).min()), 4),
                                     "max": round(float(x[:, :, :BLOCKS].mean(axis=(1, 2)).max()), 4), "sla": x[:, :, BLOCKS:].mean(axis=(0, 1)).round(4).tolist()}
            gain = float((tab["smpc_informed"] - tab["smpc"]).mean())
            for g in ("act:24", "self", "cal:0"):
                res["summary"][g]["share_of_informed_gain"] = round(float((tab[g] - tab["smpc"]).mean()) / gain, 3)
            for a, b in PAIRS:
                g = tab[a] - tab[b]
                s = np.array([g[group == k].mean() for k in range(len(names))])
                res["comparisons"][f"{a}-{b}"] = {"mean": round(float(g.mean()), 5), "blocks_above": int((g > 0).sum()), "p": float(wilcoxon(g).pvalue) if g.any() else 1.0,
                                                  "p_squares": float(wilcoxon(s).pvalue) if s.any() else 1.0, "squares_above": int((s > 0).sum())}
            res["per_block"] = {g: v.round(5).tolist() for g, v in tab.items()}
            out["settings"].setdefault(mode, {})[w] = res
    for g in ("act:24", "self"):                                     # Holm over the two settings, held-out week
        p = {m: out["settings"][m]["week"]["comparisons"][f"{g}-smpc"]["p"] for m in MODES}
        for m, v in sc._holm(p).items():
            out["settings"][m]["week"]["comparisons"][f"{g}-smpc"]["p_holm"] = v
    out["seconds"] = round(time.time() - t0)
    (ps.REP / f"other_region_{region}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m in MODES:
        for w in rt.WINS:
            r = out["settings"][m][w]
            print(m, w, {g: v["reward"] for g, v in r["summary"].items()}, {g: r["summary"][g]["share_of_informed_gain"] for g in ("act:24", "self", "cal:0")})


if __name__ == "__main__":
    a = sys.argv
    {"fetch": fetch, "data": lambda: data(a[2]), "rehearse": rehearse, "score": lambda: score(a[2], int(a[3]) if len(a) > 3 else 4)}[a[1]]()
