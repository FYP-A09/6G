"""Seed variability of the city forecasters, and a Graph WaveNet baseline.

forecast_baselines.py trains every learned forecaster once (seed 0). This script adds seeds 1 and 2 for
the TGNN, STID, ridge and LightGBM (for the tabular models the seed changes the sampled training rows),
and trains Graph WaveNet (Wu et al., IJCAI 2019) with seeds 0-2 under the same budget as the TGNN
(20 epochs x 1,500 random 32x32 patches, best epoch on validation days 41-44).

Graph WaveNet here: gated dilated temporal convolutions (dilations 1, 2, 4, 1, 2; kernel 2) on the same
nine input features as the TGNN, each followed by a graph convolution over the 4-neighbour grid and over
an adaptive adjacency softmax(relu(E1 E2^T)) learned from node embeddings of all 10,000 cells, skip
connections, and a head that predicts the per-cell-scaled residual over the last value for 1..6 steps
at once. At test time the city is tiled with overlapping 32x32 patches and each cell takes the
prediction of the patch whose centre is nearest.

Commands (each writes its own file, so they can run in parallel):
  python src/unified/forecast_seeds.py train tgnn 1      -> data/processed/unified/tgnn_city_v2_seed1.pt
  python src/unified/forecast_seeds.py train gwn 0       -> data/processed/unified/gwn_city_seed0.pt
  python src/unified/forecast_seeds.py train stid 1      -> data/processed/unified/stid_city_seed1.pt
  python src/unified/forecast_seeds.py eval tgnn 1       -> reports/unified/forecast_seeds/tgnn_s1.json
  python src/unified/forecast_seeds.py eval tabular 1    -> reports/unified/forecast_seeds/tabular_s1.json
  python src/unified/forecast_seeds.py summary           -> reports/unified/forecast_seeds.json
Seed 0 of the TGNN, STID, ridge and LightGBM is read from forecast_baselines.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import forecast_ablation as fa  # noqa: E402
from unified import forecast_baselines as fb  # noqa: E402
from unified import forecast_city_v2 as v2  # noqa: E402
from unified.forecast_transformers import MODELS as TF_MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
OUTD = ROOT / "reports" / "unified" / "forecast_seeds"
DAY, GRID, L, H, WEEK = fb.DAY, fb.GRID, fb.L, fb.H, fb.WEEK
PATCH, F_IN = v2.PATCH, v2.F_IN
GW = 12  # Graph WaveNet history (two hours), as in the original model and in STID; the TGNN uses v2.WINDOW = 6
HMAX = max(H)
TILES = (0, 23, 45, 68)  # patch origins per axis; 68 + 32 = 100


def idx(r, c):
    return np.array([(r + i) * GRID + c + j for i in range(PATCH) for j in range(PATCH)])


def grid_adjacency():
    ei = v2.edge_index_for(range(PATCH), range(PATCH))
    n = PATCH * PATCH
    deg = torch.bincount(ei[1], minlength=n).float()
    return torch.sparse_coo_tensor(torch.stack([ei[1], ei[0]]), 1.0 / deg[ei[1]], (n, n)).coalesce()


class GWN(nn.Module):
    def __init__(self, n_nodes=GRID * GRID, c=32, skip=64, emb=10, dil=(1, 2, 4, 1, 2)):
        super().__init__()
        self.start = nn.Linear(F_IN, c)
        self.e1 = nn.Parameter(torch.randn(n_nodes, emb) * 0.1)
        self.e2 = nn.Parameter(torch.randn(n_nodes, emb) * 0.1)
        self.filt = nn.ModuleList([nn.Conv1d(c, c, 2, dilation=d) for d in dil])
        self.gate = nn.ModuleList([nn.Conv1d(c, c, 2, dilation=d) for d in dil])
        self.gconv = nn.ModuleList([nn.Linear(3 * c, c) for _ in dil])
        self.skip = nn.ModuleList([nn.Linear(c, skip) for _ in dil])
        self.norm = nn.ModuleList([nn.LayerNorm(c) for _ in dil])
        self.end = nn.Sequential(nn.ReLU(), nn.Linear(skip, 128), nn.ReLU(), nn.Linear(128, HMAX * 3))

    def forward(self, x, cells, A):
        # x [B, n, T, F] (TGNN features, per-cell scaled); returns [B, n, 6, 3] scaled demand for t+1..t+6
        b, n, T, _ = x.shape
        last = x[:, :, -1, 0:3]
        cells_t = torch.as_tensor(cells)
        adp = torch.softmax(torch.relu(self.e1[cells_t] @ self.e2[cells_t].T), dim=1)
        h, skip = self.start(x), 0
        for i in range(len(self.filt)):
            res = h
            z = h.permute(0, 1, 3, 2).reshape(b * n, -1, T)
            z = torch.tanh(self.filt[i](z)) * torch.sigmoid(self.gate[i](z))
            T = z.shape[-1]
            z = z.reshape(b, n, -1, T).permute(0, 1, 3, 2)                          # [B, n, T, c]
            skip = skip + self.skip[i](z[:, :, -1])
            flat = z.permute(1, 0, 2, 3).reshape(n, -1)
            ax = torch.sparse.mm(A, flat).reshape(n, b, T, -1).permute(1, 0, 2, 3)
            aa = (adp @ flat).reshape(n, b, T, -1).permute(1, 0, 2, 3)
            h = self.norm[i](self.gconv[i](torch.cat([z, ax, aa], -1)) + res[:, :, -T:])
        return torch.relu(last[:, :, None] + self.end(skip).reshape(b, n, HMAX, 3))


def gwn_windows(D, ts, cells, cs, t0):
    """The TGNN's nine features (v2.make_window) over a GW-step history: [B, n, GW, F]."""
    old = v2.WINDOW
    v2.WINDOW = GW
    try:
        return torch.stack([v2.make_window(D, int(t), cells, cs, t0) for t in ts])
    finally:
        v2.WINDOW = old


def ckpt_name(kind, seed):
    return f"gwn_city_seed{seed}.pt" if kind == "gwn" else f"{kind}_city_seed{seed}.pt"


def train_gwn(seed, epochs=20, steps=1500, kind="gwn"):
    """Graph WaveNet, or a transformer of forecast_transformers.py, under the same budget and protocol."""
    grid, scale = fa.setup()
    cs, _ = fa.stats(grid, scale)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    D = v2.load_range(grid, scale, 0, v2.VAL_DAYS[1] * DAY)
    A = grid_adjacency()
    model = GWN() if kind == "gwn" else TF_MODELS[kind]()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    bad = set(v2.EXCLUDE_DAYS)
    fit_t = np.array([t for t in range(DAY + GW, v2.TRAIN_DAYS[1] * DAY - HMAX)
                      if not ({(t + k) // DAY for k in range(1, HMAX + 1)} & bad)])
    val_t = np.arange(v2.VAL_DAYS[0] * DAY, v2.VAL_DAYS[1] * DAY - HMAX, 7)
    val_patches = ((34, 34), (2, 2), (60, 10), (10, 64), (66, 66), (45, 45))

    def loss_at(r, c, t):
        cells = idx(r, c)
        y = torch.from_numpy(np.ascontiguousarray((D[t + 1:t + 1 + HMAX][:, cells] / cs[cells]).transpose(1, 0, 2)))[None]
        return nn.functional.smooth_l1_loss(model(gwn_windows(D, [t], cells, cs, 0), cells, A), y, beta=0.1)

    best, state, hist, t_start = float("inf"), None, [], time.time()
    for ep in range(epochs):
        a = time.time(); model.train()
        for _ in range(steps):
            r, c = rng.integers(0, GRID - PATCH + 1, 2)
            opt.zero_grad(); loss_at(r, c, int(rng.choice(fit_t))).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([loss_at(r, c, int(t)).item() for r, c in val_patches for t in val_t[::3]]))
        hist.append(round(v, 5))
        if v < best:
            best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
        print(f"{kind} s{seed} epoch {ep + 1}/{epochs}: val {v:.5f} ({time.time() - a:.0f}s)", flush=True)
    torch.save({"state": state, "cell_scale": cs, "val_history": hist, "seconds": round(time.time() - t_start),
                "params": sum(p.numel() for p in model.parameters())}, CK / ckpt_name(kind, seed))


def gwn_predict(model, D, t0, ts, cs, h, chunk=8):
    A = grid_adjacency()
    near = lambda k: int(np.argmin([abs(k - (o + PATCH / 2 - 0.5)) for o in TILES]))
    owner_r = np.array([near(k) for k in range(GRID)])
    out = np.zeros((len(ts), GRID * GRID, 3), np.float32)
    with torch.no_grad():
        for ri, r0 in enumerate(TILES):
            for ci, c0 in enumerate(TILES):
                cells = idx(r0, c0)
                rows, cols = cells // GRID, cells % GRID
                keep = (owner_r[rows] == ri) & (owner_r[cols] == ci)
                for i in range(0, len(ts), chunk):
                    p = model(gwn_windows(D, ts[i:i + chunk], cells, cs, t0), cells, A)[:, :, h - 1].numpy()
                    out[i:i + chunk, cells[keep]] = p[:, keep] * cs[cells[keep]]
    return out


def train(kind, seed):
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    torch.set_flush_denormal(True)
    if kind == "gwn" or kind in TF_MODELS:
        return train_gwn(seed, kind=kind)
    grid, scale = fa.setup()
    cs, _ = fa.stats(grid, scale)
    if kind == "tgnn":
        t = time.time()
        model, hist = v2.train(grid, scale, cs, seed=seed)
        torch.save({"state": model.state_dict(), "cell_scale": cs, "val_history": hist, "seconds": round(time.time() - t)},
                   CK / f"tgnn_city_v2_seed{seed}.pt")
    elif kind == "stid":
        Xtr = v2.load_range(grid, scale, 0, fb.TRAIN_END) / cs
        val_t0 = fb.VAL[0] * DAY - L - 1
        Xval = v2.load_range(grid, scale, val_t0, fb.VAL[1] * DAY) / cs
        model, hist = fb.train_stid(Xtr, Xval, val_t0, seed=seed)
        torch.save({"state": model.state_dict(), "val_history": hist}, CK / f"stid_city_seed{seed}.pt")
    print("saved", kind, seed, flush=True)


def evaluate(kind, seed):
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    torch.set_flush_denormal(True)
    t_start = time.time()
    grid, scale = fa.setup()
    cs, _ = fa.stats(grid, scale)
    regs = fb.regions()
    if kind == "tabular":
        Xtr = v2.load_range(grid, scale, 0, fb.TRAIN_END) / cs
        tab = fb.fit_tabular(Xtr, np.random.default_rng(seed)); del Xtr
        names = ("linear", "lightgbm")
    else:
        path = {"tgnn": f"tgnn_city_v2_seed{seed}.pt", "stid": f"stid_city_seed{seed}.pt"}.get(kind) or ckpt_name(kind, seed)
        ck = torch.load(CK / path, weights_only=False)
        model = ({"tgnn": v2.CityTGNN, "stid": lambda: fb.STID(GRID * GRID), "gwn": GWN} | TF_MODELS)[kind]()
        model.load_state_dict(ck["state"]); model.eval()
        mcs = ck.get("cell_scale", cs)
        names = (kind,)
    out = {"kind": kind, "seed": seed, "results": {}}
    for wname, (d0, d1) in fb.WINDOWS.items():
        t0 = d0 * DAY - WEEK - L - 1
        end = min(d1 * DAY, grid.shape[0])
        D = v2.load_range(grid, scale, t0, end)
        X = D / cs
        res = {}
        for h in H:
            ts = np.arange(d0 * DAY - 1, end - h)
            if h > 1:
                ts = ts[::3]
            truth = D[ts + h - t0]
            accs = {"persistence": fb.Acc(regs)}
            accs["persistence"].add(D[ts - t0], truth)
            if kind == "tabular":
                for name in names:
                    acc = fb.Acc(regs)
                    for i in range(0, len(ts), 24):
                        chunk = ts[i:i + 24]
                        p = np.zeros((len(chunk), GRID * GRID, 3), np.float32)
                        for s in range(3):
                            f = np.concatenate([np.concatenate([fb.features(X, t - t0, h, s), fb.calendar(t, h, GRID * GRID)], axis=1) for t in chunk])
                            p[:, :, s] = (tab[(name, h, s)].predict(f).reshape(len(chunk), -1) + X[chunk - t0, :, s]) * cs[:, s]
                        acc.add(np.maximum(p, 0), truth[i:i + 24])
                    accs[name] = acc
            elif kind == "stid":
                acc = fb.Acc(regs)
                with torch.no_grad():
                    nodes = np.arange(GRID * GRID)
                    for i in range(0, len(ts), 8):
                        chunk = ts[i:i + 8]
                        xx = torch.from_numpy(np.stack([X[t - t0 - L + 1:t - t0 + 1].transpose(1, 0, 2) for t in chunk]))
                        tod = torch.tensor([(t + 1) % DAY for t in chunk]); dow = torch.tensor([((t + 1) // DAY + fb.DOW0) % 7 for t in chunk])
                        p = model(xx, torch.from_numpy(nodes), tod, dow)[:, :, h - 1].numpy() * cs
                        acc.add(np.maximum(p, 0), truth[i:i + 8])
                accs["stid"] = acc
            elif kind == "tgnn":
                p = v2.predict(model, D, t0, ts, mcs) if h == 1 else fb.tgnn_recursive(model, D, t0, ts, mcs, h)
                accs["tgnn"] = fb.Acc(regs); accs["tgnn"].add(p, truth)
            else:
                accs[kind] = fb.Acc(regs); accs[kind].add(gwn_predict(model, D, t0, ts, mcs, h), truth)
            hres = {k: v.result() for k, v in accs.items()}
            for k in hres:
                for r in regs:
                    hres[k][r]["better_than_persistence"] = (1 - np.array(hres[k][r]["mse"]) / np.array(hres["persistence"][r]["mse"])).round(4).tolist()
            hres["cells_beating_persistence"] = {k: round(float((v.cell_sq < accs["persistence"].cell_sq).mean()), 4) for k, v in accs.items()}
            res[f"h{h}"] = hres
            print(kind, seed, wname, f"h={h}", {k: hres[k]["city_10000"]["better_than_persistence"] for k in accs if k != "persistence"},
                  f"({time.time() - t_start:.0f}s)", flush=True)
        out["results"][wname] = res
        del D, X
    out["seconds"] = round(time.time() - t_start)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f"{kind}_s{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", kind, seed, out["seconds"], "s", flush=True)


def summary():
    """Mean and sample standard deviation over seeds of the MSE reduction relative to persistence."""
    base = json.loads((ROOT / "reports" / "unified" / "forecast_baselines.json").read_text(encoding="utf-8"))["results"]
    alias = {"linear": "linear", "lightgbm": "lightgbm", "stid": "stid", "tgnn": "tgnn_v2"}
    runs = {}  # model -> list of results[window][h][region] -> better_than_persistence
    for m, bkey in alias.items():
        runs.setdefault(m, []).append({w: {h: {r: base[w][h][bkey][r]["better_than_persistence"] for r in ("city_10000", "center_900")}
                                           for h in ("h1", "h3", "h6")} for w in base})
    for f in sorted(OUTD.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for m in [k for k in d["results"]["week"]["h1"] if k not in ("persistence", "cells_beating_persistence")]:
            runs.setdefault(m, []).append({w: {h: {r: d["results"][w][h][m][r]["better_than_persistence"] for r in ("city_10000", "center_900")}
                                               for h in ("h1", "h3", "h6")} for w in d["results"]})
    out = {"seeds": {m: len(v) for m, v in runs.items()}, "results": {}}
    for m, rs in runs.items():
        for w in rs[0]:
            for h in rs[0][w]:
                for r in rs[0][w][h]:
                    a = np.array([x[w][h][r] for x in rs])              # [seeds, 3 slices]
                    mean_sl = a.mean(axis=1)                             # slice-mean reduction per seed
                    out["results"].setdefault(w, {}).setdefault(h, {}).setdefault(m, {})[r] = {
                        "per_slice_mean": a.mean(axis=0).round(4).tolist(),
                        "per_slice_sd": (a.std(axis=0, ddof=1) if len(a) > 1 else np.zeros(3)).round(4).tolist(),
                        "slice_mean": round(float(mean_sl.mean()), 4),
                        "slice_mean_sd": round(float(mean_sl.std(ddof=1)) if len(a) > 1 else 0.0, 4),
                        "per_seed_slice_mean": mean_sl.round(4).tolist()}
    path = ROOT / "reports" / "unified" / "forecast_seeds.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path, out["seeds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(sys.argv[2], int(sys.argv[3]))
    elif cmd == "eval":
        evaluate(sys.argv[2], int(sys.argv[3]))
    else:
        summary()
