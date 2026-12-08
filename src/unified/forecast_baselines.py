"""Standard forecasting baselines and multi-step horizons for the city-wide forecaster, on the same two test windows.

Published Milan forecasters are compared on different subsets (whole grid, central 30x30, central 10x10), horizons and
metrics, so this script reports several of them for every model:

  regions   all 10,000 cells, the central 30x30 (900 cells, the subset most graph-model papers use), the 9,600 outer cells
  horizons  1, 3 and 6 steps (10, 30, 60 minutes); h = 1 on every origin, h = 3 and 6 on every third origin
  metrics   MAE and RMSE in Mbps, NRMSE (RMSE / mean demand), and MSE reduction relative to persistence

Models (all fitted on training days 0-40 without days 5-6, selected on days 41-44, never on a test window):
  persistence            d(t+h) = d(t)
  seasonal_naive_day     d(t+h) = d(t+h-144)
  seasonal_naive_week    d(t+h) = d(t+h-1008)
  time_of_day_average    per-cell training mean for that time of day
  linear                 one ridge model per slice and horizon shared by all cells, on per-cell-scaled lags
                         (last 12 values, same time yesterday and last week, the other slices now, time of day, weekend);
                         the "simple linear model" family (DLinear/NLinear) that often matches deep forecasters
  lightgbm               gradient-boosted trees on the same features
  stid                   STID (Shao et al., CIKM 2022): an MLP with node, time-of-day and day-of-week embeddings,
                         direct multi-horizon output; a strong, light spatio-temporal baseline
  tgnn_v2                the city TGNN of forecast_city_v2.py, rolled forward recursively for h > 1

Run: python src/unified/forecast_baselines.py   ->  reports/unified/forecast_baselines.json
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
from unified import forecast_city_v2 as v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
DAY, GRID, L, H = 144, 100, 12, (1, 3, 6)
WEEK = 7 * DAY
WINDOWS = fa.WINDOWS
TRAIN_END, VAL = 41 * DAY, (41, 45)
BAD_DAYS = set(v2.EXCLUDE_DAYS)
DOW0 = 4  # 1 Nov 2013 was a Friday (Monday = 0)


def regions():
    r = v2.regions()
    c = np.zeros(GRID * GRID, bool)
    for row in range(35, 65):
        c[row * GRID + 35: row * GRID + 65] = True
    return {"city_10000": r["city_10000"], "center_900": c, "outer_9600": r["outer_9600"]}


# ---------------- features for the linear and tree models ----------------
def features(X, t, h, s):
    """X: per-cell-scaled demand [T, N, 3] indexed by absolute interval - t0 (caller passes shifted t). Rows = cells."""
    hist = X[t - L + 1:t + 1, :, s].T                                    # [N, L]
    other = X[t]                                                        # [N, 3]
    yd, wk = X[t + h - DAY, :, s][:, None], X[t + h - WEEK, :, s][:, None]
    return np.concatenate([hist, yd, wk, other], axis=1)


def calendar(t_abs, h, n):
    m = ((t_abs + h) % DAY) / DAY
    we = float(((t_abs + h) // DAY + DOW0) % 7 >= 5)
    return np.tile([np.sin(2 * np.pi * m), np.cos(2 * np.pi * m), we], (n, 1))


def valid_origin(t_abs, h):
    days = {(t_abs - L + 1) // DAY, t_abs // DAY, (t_abs + h) // DAY}
    return not (days & BAD_DAYS)


def fit_tabular(Xtr, rng):
    from sklearn.linear_model import Ridge
    import lightgbm as lgb
    origins = [t for t in range(WEEK + L, TRAIN_END - max(H)) if valid_origin(t, max(H))]
    pick = rng.choice(origins, 600, replace=False)
    models = {}
    for h in H:
        for s in range(3):
            xs, ys = [], []
            for t in pick:
                cells = rng.choice(GRID * GRID, 500, replace=False)
                f = np.concatenate([features(Xtr, t, h, s), calendar(t, h, GRID * GRID)], axis=1)[cells]
                xs.append(f); ys.append(Xtr[t + h, cells, s] - Xtr[t, cells, s])
            x, y = np.concatenate(xs), np.concatenate(ys)
            models[("linear", h, s)] = Ridge(alpha=1.0).fit(x, y)
            models[("lightgbm", h, s)] = lgb.LGBMRegressor(n_estimators=200, num_leaves=63, learning_rate=0.05,
                                                            subsample=0.8, subsample_freq=1, verbose=-1).fit(x, y)
        print(f"tabular h={h} fitted on {len(y)} rows", flush=True)
    return models


# ---------------- STID ----------------
class STID(nn.Module):
    def __init__(self, n, d=32, layers=3):
        super().__init__()
        self.ts = nn.Linear(L * 3, d)
        self.node = nn.Parameter(torch.randn(n, d) * 0.1)
        self.tod = nn.Embedding(DAY, d)
        self.dow = nn.Embedding(7, d)
        hid = 4 * d
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hid, hid)) for _ in range(layers)])
        self.out = nn.Linear(hid, max(H) * 3)

    def forward(self, x, nodes, tod, dow):
        # x [B, n, L, 3] scaled history; output residual over the last value for horizons 1..6: [B, n, 6, 3]
        b, n = x.shape[:2]
        z = torch.cat([self.ts(x.reshape(b, n, -1)), self.node[nodes].expand(b, -1, -1),
                       self.tod(tod)[:, None].expand(-1, n, -1), self.dow(dow)[:, None].expand(-1, n, -1)], dim=-1)
        for blk in self.enc:
            z = z + blk(z)
        return x[:, :, -1:, :] + self.out(z).reshape(b, n, max(H), 3)


def stid_batch(X, ts, t0, nodes):
    x = np.stack([X[t - t0 - L + 1:t - t0 + 1][:, nodes].transpose(1, 0, 2) for t in ts])          # [B, n, L, 3]
    y = np.stack([X[t - t0 + 1:t - t0 + 1 + max(H)][:, nodes].transpose(1, 0, 2) for t in ts])     # [B, n, 6, 3]
    tod = torch.tensor([(t + 1) % DAY for t in ts]); dow = torch.tensor([((t + 1) // DAY + DOW0) % 7 for t in ts])
    return torch.from_numpy(x), torch.from_numpy(y), tod, dow


def train_stid(Xtr, Xval, val_t0, epochs=20, steps=1500, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = STID(GRID * GRID)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    origins = [t for t in range(L, TRAIN_END - max(H) - 1) if valid_origin(t, max(H))]
    vo = list(range(VAL[0] * DAY, VAL[1] * DAY - max(H) - 1, 7))
    best, state, hist = 1e9, None, []
    for ep in range(epochs):
        model.train()
        for _ in range(steps):
            ts = rng.choice(origins, 4); nodes = rng.choice(GRID * GRID, 1024, replace=False)
            x, y, tod, dow = stid_batch(Xtr, ts, 0, nodes)
            loss = nn.functional.smooth_l1_loss(model(x, torch.from_numpy(nodes), tod, dow), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); err = []
        with torch.no_grad():
            for i in range(0, len(vo), 8):
                nodes = np.arange(GRID * GRID)
                x, y, tod, dow = stid_batch(Xval, vo[i:i + 8], val_t0, nodes)
                err.append(((model(x, torch.from_numpy(nodes), tod, dow) - y) ** 2).mean().item())
        v = float(np.mean(err)); hist.append(round(v, 5))
        if v < best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
        print(f"stid epoch {ep}: val {v:.5f} ({time.strftime('%H:%M:%S')})", flush=True)
    model.load_state_dict(state)
    return model, hist


# ---------------- evaluation ----------------
class Acc:
    """Per-region error sums for one model and horizon."""

    def __init__(self, regs):
        self.regs = regs
        self.s = {r: {"abs": np.zeros(3), "sq": np.zeros(3), "y": np.zeros(3), "n": 0} for r in regs}
        self.cell_sq = np.zeros(GRID * GRID)

    def add(self, pred, truth):  # [k, N, 3]
        e = pred - truth
        for r, mask in self.regs.items():
            a = self.s[r]
            a["abs"] += np.abs(e[:, mask]).sum(axis=(0, 1)); a["sq"] += (e[:, mask] ** 2).sum(axis=(0, 1))
            a["y"] += truth[:, mask].sum(axis=(0, 1)); a["n"] += e[:, mask].shape[0] * mask.sum()
        self.cell_sq += (e ** 2).sum(axis=(0, 2))

    def result(self):
        out = {}
        for r, a in self.s.items():
            mse = a["sq"] / a["n"]
            out[r] = {"mae": (a["abs"] / a["n"]).round(4).tolist(), "rmse": np.sqrt(mse).round(4).tolist(),
                      "nrmse": (np.sqrt(mse) / (a["y"] / a["n"])).round(4).tolist(), "mse": mse.round(5).tolist()}
        return out


def tgnn_recursive(model, D, t0, ts, cs, h):
    """Recursive h-step TGNN forecast for each origin in ts (D is restored afterwards)."""
    out = np.zeros((len(ts), GRID * GRID, 3), np.float32)
    for i, t in enumerate(ts):
        saved = D[t + 1 - t0:t + h - t0].copy()
        for k in range(1, h + 1):
            p = v2.predict(model, D, t0, [t + k - 1], cs)[0]
            if k < h:
                D[t + k - t0] = p
        out[i] = p
        D[t + 1 - t0:t + h - t0] = saved
    return out


def main():
    torch.set_num_threads(12)
    torch.set_flush_denormal(True)  # Adam state of rarely sampled node embeddings decays into denormals, which slows CPU training many-fold
    t_start = time.time()
    rng = np.random.default_rng(0)
    grid, scale = fa.setup()
    cs, tod_mean = fa.stats(grid, scale)
    regs = regions()
    Dtr = v2.load_range(grid, scale, 0, TRAIN_END)
    Xtr = Dtr / cs; del Dtr
    val_t0 = VAL[0] * DAY - L - 1
    Xval = v2.load_range(grid, scale, val_t0, VAL[1] * DAY) / cs
    tab = fit_tabular(Xtr, rng)
    stid, stid_hist = train_stid(Xtr, Xval, val_t0)
    del Xtr, Xval
    tg = v2.CityTGNN(); ck = torch.load(v2.MODEL, weights_only=False); tg.load_state_dict(ck["state"]); tg.eval()
    tg_cs = ck["cell_scale"]
    out = {"regions": {k: int(v.sum()) for k, v in regs.items()}, "horizons": list(H), "stid_val_history": stid_hist, "results": {}}
    for wname, (d0, d1) in WINDOWS.items():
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
            preds = {"persistence": lambda: D[ts - t0], "seasonal_naive_day": lambda: D[ts + h - DAY - t0],
                     "seasonal_naive_week": lambda: D[ts + h - WEEK - t0], "time_of_day_average": lambda: tod_mean[(ts + h) % DAY]}
            accs = {}
            for name, fn in preds.items():
                accs[name] = Acc(regs); accs[name].add(fn(), truth)
            for name in ("linear", "lightgbm"):
                acc = Acc(regs)
                for i in range(0, len(ts), 24):
                    chunk = ts[i:i + 24]
                    p = np.zeros((len(chunk), GRID * GRID, 3), np.float32)
                    for s in range(3):
                        f = np.concatenate([np.concatenate([features(X, t - t0, h, s), calendar(t, h, GRID * GRID)], axis=1) for t in chunk])
                        p[:, :, s] = (tab[(name, h, s)].predict(f).reshape(len(chunk), -1) + X[chunk - t0, :, s]) * cs[:, s]
                    acc.add(np.maximum(p, 0), truth[i:i + 24])
                accs[name] = acc
            acc = Acc(regs)
            with torch.no_grad():
                nodes = np.arange(GRID * GRID)
                for i in range(0, len(ts), 8):
                    chunk = ts[i:i + 8]
                    xx = torch.from_numpy(np.stack([X[t - t0 - L + 1:t - t0 + 1].transpose(1, 0, 2) for t in chunk]))
                    tod = torch.tensor([(t + 1) % DAY for t in chunk]); dow = torch.tensor([((t + 1) // DAY + DOW0) % 7 for t in chunk])
                    p = stid(xx, torch.from_numpy(nodes), tod, dow)[:, :, h - 1].numpy() * cs
                    acc.add(np.maximum(p, 0), truth[i:i + 8])
            accs["stid"] = acc
            a = time.time()
            p = v2.predict(tg, D, t0, ts, tg_cs) if h == 1 else tgnn_recursive(tg, D, t0, ts, tg_cs, h)
            accs["tgnn_v2"] = Acc(regs); accs["tgnn_v2"].add(p, truth); del p
            print(f"{wname} h={h}: tgnn {time.time() - a:.0f}s", flush=True)
            hres = {k: v.result() for k, v in accs.items()}
            for k in hres:
                for r in regs:
                    hres[k][r]["better_than_persistence"] = (1 - np.array(hres[k][r]["mse"]) / np.array(hres["persistence"][r]["mse"])).round(4).tolist()
            hres["cells_beating_persistence"] = {k: round(float((v.cell_sq < accs["persistence"].cell_sq).mean()), 4) for k, v in accs.items()}
            hres["origins"] = int(len(ts))
            res[f"h{h}"] = hres
            print(wname, f"h={h}", {k: hres[k]["city_10000"]["better_than_persistence"] for k in accs}, flush=True)
            out["results"][wname] = res
            partial = ROOT / "reports" / "unified" / "forecast_baselines.partial.json"
            partial.write_text(json.dumps(out, indent=2), encoding="utf-8")
        out["results"][wname] = res
        del D, X
    out["seconds"] = round(time.time() - t_start)
    path = ROOT / "reports" / "unified" / "forecast_baselines.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path, out["seconds"], "s")


if __name__ == "__main__":
    main()
