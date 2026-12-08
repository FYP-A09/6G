"""Ablation of the city forecaster (v2) and a graph-free baseline, on two test windows.

forecast_city_v2.py trains one model with three ingredients at once: graph message passing (GraphSAGE),
a per-cell demand scale, and training patches drawn from the whole city. The thesis listed "no ablation
of its parts and no graph-free baseline" as an open item. Each variant below removes one ingredient and is
trained with exactly the v2 budget (20 epochs x 1500 patch steps, cosine learning rate, best epoch on
validation days 41-44, same seed):

  no_graph      the two GraphSAGE layers are replaced by per-cell linear layers (same width): a GRU that
                never sees a neighbour, i.e. a graph-free recurrent forecaster
  global_scale  one scale per service for the whole city (the median cell's typical daily 95th percentile)
                instead of one per cell
  core_only     every training patch is the central 32 x 32 block, so the model never sees the periphery
                (the controlled version of the 100-cell failure in forecast_city.json)

Test windows (never used for training or model selection):
  week     16-22 Dec 2013 (days 45-51), the window used everywhere else in the project
  holiday  23-31 Dec 2013 (days 52-60), Christmas and the days around it: a shift in the daily pattern

Run: python src/unified/forecast_ablation.py train <variant>    (variant in no_graph, global_scale, core_only)
     python src/unified/forecast_ablation.py report              -> reports/unified/forecast_ablation.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unified import forecast_city_v2 as v2  # noqa: E402
from unified.data import GRID, load_block_activity  # noqa: E402
from unified.env import ModelConfig, demand_scale  # noqa: E402
from unified.showcase import MILAN  # noqa: E402
from unified.twin_dataset import BASE, START, full_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "processed" / "unified"
DAY, WINDOW, PATCH = v2.DAY, v2.WINDOW, v2.PATCH
VARIANTS = ("no_graph", "global_scale", "core_only")
WINDOWS = {"week": (45, 52), "holiday": (52, 61)}
CORE_ORIGIN = (34, 34)   # the central 32 x 32 patch (rows/cols 34-65), which contains the 10 x 10 experiment block


class LocalLayer(nn.Module):
    """Drop-in replacement for GraphSAGELayer that ignores the graph."""

    def __init__(self, f_in, f_out):
        super().__init__()
        self.lin = nn.Linear(f_in, f_out)

    def forward(self, x, edge_index):
        return torch.relu(self.lin(x))


def make_model(variant: str) -> v2.CityTGNN:
    model = v2.CityTGNN()
    if variant == "no_graph":
        model.sage = nn.ModuleList([LocalLayer(v2.F_IN, 64), LocalLayer(64, 64)])
    return model


def stats(grid, scale):
    """Per-cell scale and time-of-day mean from the training days only (as in forecast_city_v2.main)."""
    acc, p95_parts = np.zeros((DAY, GRID * GRID, 3)), []
    days = [d for d in range(*v2.TRAIN_DAYS) if d not in v2.EXCLUDE_DAYS]
    for d in days:
        day = v2.load_range(grid, scale, d * DAY, (d + 1) * DAY)
        acc += day
        p95_parts.append(np.percentile(day, 95, axis=0))
    p95 = np.median(np.stack(p95_parts), axis=0)
    cs = np.maximum(p95, 0.01 * np.percentile(p95, 95, axis=0)).astype(np.float32)
    return cs, (acc / len(days)).astype(np.float32)


def cell_scale_for(variant: str, cs: np.ndarray) -> np.ndarray:
    if variant == "global_scale":
        return np.broadcast_to(np.median(cs, axis=0), cs.shape).astype(np.float32).copy()
    return cs


def setup():
    cfg = ModelConfig()
    block = load_block_activity(MILAN)
    scale = demand_scale(block["activity"][:720], cfg).astype(np.float32)
    grid = full_grid(BASE / "milan_full_grid_62d.npy")
    return grid, scale


def train(variant: str, epochs=20, steps=1500, seed=0):
    torch.set_num_threads(4)
    grid, scale = setup()
    cs_cell, _ = stats(grid, scale)
    cs = cell_scale_for(variant, cs_cell)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = v2.load_range(grid, scale, 0, v2.VAL_DAYS[1] * DAY)
    ei = v2.edge_index_for(range(PATCH), range(PATCH))
    model = make_model(variant)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    fit_t = np.array([t for t in range(DAY + WINDOW, v2.TRAIN_DAYS[1] * DAY - 1) if (t + 1) // DAY not in v2.EXCLUDE_DAYS])
    val_t = np.arange(v2.VAL_DAYS[0] * DAY, v2.VAL_DAYS[1] * DAY - 1, 7)
    # validation uses the same six city-wide patches as v2 for every variant, so selection is comparable
    val_patches = ((34, 34), (2, 2), (60, 10), (10, 64), (66, 66), (45, 45))
    idx = lambda r, c: np.array([(r + i) * GRID + c + j for i in range(PATCH) for j in range(PATCH)])

    def loss_at(cells, t):
        x = v2.make_window(D, t, cells, cs, 0)
        y = torch.from_numpy(D[t + 1][cells] / cs[cells])
        return nn.functional.smooth_l1_loss(model(x, ei), y, beta=0.1)

    best, best_state, hist, t_start = float("inf"), None, [], time.time()
    for ep in range(epochs):
        a = time.time(); model.train()
        for _ in range(steps):
            r, c = CORE_ORIGIN if variant == "core_only" else rng.integers(0, GRID - PATCH + 1, 2)
            opt.zero_grad(); loss_at(idx(r, c), int(rng.choice(fit_t))).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            # validation loss in the v2 per-cell units, so variants are selected on the same scale
            v = float(np.mean([nn.functional.smooth_l1_loss(model(v2.make_window(D, int(t), idx(r, c), cs, 0), ei) * torch.from_numpy(cs[idx(r, c)] / cs_cell[idx(r, c)]),
                                                            torch.from_numpy(D[int(t) + 1][idx(r, c)] / cs_cell[idx(r, c)]), beta=0.1).item()
                               for r, c in val_patches for t in val_t[::3]]))
        hist.append(round(v, 5))
        if v < best:
            best, best_state = v, {k: p.clone() for k, p in model.state_dict().items()}
        print(f"{variant} epoch {ep + 1}/{epochs}: val loss {v:.5f} ({time.time() - a:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    torch.save({"state": model.state_dict(), "cell_scale": cs, "val_history": hist, "seconds": round(time.time() - t_start)},
               CK / f"tgnn_city_ablation_{variant}.pt")
    print("saved", variant)


def load_variant(name):
    if name == "tgnn_v2":
        ck = torch.load(v2.MODEL, weights_only=False)
        model = v2.CityTGNN()
    else:
        ck = torch.load(CK / f"tgnn_city_ablation_{name}.pt", weights_only=False)
        model = make_model(name)
    model.load_state_dict(ck["state"]); model.eval()
    return model, ck["cell_scale"], ck


def report():
    torch.set_num_threads(12)
    t_start = time.time()
    grid, scale = setup()
    cs_cell, tod_mean = stats(grid, scale)
    names = ["tgnn_v2"] + [v for v in VARIANTS if (CK / f"tgnn_city_ablation_{v}.pt").exists()]
    regions = v2.regions()
    out = {"variants": names, "windows": {k: {"days": list(w), "dates": f"{START + dt.timedelta(w[0])} to {START + dt.timedelta(w[1] - 1)}"}
                                          for k, w in WINDOWS.items()}, "results": {}, "training": {}}
    for name in names[1:]:
        ck = torch.load(CK / f"tgnn_city_ablation_{name}.pt", weights_only=False)
        out["training"][name] = {"val_history": ck["val_history"], "seconds": ck["seconds"]}
    for wname, (d0, d1) in WINDOWS.items():
        t0 = d0 * DAY - DAY - WINDOW
        end = min(d1 * DAY, grid.shape[0])
        D = v2.load_range(grid, scale, t0, end)
        ts = np.arange(d0 * DAY - 1, end - 1)
        truth = D[ts + 1 - t0]
        fc = {"persistence": D[ts - t0], "same_time_yesterday": D[ts + 1 - DAY - t0], "time_of_day_average": tod_mean[(ts + 1) % DAY]}
        for name in names:
            a = time.time()
            model, cs, _ = load_variant(name)
            fc[name] = v2.predict(model, D, t0, ts, cs)
            print(f"{wname}: {name} predicted in {time.time() - a:.0f}s", flush=True)
        res = {}
        for rname, mask in regions.items():
            rep = {}
            for k, f in fc.items():
                err = f[:, mask] - truth[:, mask]
                rep[k] = {"mse": (err ** 2).mean(axis=(0, 1)).round(5).tolist(), "mae": np.abs(err).mean(axis=(0, 1)).round(5).tolist()}
            for k in fc:
                rep[k]["better_than_persistence"] = (1 - np.array(rep[k]["mse"]) / np.array(rep["persistence"]["mse"])).round(4).tolist()
            res[rname] = rep
        # share of the 10,000 cells on which each model beats persistence (MSE over the window, summed over services)
        per_cell = {k: ((f - truth) ** 2).mean(axis=0).sum(axis=1) for k, f in fc.items()}
        res["cells_beating_persistence"] = {k: round(float((per_cell[k] < per_cell["persistence"]).mean()), 4) for k in fc}
        out["results"][wname] = res
        del D, fc
    out["seconds"] = round(time.time() - t_start)
    path = ROOT / "reports" / "unified" / "forecast_ablation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for wname, res in out["results"].items():
        print(wname, {k: v["better_than_persistence"] for k, v in res["city_10000"].items()})
    print("wrote", path)


if __name__ == "__main__":
    train(sys.argv[2]) if sys.argv[1] == "train" else report()
