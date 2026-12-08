"""Robust statistics for the controller comparison, following Agarwal et al. (NeurIPS 2021) and Gorsane et al. (2022).

From paper_stats.json (one value per training seed), for each learner family and test window:
  IQM of the seeds' rewards and of their gains over the rich tuned rule, with a 95% percentile bootstrap CI (10,000 resamples)
  Cohen's d_z of the paired gain (mean / SD over seeds)
  probability of improvement P(gain > 0) over seeds
  one-sided Wilcoxon p-values with a Holm correction over the six (family x window) tests
Also measures the shared actor's CPU inference time for a 25-cell and a 10,000-cell decision.

Run: python src/unified/stats_extra.py -> reports/unified/stats_extra.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parents[2]
B = 10_000


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean())


def boot(x, f, rng):
    x = np.asarray(x, float)
    s = np.array([f(rng.choice(x, len(x), replace=True)) for _ in range(B)])
    return [round(float(np.percentile(s, 2.5)), 5), round(float(np.percentile(s, 97.5)), 5)]


def holm(ps):
    keys = sorted(ps, key=ps.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = round(running, 5)
    return out


def inference_ms():
    """Wall time of one shared-actor forward pass for every cell of a 25-cell and a 10,000-cell network (1 CPU thread)."""
    from unified.marl_v2_ppo import Actor
    res = {}
    torch.set_num_threads(1)
    actor = Actor(17)
    for n in (25, 10_000):
        x = torch.randn(n, 17)
        with torch.no_grad():
            for _ in range(5):
                torch.softmax(actor.mean(x), dim=-1)
            t = time.perf_counter()
            for _ in range(50):
                torch.softmax(actor.mean(x), dim=-1)
        res[n] = round(1000 * (time.perf_counter() - t) / 50, 3)
    res["actor_parameters"] = sum(p.numel() for p in actor.mean.parameters())
    return res


def main():
    rng = np.random.default_rng(0)
    ps = json.loads((ROOT / "reports" / "unified" / "paper_stats.json").read_text(encoding="utf-8"))
    out, pvals = {"bootstrap_resamples": B}, {}
    for w, block in ps["controllers"].items():
        out[w] = {}
        for fam, runs in block["runs"].items():
            r = [x["mean"] for x in runs]
            g = [x["gain_over_rich"] for x in runs]
            sd = float(np.std(g, ddof=1))
            p = float(stats.wilcoxon(g, alternative="greater").pvalue) if len(g) > 1 and np.any(np.array(g) != 0) else None
            pvals[f"{fam}|{w}"] = p
            out[w][fam] = {"n": len(r), "reward_iqm": round(iqm(r), 5), "reward_iqm_ci": boot(r, iqm, rng),
                           "gain_mean": round(float(np.mean(g)), 5), "gain_mean_ci_boot": boot(g, np.mean, rng),
                           "gain_iqm": round(iqm(g), 5), "gain_iqm_ci": boot(g, iqm, rng),
                           "cohens_dz": round(float(np.mean(g)) / sd, 2) if sd > 0 else None,
                           "prob_improvement": round(float(np.mean(np.array(g) > 0)), 3), "wilcoxon_p": p}
    adj = holm({k: v for k, v in pvals.items() if v is not None})
    for k, v in adj.items():
        fam, w = k.split("|")
        out[w][fam]["wilcoxon_p_holm"] = v
    out["inference_ms_cpu_single_thread"] = inference_ms()
    (ROOT / "reports" / "unified" / "stats_extra.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
