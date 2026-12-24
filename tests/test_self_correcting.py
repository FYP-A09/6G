"""self_correcting.py: what the learner sees, keeps and forgets."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402
from unified.env import ModelConfig  # noqa: E402

CFG = ModelConfig()


def feed(learner, k, c, steps, seed=0):
    """Intervals of a network whose delay target is met exactly where the corrected twin with (k, c) says so."""
    rng, tgt, lim = np.random.default_rng(seed), np.array(CFG.target_latency_ms), rt.load_limits()
    for _ in range(steps):
        n, u = rng.integers(1, 30, (learner.n_cells, 3)).astype(float), rng.uniform(0.05, 1.0, (learner.n_cells, 3))
        met = u * k * (1 + c / n) <= lim
        learner.observe({"allocated_blocks": n, "utilisation": u, "latency_p95_ms": np.where(met, tgt / 10, tgt * 10)}, CFG)


@pytest.mark.parametrize("mode", ["careful", "bold", "canary"])
def test_recovers_a_known_network(mode):
    L = sc.Learner(np.arange(50).reshape(2, 25), mode)
    k, c = np.array([0.8, 1.3, 0.9]), np.array([0.0, 2.0, 1.0])      # a limit above full load could not be seen
    feed(L, k, c, 40)
    assert np.allclose(np.log(L.theta[0]), np.log(k), atol=0.08) and np.allclose(L.theta[1], c, atol=0.5)


def test_forgets_the_old_network():
    L = sc.Learner(np.arange(25)[None], "careful", window=30)
    feed(L, np.full(3, 0.8), np.zeros(3), 40)
    feed(L, np.full(3, 1.5), np.zeros(3), 30, seed=1)
    assert np.allclose(np.log(L.theta[0]), np.log(1.5), atol=0.08)
    assert len(L.hist) == 30 and (L.err == np.sum([h.astype(int) for h in L.hist], axis=0)).all()


def test_starts_as_the_twin_and_one_canary_explores():
    L = sc.Learner(np.arange(25)[None], "canary")
    assert np.allclose(L.k, 1, atol=0.01) and (L.c == 0).all()       # the grid's nearest value to 1
    feed(L, np.ones(3), np.zeros(3), 1)
    assert ((L.k != L.theta[0][0]) | (L.c != L.theta[1][0])).any(axis=1).sum() <= 1


def test_blocks_learn_apart():
    L = sc.Learner(np.arange(50).reshape(2, 25), "careful")
    n, u = np.full((50, 3), 10.0), np.full((50, 3), 0.5)
    late = np.concatenate([np.full((25, 3), 1e6), np.full((25, 3), 1e-6)])
    L.observe({"allocated_blocks": n, "utilisation": u, "latency_p95_ms": late}, CFG)
    assert (L.k[:25] > 1).any() and np.allclose(L.k[25:], 1, atol=0.01)


def test_internal_model_is_the_published_correction():
    """Same verdicts as robust_twin's corrected twin, except where the 4,000-bin table rounds the load."""
    th = (np.array([0.7, 0.8, 1.1]), np.array([0.4, 1.2, 0.0]), True)
    L, rng = sc.Learner(np.arange(25)[None], "careful"), np.random.default_rng(0)
    L.k[:], L.c[:] = th[0], th[1]
    cap, n = np.full(25, 100.0), rng.integers(1, 40, (8, 25, 3)).astype(float)
    d = rng.uniform(0, 1.2, n.shape) * n / ps.N_RB * 100
    a, b = L.at_blocks(d, n, cap, CFG), rt.Ensemble(nets=[th]).exact(d, n, cap, CFG)
    assert (a["sla_ok"] == b).mean() > 0.995
