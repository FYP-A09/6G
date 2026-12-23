"""The ensemble's nominal member must be the twin's own model, and its distortions must act in the stated direction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unified import env as envmod  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified.env import ModelConfig  # noqa: E402
from unified.marl_v2_events import EventEnv  # noqa: E402


def _case():
    rng = np.random.default_rng(0)
    cap = rng.uniform(70, 100, 400)
    share = rng.dirichlet([4, 2, 2, 1], 400)[:, :3]
    return rng.uniform(0, 1.1, (400, 3)) * share * cap[:, None], share * cap[:, None], cap


def test_nominal_member_is_the_surrogate():
    d, a, cap = _case()
    p, q = envmod.qos(d, a, ModelConfig()), rt.model_qos(rt.NOMINAL, d, a, cap, ModelConfig())
    assert all(np.array_equal(p[k], q[k]) for k in p)


def test_nominal_env_reproduces_eventenv_and_restores_qos():
    rng, keep = np.random.default_rng(1), envmod.qos
    D = rng.uniform(1, 30, (60, 4, 3)).astype(np.float32)
    nb, kw = [[1, 2], [0, 3], [0, 3], [1, 2]], dict(forecast=D, cap_obs=False, events=False, episode_len=36)
    x, y = EventEnv(D, nb, ModelConfig(), **kw), rt.ModelEnv(D, nb, ModelConfig(), **kw)
    x.reset(start=0); y.reset(start=0)
    for _ in range(20):
        a = rng.dirichlet(np.ones(4), 4)
        assert np.array_equal(x.step(a)[1], y.step(a)[1])
    assert envmod.qos is keep


def test_heavier_factor_and_small_partitions_only_hurt():
    d, a, cap = _case()
    ok = lambda th: rt.model_qos(th, d, a, cap, ModelConfig())["sla_ok"]
    assert (ok((np.full(3, 1.4), 0.0, False)) <= ok(rt.NOMINAL)).all() and (ok((np.full(3, 0.7), 0.0, False)) >= ok(rt.NOMINAL)).all()
    assert (ok((np.ones(3), 3.0, True)) <= ok((np.ones(3), 0.0, True))).all()


def test_ensemble_table_matches_its_members():
    d, a, cap = _case()
    e, n = rt.Ensemble(4), rt.ps.PacketQoS.blocks(a / cap[:, None])
    got, want = e.at_blocks(d, n, cap, ModelConfig()), e.exact(d, n, cap, ModelConfig())
    # demands of up to 1% beyond the partition still carry the required 99%; the table rounds them, and loads next to a limit, down
    assert (np.abs(got["sla_ok"] - want) < 1e-6).mean() > 0.985 and np.abs(got["sla_ok"] - want).mean() < 0.01
    assert np.allclose(got["served"], np.minimum(d, n / rt.N_RB * cap[:, None]))


def test_corner_blocks_partition_each_corner_and_avoid_the_centre():
    from unified.whatif import CELLS
    assert np.array_equal(np.sort(rt.corner_blocks().ravel()), np.arange(900))
    assert not set(np.concatenate([rt.corner_cells(k) for k in range(4)])) & set(CELLS)


def test_calibration_recovers_a_known_network(monkeypatch):
    lim, k, c = rt.load_limits(), np.array([0.8, 0.6, 0.7]), np.array([1.0, 2.0, 0.6])
    n, u = (x.ravel().astype(float) for x in np.meshgrid(rt.ps.RBS, np.linspace(0.05, 1.0, 20)))
    truth = lambda i: u * k[i] * (1 + c[i] / n) <= lim[i]
    monkeypatch.setattr(rt, "measured_points", lambda: [np.stack([n, u, truth(i)], axis=1) for i in range(3)])
    ks, cs, whole = rt.calibrate(None, 0)
    fit = [(u * ks[i] * (1 + cs[i] / n) <= lim[i]) == truth(i) for i in range(3)]
    assert whole and np.mean(fit) > 0.98
    zero = rt.calibrate(0, 0)
    assert (zero[0] == 1).all() and (zero[1] == 0).all()
