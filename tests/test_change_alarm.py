"""change_alarm.py: the alarm fires on a change, only then, and forgets only what is older."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_self_correcting import CFG, feed  # noqa: E402
from unified import change_alarm as ca  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import self_correcting as sc  # noqa: E402

ONE = np.arange(25)[None]


def test_without_a_threshold_it_is_the_published_learner():
    a, b = ca.Alarm(ONE, tau=None), sc.Learner(ONE, "careful")
    for L in (a, b):
        feed(L, np.array([0.8, 1.3, 0.9]), np.zeros(3), 20)
    assert (a.err == b.err).all() and np.allclose(a.k, b.k) and np.allclose(a.c, b.c)


def test_no_alarm_while_the_network_stays():
    L = ca.Alarm(ONE)
    feed(L, np.array([0.8, 1.3, 0.9]), np.zeros(3), 60)
    assert not [x for x in L.alarms if x[0] > 5]


def test_alarm_after_a_change_and_only_for_the_slice_that_changed():
    L = ca.Alarm(ONE)
    feed(L, np.full(3, 0.8), np.zeros(3), 60)
    before = L.err[0, 0].copy()
    feed(L, np.array([0.8, 1.6, 0.8]), np.zeros(3), 6, seed=1)
    late = [x for x in L.alarms if x[0] > 60]
    assert late and {x[2] for x in late} == {1} and L.age[0, 1] < 10 and L.age[0, 0] == 66
    assert np.allclose(np.log(L.theta[0][0, 1]), np.log(1.6), atol=0.12)
    assert (L.err[0, 0] >= before).all()                                        # the other slices keep their evidence
    assert (L.err == np.sum([h.astype(int) for h in L.hist], axis=0)).all()     # the running count matches what is left


def test_traffic_that_is_not_carried_counts_as_a_missed_verdict():
    from unified import full_verdict as fv
    a, b, rng = fv.Full(ONE, "careful"), sc.Learner(ONE, "careful"), np.random.default_rng(3)
    for _ in range(30):
        n, rho = rng.integers(2, 17, (25, 3)).astype(float), rng.uniform(0.4, 1.0, (25, 3))
        # delays look fine at every load, but nothing above 80% is carried in full
        info = {"allocated_blocks": n, "utilisation": rho, "latency_p95_ms": np.full((25, 3), 0.1), "demand_mbps": rho, "served": np.minimum(rho, 0.79)}
        a.observe(info, CFG); b.observe(info, CFG)
    top = lambda L: L.lim / (L.theta[0][0] * (1 + L.theta[1][0] / 10))
    assert np.allclose(top(a), 0.79, atol=0.04) and (top(b) > 0.9).all()


def test_blend_starts_and_ends_at_the_two_networks():
    a, b = ps.PacketQoS(), ca.Stretched((1.35, 1.35, 1.35))
    rng, cap = np.random.default_rng(0), np.full(25, 100.0)
    n = rng.integers(1, 17, (25, 3)).astype(float)
    d = rng.uniform(0.05, 1.0, n.shape) * n / ps.N_RB * 100
    for w, x in ((0.0, a), (1.0, b)):
        p, q = ca.Blend(a, b, w).at_blocks(d, n, cap, CFG), x.at_blocks(d, n, cap, CFG)
        assert np.allclose(p["latency_p95_ms"], q["latency_p95_ms"]) and np.allclose(p["served"], q["served"])
