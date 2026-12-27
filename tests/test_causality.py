"""No controller and no forecaster input may depend on anything that happens after the decision.

At interval t a controller may know the demand and the forecast made at t, the capacity that holds at t, and its own past. Here
everything later (demand, later forecasts, faults and interference that start at t+1) is replaced by other values, and every
controller must still take exactly the same action. The controllers with perfect information are the positive control: they must react."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from unified import combined, energy, marl_v2, marl_v2_gate, mpc_baseline, residual_plus, smpc, uq_mpc  # noqa: E402
from unified import forecast_baselines as fb  # noqa: E402
from unified import forecast_city_v2 as v2  # noqa: E402
from unified import forecast_seeds as fs  # noqa: E402
from unified import packet_surface as ps  # noqa: E402
from unified import robust_twin as rt  # noqa: E402
from unified import self_correcting as sc  # noqa: E402
from unified import smpc_distill as sd  # noqa: E402
from unified.env import ModelConfig, equal_split, headroom  # noqa: E402
from unified.marl_v2_ppo import PPO  # noqa: E402
from unified.marl_v2_safe import base_split  # noqa: E402
from unified.marl_v2_safe import wrap as safe_wrap  # noqa: E402
from unified.whatif import gated  # noqa: E402

DAY, N = 144, 25
P = {"H": 1, "kappa": 1.0, "lam": 0.05}


def traffic(days, seed=0):
    """A daily cycle with noise that stays high enough for the splits to matter, [T, N, 3] Mbps."""
    g = np.random.default_rng(seed)
    t = np.arange(days * DAY)[:, None, None]
    level = np.array([28.0, 6.0, 5.0]) * g.uniform(0.6, 1.4, (1, N, 3))
    d = level * (1 + 0.6 * np.sin(2 * np.pi * t / DAY)) * np.exp(g.normal(0, 0.25, (days * DAY, N, 3)))
    return d.astype(np.float32)


@pytest.fixture(scope="module")
def world():
    D = traffic(47)
    F = (D * np.exp(np.random.default_rng(1).normal(0, 0.15, D.shape))).astype(np.float32)
    pl = smpc.Planner(D, F, *smpc.profile(D))
    a, b = smpc.VAL
    ts = np.arange(a * DAY, b * DAY - 1)
    res = np.stack([(D[t + 1] - pl.fh(t, 1)) / pl.mu[t] for t in ts])
    blk = ((ts + 1) % DAY) * smpc.BLOCKS // DAY
    Rp = np.stack([np.quantile(res[blk == k].reshape(-1, 3), smpc.LEVELS, axis=0) for k in range(smpc.BLOCKS)], axis=-1)
    return D, F, pl, Rp


def actor(n_in, mode="mappo"):
    torch.manual_seed(3)
    return PPO(N, n_in, np.zeros((N, N)), mode, 0).policy


def controllers(D, F, pl, Rp, base):
    """Every kind of controller of the study; the learners have random weights, since only what they can see matters here."""
    mp = {"m_e": 0.1, "m_u": 0.5, "m_m": 0.5, "lam": 0.0}
    Q = uq_mpc.residual_quantiles(D, F)
    a17 = actor(17)
    residual = safe_wrap(actor(21), True, False)
    all_in = combined.wrap(actor(25), True, pl.mu, base)
    ps._G.update(smpc=smpc, p=P)
    ps._C.update(mu=pl.mu[base:], Rp=Rp, base=base)
    learner = sc.Learner(np.arange(N)[None], "careful")
    fixed = rt.Ensemble(nets=[(np.array([0.7, 0.8, 1.1]), np.array([0.4, 1.2, 0.0]), True)])
    return {
        "equal": equal_split, "rule_current": lambda e, o: headroom(e, o, "current"), "rule_forecast": lambda e, o: headroom(e, o, "forecast"),
        "rule_blocks": ps.rule((0.4, 0.4, 1)), "mpc_current": mpc_baseline.mpc_policy("current", mp), "mpc_forecast": mpc_baseline.mpc_policy("forecast", mp),
        "mpc_packet": ps.informed(mpc_baseline, mpc_baseline.mpc_policy("forecast", mp)),
        "uq_mpc": uq_mpc.uq_policy(Q, {"a": [0.7, 0.8, 0.8], "lam": 0.0}, base),
        "smpc_h1": smpc.smpc_policy(pl, P, base), "smpc_h3": smpc.smpc_policy(pl, dict(P, H=3), base),
        "smpc_pooled": smpc.pooled_policy(P, Rp, pl.mu[base:], base), "smpc_corrected": rt.fast_smpc(fixed),
        "smpc_packet": rt.fast_smpc(ps.PacketQoS()), "smpc_self": rt.fast_smpc(sc._Model(learner)),
        "energy_rule": energy.rule_e(0.5), "energy_mpc": energy.mpc_e(mp, 0.1),
        "ppo": a17, "distilled": sd.with_mu(actor(20), pl.mu, base), "residual": residual, "residual_mpc": residual_plus.wrap(actor(21), "mpc"),
        "combined": all_in, "ppo_gate": gated(a17), "combined_gate": gated(all_in),
        "ppo_gate_packet": ps.informed(marl_v2_gate, gated(a17)), "residual_base": lambda e, o: base_split(e),
    }


ORACLES = {"rule_oracle": lambda e, o: headroom(e, o, "oracle"),
           "mpc_oracle": mpc_baseline.mpc_policy("oracle", {"m_e": 0.0, "m_u": 0.0, "m_m": 0.0, "lam": 0.0})}


def scrambled(D, F, base, seed):
    """An environment on day 45 with events, and a function that rewrites its future after interval t."""
    env = ps.EventEnv(D[base:].copy(), marl_v2.nbrs(), ModelConfig(), episode_len=DAY, forecast=F[base:].copy(), cap_obs=False, events=False)
    g = np.random.default_rng(seed)
    env.capacity_factor[:] = g.uniform(0.5, 1.0, env.capacity_factor.shape)
    env.coupling_factor[:] = g.uniform(1.0, 2.0, env.coupling_factor.shape)

    def rewrite(t):
        k = env.T - t - 1
        env.demand[t + 1:] *= np.exp(g.normal(0, 1.0, (k, N, 3))).astype(np.float32)
        env.forecast[t + 1:] *= np.exp(g.normal(0, 1.0, (k, N, 3))).astype(np.float32)
        env.capacity_factor[t + 1:] = g.uniform(0.2, 1.0, (k, N))
        env.coupling_factor[t + 1:] = g.uniform(1.0, 4.0, (k, N))
    return env, rewrite


def test_no_controller_sees_the_future(world):
    D, F, pl, Rp = world
    base = 45 * DAY - 1
    pols = controllers(D, F, pl, Rp, base)
    env, rewrite = scrambled(D, F, base, 5)
    obs = env.reset(start=1)
    env.t_end, seen, reacts = DAY, set(), {k: 0 for k in ORACLES}
    for step in range(60):
        o1, before = env._obs(), {k: np.array(p(env, env._obs())) for k, p in (pols | ORACLES).items()}
        if step % 6 == 0:
            rewrite(env.t)
            o2 = env._obs()
            assert np.array_equal(o1, o2)
            for k, p in pols.items():
                assert np.array_equal(before[k], np.array(p(env, o2))), f"{k} depends on what happens after interval {env.t}"
            for k, p in ORACLES.items():
                reacts[k] += not np.array_equal(before[k], np.array(p(env, o2)))
        for k in pols:
            if not np.allclose(before[k], before["equal"]):
                seen.add(k)
        obs, *_ = env.step(before["smpc_h1"])
    assert all(v >= 9 for v in reacts.values())                         # the test can see a dependence where there is one
    assert seen == set(pols) - {"equal"}


def test_forecast_inputs_end_at_the_origin():
    g = np.random.default_rng(0)
    D, cs, cells, t = g.random((20 * DAY, 100, 3)).astype(np.float32), np.ones((100, 3), np.float32), np.arange(100), 12 * DAY + 50
    E = D.copy()
    E[t + 1:] = g.random(E[t + 1:].shape)
    assert torch.equal(v2.make_window(D, t, cells, cs, 0), v2.make_window(E, t, cells, cs, 0))
    assert torch.equal(fs.gwn_windows(D, [t], cells, cs, 0), fs.gwn_windows(E, [t], cells, cs, 0))
    for h in fb.H:
        assert np.array_equal(fb.features(D, t, h, 1), fb.features(E, t, h, 1))
    x, y = fb.stid_batch(D, [t], 0, cells)[:2], fb.stid_batch(E, [t], 0, cells)[:2]
    assert torch.equal(x[0], y[0]) and not torch.equal(x[1], y[1])       # the inputs stay, the targets change


def test_nothing_is_calibrated_on_test_days(world):
    D, F, pl, _ = world
    D2, F2 = D.copy(), F.copy()
    D2[45 * DAY:], F2[45 * DAY - 1:] = traffic(2, 9), 3.0
    other = smpc.Planner(D2, F2, *smpc.profile(D2))
    assert np.array_equal(pl.P, other.P)
    assert all(np.array_equal(pl.R[h], other.R[h]) for h in pl.R)
    a, b = uq_mpc.residual_quantiles(D, F), uq_mpc.residual_quantiles(D2, F2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    t = 46 * DAY
    F3 = F.copy(); F3[t + 1:] = 7.0
    assert np.array_equal(smpc.trailing_mean(F)[:t + 1], smpc.trailing_mean(F3)[:t + 1])


def test_split_of_days():
    """Training, validation and test days are disjoint and in this order in every module."""
    assert v2.TRAIN_DAYS == (0, 41) and v2.VAL_DAYS == (41, 45) and v2.TEST_DAYS[0] == 45
    assert marl_v2.TRAIN_DAYS == (1, 41) and marl_v2.TEST_DAYS[0] == 45
    assert smpc.VAL == uq_mpc.VAL == fb.VAL == (41, 45) and fb.TRAIN_END == 41 * DAY
    assert max(sc.DEV_DAYS) < 41 and min(ps.CENTRE_DAYS) == 45


def test_gate_judges_with_the_real_capacity_and_decides_with_the_known_one():
    D = traffic(2)
    env = ps.EventEnv(D, marl_v2.nbrs(), ModelConfig(), episode_len=DAY, forecast=D.copy(), cap_obs=False, events=False)
    env.reset(start=10)
    env.capacity_factor[11:] = 0.3                                       # a fault that begins with the next interval
    a, d = np.tile([0.5, 0.25, 0.25, 0.0], (N, 1)), env.demand[11].astype(float)
    known, real = marl_v2_gate.predicted_reward(env, a, d), marl_v2_gate.predicted_reward(env, a, d, truth=True)
    _, r, *_ = env.step(a)
    assert np.allclose(real, r) and (known > real).any()
