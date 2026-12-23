"""Tests for the extension experiments: Graph WaveNet, the chunked city-scale MPC, and the conformal MPC."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from unified.data import block_cells, grid_neighbours
from unified.env import ModelConfig, UnifiedSlicingEnv


def _env(n_side=3, T=40, seed=0):
    rng = np.random.default_rng(seed)
    cells = block_cells(n_side)
    demand = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(T, n_side * n_side, 3))
    forecast = demand * rng.uniform(0.8, 1.2, size=demand.shape)
    return UnifiedSlicingEnv(demand, grid_neighbours(cells), ModelConfig(), episode_len=10, start_range=(0, 5), forecast=forecast)


def test_gwn_predicts_six_steps_for_every_node():
    from unified import forecast_seeds as fs
    torch.manual_seed(0)
    model = fs.GWN()
    cells = fs.idx(10, 20)
    x = torch.rand(2, len(cells), fs.GW, fs.F_IN)
    out = model(x, cells, fs.grid_adjacency())
    assert out.shape == (2, len(cells), 6, 3)
    assert torch.all(out >= 0)                       # demand forecasts are clipped at zero


def test_gwn_tiles_cover_every_cell_once():
    from unified import forecast_seeds as fs
    near = lambda k: int(np.argmin([abs(k - (o + fs.PATCH / 2 - 0.5)) for o in fs.TILES]))
    for k in range(100):
        o = fs.TILES[near(k)]
        assert o <= k < o + fs.PATCH                # the owning tile contains the cell


def test_chunked_city_mpc_matches_the_unchunked_mpc():
    from unified.city_control import mpc_city
    from unified.mpc_baseline import mpc_policy
    p = {"m_e": 0.1, "m_u": 0.25, "m_m": 0.25, "lam": 0.05}
    env = _env()
    env.reset(start=3)
    np.testing.assert_allclose(mpc_city(p, chunk=4)(env, None), mpc_policy("forecast", p)(env, None))


def test_conformal_mpc_returns_valid_shares_and_quantiles_are_monotone():
    from unified import uq_mpc
    env = _env()
    N = env.N
    Q = {a: np.full((N, 3, uq_mpc.BLOCKS), 5.0 * a) for a in uq_mpc.ALPHAS}
    pol = uq_mpc.uq_policy(Q, {"a": [0.5, 0.9, 0.9], "lam": 0.0}, base=0)
    env.reset(start=2)
    act = pol(env, None)
    assert act.shape == (N, 4)
    np.testing.assert_allclose(act.sum(axis=1), 1.0)
    assert np.all(act >= 0)


def test_residual_quantiles_increase_with_alpha():
    from unified import uq_mpc
    rng = np.random.default_rng(1)
    T = uq_mpc.VAL[1] * uq_mpc.DAY + 2
    D = rng.uniform(0, 50, size=(T, 4, 3))
    F = D + rng.normal(0, 3, size=D.shape)
    Q = uq_mpc.residual_quantiles(D, F)
    a = sorted(Q)
    for lo, hi in zip(a, a[1:]):
        assert np.all(Q[hi] >= Q[lo] - 1e-9)


def test_whatif_event_shape_has_ramps_and_plateau():
    from unified.whatif import shape, slot
    s = shape(slot(19), slot(22), ramp=3)
    assert s[slot(19)] == 1.0 and s[slot(22) - 1] == 1.0 and s[slot(12)] == 0.0
    assert 0 < s[slot(19) - 1] < 1 and 0 < s[slot(22)] < 1
    assert np.all(np.diff(s[slot(18):slot(19) + 1]) >= 0)


def test_capacity_factor_lowers_capacity_only_where_applied():
    env = _env()
    env.reset(start=0)
    full = env.capacity_at(1).copy()
    env.capacity_factor = np.ones((env.T, env.N)); env.capacity_factor[1, 0] = 0.6
    cap = env.capacity_at(1)
    assert cap[0] == pytest.approx(0.6 * full[0]) and np.allclose(cap[1:], full[1:])


def test_event_env_adds_capacity_input_and_restores_after_each_episode():
    from unified.marl_v2_events import EventEnv
    rng = np.random.default_rng(1)
    cells = block_cells(5)
    demand = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(200, 25, 3))
    env = EventEnv(demand, grid_neighbours(cells), ModelConfig(), episode_len=36, start_range=(0, 150),
                   forecast=demand.copy(), cap_obs=True, events=True, p_event=1.0, event_seed=3)
    assert env.obs_dim == 18 and env.reset().shape == (25, 18)
    for _ in range(20):
        env.reset()
        assert env.last_event is not None
        a, b = env._dirty
        outside = np.ones(env.T, bool); outside[a:b] = False
        assert np.allclose(env.demand[outside], env.base_demand[outside])
        assert np.all(env.capacity_factor[outside] == 1.0) and np.all(env.coupling_factor[outside] == 1.0)


def test_energy_power_model_and_penalised_reward():
    from unified.energy import P_FLOOR, P_ON, EnergyEnv, mpc_e, power
    assert power(np.array([1.0]))[0] == P_ON and power(np.array([0.0]))[0] == P_FLOOR
    rng = np.random.default_rng(2)
    cells = block_cells(3)
    demand = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(40, 9, 3))
    env = EnergyEnv(demand, grid_neighbours(cells), ModelConfig(), episode_len=10, start_range=(0, 5), forecast=demand.copy(), beta=0.2)
    env.reset(start=0)
    act = np.tile([0.4, 0.2, 0.1, 0.3], (9, 1))
    _, r, _, _, info = env.step(act)
    assert np.allclose(info["active"], 0.7) and np.allclose(r, info["service_reward"] - 0.2 * 0.7)
    p = {"m_e": 0.1, "m_u": 0.25, "m_m": 0.25, "lam": 0.0}
    env.reset(start=0)
    a0, a1 = mpc_e(p, 0.0)(env, None), mpc_e(p, 5.0)(env, None)
    assert np.allclose(a0.sum(axis=1), 1) and a1[:, 3].mean() >= a0[:, 3].mean()


@pytest.mark.parametrize("kind", ["patchtst", "itrans"])
def test_transformer_forecasters_predict_six_steps_as_a_nonnegative_residual(kind):
    from unified.forecast_transformers import MODELS
    torch.manual_seed(0)
    model = MODELS[kind]().eval()
    x = torch.rand(2, 16, 12, 9)
    y = model(x, None, None)
    assert y.shape == (2, 16, 6, 3) and bool((y >= 0).all())
    if kind == "patchtst":   # channel independence: a change in one cell does not move another cell's forecast
        x2 = x.clone(); x2[:, 3] += 1.0
        assert torch.allclose(model(x2, None, None)[:, 5], y[:, 5], atol=1e-6)


def test_residual_actor_starts_at_the_rule_and_lagrangian_penalises_urllc_violation():
    from unified.marl_v2_safe import SafeEnv, base_split, combine, wrap
    rng = np.random.default_rng(4)
    cells = block_cells(5)
    demand = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(80, 25, 3))
    kw = dict(episode_len=10, start_range=(0, 50), forecast=demand.copy(), events=False, cap_obs=False)
    env = SafeEnv(demand, grid_neighbours(cells), ModelConfig(), residual=True, **kw)
    obs = env.reset(start=0)
    assert env.obs_dim == 21 and obs.shape == (25, 21) and np.allclose(obs[:, -4:], base_split(env))
    uniform = np.full((25, 4), 0.25, np.float32)                 # softmax(0): the zero-initialised residual
    assert np.allclose(combine(base_split(env), uniform), base_split(env), atol=1e-6)
    pol = wrap(lambda e, o: np.full((o.shape[0], 4), 0.25, np.float32), residual=True, cap_obs=False)
    assert np.allclose(pol(env, obs[:, :17]), base_split(env), atol=1e-6)
    lag = SafeEnv(demand, grid_neighbours(cells), ModelConfig(), lagrange=True, **kw)
    lag.lam = 2.0
    lag.reset(start=0)
    starve = np.tile([0.97, 0.01, 0.01, 0.01], (25, 1))       # URLLC starved: violations everywhere
    _, r, team, _, info = lag.step(starve)
    c = info["urllc_violation"]
    assert c.mean() > 0.5
    plain = 0.5 * r + 0.5 * (lag.nbr_matrix @ r)
    assert np.allclose(team, plain - 2.0 * (0.5 * c + 0.5 * (lag.nbr_matrix @ c)))
    assert np.isclose(lag.pop_cost(), c.mean()) and lag.cost_n == 0


def test_cvar_is_the_mean_of_the_worst_tail():
    from unified.marl_v2_safe import cvar
    v = np.arange(100) / 100.0
    assert np.isclose(cvar(v, 0.9), np.mean(v[90:])) and np.isclose(cvar(v, 0.0), v.mean())
    assert cvar(np.zeros(50)) == 0.0


def test_residual_on_mpc_and_energy_rule_starts_at_the_base_and_prices_active_capacity():
    from unified.marl_v2_safe import FLOOR
    from unified.residual_plus import BASES, ResEnv, floored, wrap
    rng = np.random.default_rng(5)
    cells = block_cells(5)
    demand = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(80, 25, 3))
    kw = dict(episode_len=10, start_range=(0, 50), forecast=demand.copy())
    for base, beta in (("mpc", 0.0), ("rule_e", 0.1)):
        env = ResEnv(demand, grid_neighbours(cells), ModelConfig(), base=base, beta=beta, **kw)
        obs = env.reset(start=0)
        b = floored(BASES[base](env))
        assert env.obs_dim == 21 and obs.shape == (25, 21) and np.allclose(obs[:, -4:], b)
        assert b.min() >= FLOOR / (1 + 4 * FLOOR) - 1e-6 and np.allclose(b.sum(axis=1), 1.0, atol=1e-5)
        pol = wrap(lambda e, o: np.full((o.shape[0], 4), 0.25, np.float32), base)
        assert np.allclose(pol(env, obs[:, :17]), b, atol=1e-6)
        _, r, team, _, info = env.step(np.full((25, 4), 0.25, np.float32))
        assert np.allclose(info["active"], 1.0 - b[:, 3], atol=1e-6)
        svc = r + beta * info["active"]
        plain = 0.5 * svc + 0.5 * (env.nbr_matrix @ svc)
        act = 0.5 * info["active"] + 0.5 * (env.nbr_matrix @ info["active"])
        assert np.allclose(team, plain - beta * act, atol=1e-6)


def test_stochastic_multistep_mpc_reduces_to_the_mpc_and_its_dp_is_exact():
    from unified import smpc
    from unified.mpc_baseline import mpc_policy
    rng = np.random.default_rng(7)
    T, N = 6 * smpc.DAY, 9
    D = rng.uniform([10, 1, 0.5], [70, 12, 6], size=(T, N, 3))
    F = D * rng.uniform(0.8, 1.2, size=D.shape)
    P = rng.uniform(5, 20, size=(smpc.DAY, N, 3))
    R = {h: np.sort(rng.normal(0, 0.1, size=(smpc.S, N, 3, smpc.BLOCKS)), axis=0) for h in range(1, smpc.HMAX + 1)}
    pl = smpc.Planner(D, F, P, P.mean(axis=0), R=R)
    env = UnifiedSlicingEnv(D, grid_neighbours(block_cells(3)), ModelConfig(), episode_len=10, forecast=F)
    env.reset(start=200)
    p = {"H": 1, "kappa": 0.0, "lam": 0.05}
    a = smpc.smpc_policy(pl, p, 0)(env, None)
    assert np.allclose(a, mpc_policy("forecast", {"m_e": 0, "m_u": 0, "m_m": 0, "lam": 0.05})(env, None))
    # scenarios are the forecast shifted by the residual quantiles, scaled by the trailing mean, and non-negative
    sc = pl.scenarios(200, 2, 1.0)
    assert sc.shape == (smpc.S, N, 3) and (sc >= 0).all()
    # the DP over two stages equals brute force over all pairs for one cell
    K = len(smpc.CANDS)
    r1, r2 = rng.normal(size=(K, 1)), rng.normal(size=(K, 1))
    prev = np.array([[0.2, 0.3, 0.5, 0.0]])
    first = smpc.plan([r1, r2], prev, 0.1)
    c0 = 0.5 * np.abs(smpc.CANDS - prev[0, :3]).sum(axis=1)
    tot = r1[:, 0][:, None] - 0.1 * c0[:, None] + r2[:, 0][None, :] - 0.1 * smpc.CHURN
    assert np.allclose(first[0, :3], smpc.CANDS[np.unravel_index(tot.argmax(), tot.shape)[0]])


def test_distillation_input_and_cloning():
    """The trailing mean appended in training equals the one the evaluation wrapper adds, and cloning fits the teacher's split."""
    import torch
    from unified import marl_v2 as m
    from unified import smpc_distill as sd
    from unified.env import ModelConfig
    from unified.marl_v2_ppo import PPO
    rng = np.random.default_rng(0)
    T, base = 60, 7
    D = rng.uniform(1, 20, size=(T, 25, 3)).astype(np.float32)
    mu = rng.uniform(1, 20, size=(T + base, 25, 3))
    env = sd.MuEnv(D, m.nbrs(), ModelConfig(), episode_len=36, forecast=D, mu=mu, base=base)
    plain = sd.UnifiedSlicingEnv(D, m.nbrs(), ModelConfig(), episode_len=36, forecast=D)
    o, p = env.reset(start=3), plain.reset(start=3)
    assert o.shape == (25, plain.obs_dim + 3) == (25, env.obs_dim)
    seen = []
    sd.with_mu(lambda e, x: seen.append(x), mu, base)(plain, p)
    assert np.allclose(seen[0], o)
    torch.manual_seed(0)
    agent = PPO(env.N, env.obs_dim, env.nbr_matrix, "mappo", 0)
    O = rng.normal(size=(2048, env.obs_dim)).astype(np.float32)
    Y = np.tile(np.array([[0.5, 0.3, 0.15, 0.05]], np.float32), (2048, 1))
    sd.fit(agent.actor, O, Y, epochs=40)
    with torch.no_grad():
        out = torch.softmax(agent.actor.mean(torch.from_numpy(O)), -1).numpy()
    assert np.abs(out - Y).mean() < 0.02


def test_random_mix_teacher_equals_a_planner_on_the_rescaled_network():
    """smpc_mix rescales the scenarios instead of rebuilding the planner; both must give the same split."""
    from unified import marl_v2 as m
    from unified import smpc
    from unified import smpc_mix as mx
    from unified.env import ModelConfig
    rng = np.random.default_rng(1)
    T, N = 3 * smpc.DAY, 25
    D, F = rng.uniform(2, 15, size=(2, T, N, 3)).astype(np.float32)
    P = rng.uniform(5, 20, size=(smpc.DAY, N, 3))
    R = {h: np.sort(rng.normal(0, 0.1, size=(smpc.S, N, 3, smpc.BLOCKS)), axis=0) for h in range(1, smpc.HMAX + 1)}
    pl, p = smpc.Planner(D, F, P, P.mean(axis=0), R=R), {"H": 1, "kappa": 1.5, "lam": 0.05}
    env = mx.MixEnv(D, m.nbrs(), ModelConfig(), episode_len=36, forecast=F, mu=pl.mu, base=0, seed=3)
    env.reset(start=150)
    k = np.array([1.3, 2.0, 3.0], np.float32)
    env.set_mix(k)
    pl2 = smpc.Planner(D * k, F * k, P, P.mean(axis=0), R=R)
    assert np.allclose(env.demand, D * k) and np.allclose(env.mu, pl2.mu)
    assert np.allclose(mx.teacher(pl, p, 0)(env, None), smpc.smpc_policy(pl2, p, 0)(env, None))
    mults = np.array([mx.draw_mix(rng) for _ in range(500)])
    assert (mults >= 1).all() and (mults <= np.array([1.5, 3.0001, 10.001])).all() and 0.4 < (mults == 1).mean() < 0.6


def test_stochastic_mpc_sees_the_forecast_of_the_environment():
    """An event changes env.forecast; the planner must use it rather than its own stored copy."""
    from unified import marl_v2 as m
    from unified import smpc
    from unified.env import ModelConfig, UnifiedSlicingEnv
    rng = np.random.default_rng(2)
    D = rng.uniform(2, 15, size=(2 * smpc.DAY, 25, 3)).astype(np.float32)
    P = np.ones((smpc.DAY, 25, 3)) * 10
    R = {h: np.sort(rng.normal(0, 0.1, size=(smpc.S, 25, 3, smpc.BLOCKS)), axis=0) for h in range(1, smpc.HMAX + 1)}
    pl, p = smpc.Planner(D, D, P, P.mean(axis=0), R=R), {"H": 1, "kappa": 1.0, "lam": 0.05}
    env = UnifiedSlicingEnv(D, m.nbrs(), ModelConfig(), episode_len=36, forecast=D.copy())
    env.reset(start=150)
    before = smpc.smpc_policy(pl, p, 0)(env, None)
    env.forecast[150, 12, 1] *= 4                       # a URLLC flash crowd in one cell
    after = smpc.smpc_policy(pl, p, 0)(env, None)
    assert after[12, 1] > before[12, 1] and np.allclose(np.delete(after, 12, 0), np.delete(before, 12, 0))


def test_combined_actor_env_wrapper_and_teacher_agree():
    """The evaluation wrapper rebuilds exactly what AllEnv shows the actor, and the teacher's split passes through the residual."""
    from unified import combined as cb
    from unified import marl_v2 as m
    from unified import smpc
    from unified.env import ModelConfig
    rng = np.random.default_rng(4)
    D = rng.uniform(2, 15, size=(2 * smpc.DAY, 25, 3)).astype(np.float32)
    P = np.ones((smpc.DAY, 25, 3)) * 10
    R = {h: np.sort(rng.normal(0, 0.1, size=(smpc.S, 25, 3, smpc.BLOCKS)), axis=0) for h in range(1, smpc.HMAX + 1)}
    pl = smpc.Planner(D, D, P, P.mean(axis=0), R=R)
    lab = cb.teacher(pl, {"H": 1, "kappa": 1.0, "lam": 0.05}, 0)
    for residual in (True, False):
        env = cb.AllEnv(D, m.nbrs(), ModelConfig(), episode_len=36, forecast=D, mu=pl.mu.astype(np.float32), mix_seed=5, cap_obs=True,
                        events=True, event_seed=6, residual=residual)
        env.p_event = 1.0
        obs = env.reset(start=150)
        assert obs.shape == (25, env.obs_dim)
        seen = []

        def spy(e, o):
            seen.append(o)
            return np.full((25, 4), 0.25, np.float32)
        cb.wrap(spy, residual, env.mu, 0)(env, obs[:, :17])
        assert np.allclose(seen[0], obs, atol=1e-5)
        y = lab(env)
        env.step(y / env._base if residual else y)
        assert np.allclose(env.prev_action, y, atol=1e-5)


def test_packet_surface_rounds_shares_to_whole_blocks_and_orders_delay_by_load():
    """Shares become whole resource blocks that sum to at most the carrier; a surface lookup rises with load and an empty share fails."""
    from unified import packet_surface as ps
    b = ps.PacketQoS.blocks(np.array([[1 / 3, 1 / 3, 1 / 3], [0.9, 0.08, 0.02], [0.5, 0.2, 0.1], [0.0, 0.0, 0.0]]))
    assert (b == np.rint(b)).all() and (b.sum(axis=1) <= ps.N_RB).all()
    assert b[0].sum() == ps.N_RB and b[3].sum() == 0
    if not ps.SURFACE.exists():
        return
    px, cfg, cap = ps.PacketQoS(), ModelConfig(), np.array([100.0, 100.0])
    share = np.array([[0.6, 0.3, 0.1]] * 2) * 100.0
    q = px(np.array([[10.0, 2.0, 0.5], [80.0, 40.0, 15.0]]), share, cap, cfg)
    assert (q["latency_p95_ms"][1] > q["latency_p95_ms"][0]).all()
    assert q["sla_ok"][0].all() and not q["sla_ok"][1].any()
    empty = px(np.array([[10.0, 2.0, 0.0]]), np.array([[100.0, 0.0, 0.0]]), np.array([100.0]), cfg)
    assert empty["sla_ok"][0].tolist() == [True, False, True] and empty["served"][0, 1] == 0


def test_separable_stage_equals_the_full_candidate_search():
    """The per-slice tabulation of packet_surface.py scores every candidate split exactly as smpc.stage does, on both models."""
    from unified import packet_surface as ps
    from unified import smpc
    ps._G["smpc"] = smpc
    rng, cfg = np.random.default_rng(0), ModelConfig()
    dS, cap = rng.gamma(1.0, [30.0, 6.0, 3.0], size=(4, 6, 3)), rng.uniform(60, 100, 6)
    dS[:, 0] = 0.0                                          # a cell without traffic
    np.testing.assert_allclose(ps.separable_stage(dS, cap, 0.05, cfg), smpc.stage(dS, cap, 0.05, cfg), atol=1e-9)
    if ps.SURFACE.exists():
        px, keep = ps.PacketQoS(), smpc.qos
        smpc.qos = lambda d, alloc, c, rng=None: px(d, alloc, cap, c)
        try:
            full = smpc.stage(dS, cap, 0.05, cfg)
        finally:
            smpc.qos = keep
        np.testing.assert_allclose(ps.separable_stage(dS, cap, 0.05, cfg, px), full, atol=1e-9)
