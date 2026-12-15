"""Verify RolloutPool matches single-thread Python MuJoCo stepping element-by-element."""
from __future__ import annotations

import mujoco
import numpy as np

from bench.parallel import MODELS
from mujoco_omp_rollout import RolloutPool


def test_rollout_pool_matches_python_mj_step() -> None:
    xml = MODELS["12body"]
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    n_envs = 8
    n_steps = 150
    rng = np.random.default_rng(42)
    qpos0 = rng.uniform(-0.3, 0.3, size=(n_envs, model.nq))

    expected = np.empty((n_envs, model.nq), dtype=np.float64)
    for env_idx in range(n_envs):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = qpos0[env_idx]
        for _ in range(n_steps):
            mujoco.mj_step(model, data)
        expected[env_idx] = data.qpos

    with RolloutPool(xml, n_threads=4) as pool:
        got, elapsed_s = pool.step(n_envs, n_steps, qpos0=qpos0)

    assert elapsed_s > 0.0
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0.0)


def test_return_spring_reuses_workers_without_state_leakage() -> None:
    from bench.return_spring import run

    release, final, error = run()
    assert release.size == 13 and np.isfinite(final).all()
    assert np.max(error) <= 1e-12
    np.testing.assert_allclose(final, -final[::-1], atol=1e-10)


def test_pool_rejects_nonfinite_initial_positions() -> None:
    with RolloutPool(MODELS["1body"], n_threads=1) as pool:
        for value in (np.inf, np.nan):
            with np.testing.assert_raises(ValueError):
                pool.step(1, 10, np.array([[value]]))
