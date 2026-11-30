"""Verify the adapter against the real MPE2 engine."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

pytest.importorskip("mpe2")

from rl_env.envs.cooperative_navigation import CooperativeNavigationEnv  # noqa: E402

pytestmark = pytest.mark.integration


def test_gymnasium_contract():
    env = CooperativeNavigationEnv(max_cycles=3)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_curriculum_reset_is_seeded_and_observations_are_current():
    env = CooperativeNavigationEnv(start_distance=0.2)
    try:
        observation, info = env.reset(seed=17)
        repeated, repeated_info = env.reset(seed=17)
        np.testing.assert_array_equal(observation, repeated)
        assert info == repeated_info
        assert info["mean_landmark_distance"] <= 0.2 + 1e-10
        expected = np.concatenate(
            [env.parallel.unwrapped.observe(name) for name in env.agent_names]
        ).astype(np.float32)
        np.testing.assert_array_equal(observation, expected)
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_default_reset_preserves_mpe_observations():
    env = CooperativeNavigationEnv()
    try:
        observation, _ = env.reset(seed=42)
        original, _ = env.parallel.reset(seed=42)
        expected = np.concatenate([original[name] for name in env.agent_names]).astype(np.float32)
        np.testing.assert_array_equal(observation, expected)
    finally:
        env.close()


@pytest.mark.parametrize("distance", [0, -1, float("nan"), float("inf")])
def test_invalid_curriculum_distance(distance):
    with pytest.raises(ValueError, match="Start distance"):
        CooperativeNavigationEnv(start_distance=distance)


def test_seed_horizon_and_metrics():
    env = CooperativeNavigationEnv(max_cycles=2)
    try:
        first, _ = env.reset(seed=42)
        second, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, second)
        _, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.int64))
        assert not terminated and not truncated
        assert 0 <= info["coverage"] <= 1
        assert info["collision_pairs"] >= 0
        _, _, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.int64))
        assert truncated and not terminated
        with pytest.raises(RuntimeError):
            env.step(np.zeros(3, dtype=np.int64))
    finally:
        env.close()


def test_known_coverage_and_collisions():
    env = CooperativeNavigationEnv()
    try:
        env.reset(seed=0)
        world = env.parallel.unwrapped.world
        for index, (agent, landmark) in enumerate(zip(world.agents, world.landmarks, strict=True)):
            agent.state.p_pos = np.array([index * 1.0, 0.0])
            landmark.state.p_pos = agent.state.p_pos.copy()
        assert env._metrics()["is_success"]
        world.agents[1].state.p_pos = world.agents[0].state.p_pos.copy()
        assert not env._metrics()["is_success"]
        assert env._metrics()["collision_pairs"] == 1
    finally:
        env.close()
