"""Tests validating GridWorldEnv against the Gymnasium API contract."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import rl_env  # noqa: F401 - registers rl_env/GridWorld-v0
from rl_env.envs.grid_world import GridWorldEnv


def test_passes_gymnasium_env_checker() -> None:
    env = GridWorldEnv(size=5)
    # Raises if the env violates the Gymnasium API contract.
    check_env(env, skip_render_check=True)


def test_registered_make() -> None:
    env = gym.make("rl_env/GridWorld-v0", size=4)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert "distance" in info
    env.close()


def test_reset_starts_top_left() -> None:
    env = GridWorldEnv(size=5)
    _, info = env.reset(seed=0)
    assert np.array_equal(info["agent"], [0, 0])
    assert np.array_equal(info["goal"], [4, 4])


def test_reset_is_deterministic_with_seed() -> None:
    env = GridWorldEnv(size=5)
    obs_a, _ = env.reset(seed=123)
    obs_b, _ = env.reset(seed=123)
    assert np.allclose(obs_a, obs_b)


def test_boundary_move_is_penalised_and_stays_in_place() -> None:
    env = GridWorldEnv(size=5)
    env.reset(seed=0)
    # Action 0 = up; from (0,0) this leaves the grid.
    obs, reward, terminated, truncated, info = env.step(0)
    assert np.array_equal(info["agent"], [0, 0])
    assert reward == pytest.approx(-0.1)
    assert not terminated and not truncated


def test_reaching_goal_terminates_with_reward() -> None:
    env = GridWorldEnv(size=2)  # goal at (1, 1)
    env.reset(seed=0)
    env.step(1)  # right -> (0, 1)
    obs, reward, terminated, truncated, info = env.step(2)  # down -> (1, 1)
    assert terminated
    assert reward == pytest.approx(1.0)
    assert info["distance"] == 0


def test_obstacle_blocks_movement() -> None:
    env = GridWorldEnv(size=3, obstacles=[(0, 1)])
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(1)  # right into obstacle
    assert np.array_equal(info["agent"], [0, 0])
    assert reward == pytest.approx(-0.1)


def test_invalid_action_raises() -> None:
    env = GridWorldEnv(size=3)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)


def test_start_or_goal_as_obstacle_raises() -> None:
    with pytest.raises(ValueError):
        GridWorldEnv(size=3, obstacles=[(0, 0)])


def test_info_reports_is_success() -> None:
    env = GridWorldEnv(size=2)  # goal at (1, 1)
    _, info = env.reset(seed=0)
    assert info["is_success"] is False
    env.step(1)  # right -> (0, 1)
    _, _, terminated, _, info = env.step(2)  # down -> (1, 1)
    assert terminated
    assert info["is_success"] is True


def test_rgb_array_render_shape() -> None:
    env = GridWorldEnv(size=4, render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (4 * 32, 4 * 32, 3)
    assert frame.dtype == np.uint8


def test_invalid_slip_prob_raises() -> None:
    with pytest.raises(ValueError):
        GridWorldEnv(size=4, slip_prob=1.5)


def test_reward_shaping_keeps_goal_reward_positive() -> None:
    env = GridWorldEnv(size=2, reward_shaping=True)  # goal at (1, 1)
    env.reset(seed=0)
    env.step(1)  # right -> (0, 1)
    _, reward, terminated, _, _ = env.step(2)  # down -> goal
    assert terminated
    assert reward > 0.0


def test_slip_still_solvable_and_valid() -> None:
    env = GridWorldEnv(size=4, slip_prob=0.5)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            break


def test_warehouse_and_windy_aliases_registered() -> None:
    warehouse = gym.make("rl_env/WarehouseRouting-v0")
    obs, _ = warehouse.reset(seed=0)
    assert warehouse.observation_space.contains(obs)
    warehouse.close()

    windy = gym.make("rl_env/WindyGridWorld-v0")
    assert windy.unwrapped.slip_prob == pytest.approx(0.2)
    windy.close()
