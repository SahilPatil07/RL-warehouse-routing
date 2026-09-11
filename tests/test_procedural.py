"""Tests for procedural generation, grid observations, oracle and curriculum."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from rl_env.envs.grid_world import GridWorldEnv


def test_grid_observation_space_and_shape() -> None:
    env = GridWorldEnv(size=6, observation_mode="grid")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (3, 6, 6)
    assert env.observation_space.contains(obs)


def test_grid_mode_passes_env_checker() -> None:
    env = GridWorldEnv(size=5, observation_mode="grid", randomize=True, n_obstacles=3)
    check_env(env, skip_render_check=True)


def test_randomized_layouts_are_always_solvable() -> None:
    env = GridWorldEnv(
        size=6,
        observation_mode="grid",
        randomize=True,
        n_obstacles=8,
        randomize_goal=True,
        min_path_length=2,
    )
    for seed in range(25):
        _, info = env.reset(seed=seed)
        assert info["optimal_length"] is not None  # BFS confirms a path exists
        assert info["optimal_length"] >= 2


def test_randomization_varies_obstacles() -> None:
    env = GridWorldEnv(size=6, randomize=True, n_obstacles=5, observation_mode="grid")
    env.reset(seed=1)
    first = env.obstacles
    env.reset(seed=2)
    second = env.obstacles
    assert first != second


def test_expert_oracle_solves_optimally() -> None:
    env = GridWorldEnv(size=6, observation_mode="grid", randomize=True, n_obstacles=6)
    for seed in range(15):
        _, info = env.reset(seed=seed)
        optimal = info["optimal_length"]
        steps = 0
        terminated = False
        while not terminated and steps <= optimal:
            action = env.unwrapped.optimal_action()
            _, _, terminated, _, _ = env.step(action)
            steps += 1
        assert terminated
        assert steps == optimal  # oracle takes exactly the shortest path


def test_set_difficulty_changes_obstacle_count() -> None:
    env = GridWorldEnv(size=8, randomize=True, n_obstacles=2, observation_mode="grid")
    env.reset(seed=0)
    assert len(env.obstacles) == 2
    env.set_difficulty(n_obstacles=10)
    env.reset(seed=0)
    assert len(env.obstacles) == 10


def test_invalid_observation_mode_raises() -> None:
    try:
        GridWorldEnv(size=4, observation_mode="pixels")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for invalid observation_mode")


def test_fixed_layout_backward_compatible() -> None:
    env = GridWorldEnv(size=5)  # defaults unchanged
    obs, info = env.reset(seed=0)
    assert obs.shape == (4,)
    assert np.array_equal(info["agent"], [0, 0])
    assert np.array_equal(info["goal"], [4, 4])
