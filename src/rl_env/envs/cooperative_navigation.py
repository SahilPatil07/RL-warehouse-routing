"""Centralized Gymnasium adapter over MPE2's cooperative particle physics."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CooperativeNavigationEnv(gym.Env):
    """Joint observation/action baseline, not decentralized multi-agent PPO."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(
        self,
        n_agents: int = 3,
        max_cycles: int = 100,
        coverage_radius: float = 0.1,
        render_mode: str | None = None,
        start_distance: float | None = None,
    ) -> None:
        from mpe2 import simple_spread_v3

        if n_agents < 2 or max_cycles < 1:
            raise ValueError("Require at least two agents and a positive horizon")
        if not np.isfinite(coverage_radius) or coverage_radius <= 0:
            raise ValueError("Coverage radius must be finite and positive")
        self.render_mode = render_mode
        self.coverage_radius = coverage_radius
        if start_distance is not None and (not np.isfinite(start_distance) or start_distance <= 0):
            raise ValueError("Start distance must be finite and positive")
        self.start_distance = start_distance
        self.parallel = simple_spread_v3.parallel_env(
            N=n_agents,
            max_cycles=max_cycles,
            local_ratio=0.5,
            continuous_actions=False,
            render_mode=render_mode,
        )
        self.agent_names = self.parallel.possible_agents[:]
        width = sum(self.parallel.observation_space(name).shape[0] for name in self.agent_names)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(width,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([5] * n_agents)
        self.collision_steps = 0
        self._done = True

    def _observation(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([observations[name] for name in self.agent_names]).astype(np.float32)

    def _metrics(self) -> dict[str, Any]:
        world = self.parallel.unwrapped.world
        positions = np.array([agent.state.p_pos for agent in world.agents])
        landmarks = np.array([landmark.state.p_pos for landmark in world.landmarks])
        nearest = np.linalg.norm(landmarks[:, None, :] - positions[None, :, :], axis=-1).min(axis=1)
        collisions = sum(
            np.linalg.norm(first.state.p_pos - second.state.p_pos) < first.size + second.size
            for first, second in combinations(world.agents, 2)
        )
        coverage = float(np.mean(nearest <= self.coverage_radius))
        return {
            "coverage": coverage,
            "mean_landmark_distance": float(nearest.mean()),
            "collision_pairs": int(collisions),
            "is_success": coverage == 1.0 and collisions == 0,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        observations, _ = self.parallel.reset(seed=seed, options=options)
        if self.start_distance is not None:
            world = self.parallel.unwrapped.world
            assignment = self.np_random.permutation(len(world.landmarks))
            for agent, landmark_index in zip(world.agents, assignment, strict=True):
                angle = self.np_random.uniform(0, 2 * np.pi)
                offset = self.start_distance * np.array([np.cos(angle), np.sin(angle)])
                agent.state.p_pos = world.landmarks[landmark_index].state.p_pos + offset
                agent.state.p_vel = np.zeros_like(agent.state.p_vel)
            observations = {
                name: self.parallel.unwrapped.observe(name) for name in self.agent_names
            }
        self.collision_steps = 0
        self._done = False
        return self._observation(observations), self._metrics()

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError("Invalid joint action")
        joint = {name: int(value) for name, value in zip(self.agent_names, action, strict=True)}
        observations, rewards, terminated, truncated, _ = self.parallel.step(joint)
        info = self._metrics()
        self.collision_steps += int(info["collision_pairs"] > 0)
        info["collision_steps"] = self.collision_steps
        terminated_all = all(terminated.values())
        truncated_all = all(truncated.values())
        self._done = terminated_all or truncated_all
        return (
            self._observation(observations),
            float(np.mean(list(rewards.values()))),
            terminated_all,
            truncated_all,
            info,
        )

    def render(self):
        return self.parallel.render()

    def close(self):
        self.parallel.close()
