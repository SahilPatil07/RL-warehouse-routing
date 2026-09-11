"""A configurable GridWorld environment following the Gymnasium API.

The agent navigates an ``size x size`` grid to a goal cell while avoiding
obstacles. It supports two headline use-cases:

1. **Fixed layout** (default): a static start/goal/obstacle configuration -
   ideal for quick demos and unit tests.
2. **Procedural generation** (``randomize=True``): every episode samples a new,
   *guaranteed-solvable* layout. Combined with the ``"grid"`` observation this
   forces the policy to *generalise* rather than memorise a single map.

Design highlights
-----------------
- **Two observation modes** (``observation_mode``):
  - ``"coords"``: ``[agent_row, agent_col, goal_row, goal_col]`` normalised to
    ``[0, 1]`` - compact, great for fixed/empty layouts.
  - ``"grid"``: a ``(3, size, size)`` stack of agent / goal / obstacle planes -
    fully observable, required to learn under randomised obstacles.
- **Solvability guarantee**: procedural layouts are rejected unless a
  breadth-first search confirms a path exists (with an optional minimum length).
- **Expert oracle** (:meth:`optimal_action`): the BFS-optimal next move, used by
  the evaluation baselines and available for imitation learning.
- **Curriculum hook** (:meth:`set_difficulty`): adjust obstacle count on the fly
  without changing the observation shape.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_env.envs.pathfinding import (
    next_optimal_action,
    shortest_path_length,
)

# Row/column deltas for each discrete action.
_ACTION_TO_DELTA: dict[int, tuple[int, int]] = {
    0: (-1, 0),  # up
    1: (0, 1),  # right
    2: (1, 0),  # down
    3: (0, -1),  # left
}

_OBSERVATION_MODES = ("coords", "grid")

# Reward shaping constants.
_STEP_COST = -0.01
_WALL_PENALTY = -0.1
_GOAL_REWARD = 1.0


class GridWorldEnv(gym.Env):
    """Navigate an agent to a goal cell while avoiding obstacles."""

    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size: int = 5,
        obstacles: list[tuple[int, int]] | None = None,
        *,
        observation_mode: str = "coords",
        randomize: bool = False,
        n_obstacles: int | None = None,
        randomize_start: bool = False,
        randomize_goal: bool = False,
        min_path_length: int | None = None,
        max_sample_attempts: int = 200,
        reward_shaping: bool = False,
        shaping_gamma: float = 0.99,
        slip_prob: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if size < 2:
            raise ValueError("size must be >= 2")
        if not 0.0 <= slip_prob <= 1.0:
            raise ValueError("slip_prob must be in [0, 1].")
        if observation_mode not in _OBSERVATION_MODES:
            raise ValueError(
                f"observation_mode must be one of {_OBSERVATION_MODES}, got {observation_mode!r}."
            )

        self.size = size
        self.observation_mode = observation_mode
        self.render_mode = render_mode

        # Procedural-generation configuration.
        self.randomize = randomize
        self.n_obstacles = n_obstacles
        self.randomize_start = randomize_start
        self.randomize_goal = randomize_goal
        self.min_path_length = min_path_length
        self.max_sample_attempts = max_sample_attempts

        # Potential-based reward shaping (policy-invariant) using the BFS oracle.
        self.reward_shaping = reward_shaping
        self.shaping_gamma = shaping_gamma
        self._prev_potential = 0.0

        # Stochastic transitions: with prob slip_prob the action is perturbed.
        self.slip_prob = slip_prob

        # Fixed-layout defaults (also used as anchors when only obstacles vary).
        self._start = np.array([0, 0], dtype=np.int64)
        self._goal = np.array([size - 1, size - 1], dtype=np.int64)
        self._agent = self._start.copy()
        self._fixed_obstacles: set[tuple[int, int]] = {
            (int(o[0]), int(o[1])) for o in (obstacles or [])
        }
        self._obstacles: set[tuple[int, int]] = set(self._fixed_obstacles)

        if not self.randomize and (
            tuple(self._start) in self._obstacles or tuple(self._goal) in self._obstacles
        ):
            raise ValueError("Start and goal cells must not be obstacles.")

        self._optimal_length: int | None = None

        self.action_space = spaces.Discrete(len(_ACTION_TO_DELTA))
        self.observation_space = self._build_observation_space()

    # ------------------------------------------------------------------ #
    # Public accessors (used by baselines / callbacks / imitation)       #
    # ------------------------------------------------------------------ #
    @property
    def agent(self) -> tuple[int, int]:
        return (int(self._agent[0]), int(self._agent[1]))

    @property
    def goal(self) -> tuple[int, int]:
        return (int(self._goal[0]), int(self._goal[1]))

    @property
    def obstacles(self) -> set[tuple[int, int]]:
        return set(self._obstacles)

    @property
    def optimal_length(self) -> int | None:
        return self._optimal_length

    def optimal_action(self) -> int | None:
        """BFS-optimal next action from the current state (expert oracle)."""
        return next_optimal_action(self.size, self._obstacles, self.agent, self.goal)

    def set_difficulty(
        self,
        *,
        n_obstacles: int | None = None,
        min_path_length: int | None = None,
    ) -> None:
        """Adjust difficulty (used by the curriculum callback).

        Only obstacle count / minimum path length change, so the observation
        shape stays constant and the policy network remains valid.
        """
        if n_obstacles is not None:
            self.n_obstacles = int(n_obstacles)
        if min_path_length is not None:
            self.min_path_length = int(min_path_length)

    # ------------------------------------------------------------------ #
    # Reward shaping                                                     #
    # ------------------------------------------------------------------ #
    def _potential(self) -> float:
        """Potential Phi(s) = -normalised BFS distance to the goal."""
        dist = shortest_path_length(self.size, self._obstacles, self.agent, self.goal)
        if dist is None:
            return -1.0
        return -dist / max(2 * (self.size - 1), 1)

    def _shaping_reward(self, terminated: bool) -> float:
        """Policy-invariant shaping: gamma * Phi(s') - Phi(s), Phi(terminal)=0."""
        new_potential = 0.0 if terminated else self._potential()
        shaping = self.shaping_gamma * new_potential - self._prev_potential
        self._prev_potential = new_potential
        return float(shaping)

    # ------------------------------------------------------------------ #
    # Observation construction                                           #
    # ------------------------------------------------------------------ #
    def _build_observation_space(self) -> spaces.Box:
        if self.observation_mode == "coords":
            return spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        # grid: agent / goal / obstacle planes.
        return spaces.Box(low=0.0, high=1.0, shape=(3, self.size, self.size), dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        if self.observation_mode == "coords":
            denom = max(self.size - 1, 1)
            return np.concatenate([self._agent, self._goal]).astype(np.float32) / denom

        planes = np.zeros((3, self.size, self.size), dtype=np.float32)
        planes[0, self._agent[0], self._agent[1]] = 1.0
        planes[1, self._goal[0], self._goal[1]] = 1.0
        for r, c in self._obstacles:
            planes[2, r, c] = 1.0
        return planes

    def _get_info(self) -> dict[str, Any]:
        return {
            "distance": int(np.abs(self._agent - self._goal).sum()),
            # SB3 EvalCallback/Monitor read this to report success rate.
            "is_success": bool(np.array_equal(self._agent, self._goal)),
            "optimal_length": self._optimal_length,
            "agent": self._agent.copy(),
            "goal": self._goal.copy(),
        }

    # ------------------------------------------------------------------ #
    # Procedural layout sampling                                         #
    # ------------------------------------------------------------------ #
    def _sample_layout(self) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
        """Sample a solvable start/goal/obstacle layout using the seeded RNG."""
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        n_obstacles = self.n_obstacles if self.n_obstacles is not None else 0
        # Leave at least start + goal free.
        n_obstacles = max(0, min(n_obstacles, self.size * self.size - 2))

        for _ in range(self.max_sample_attempts):
            start = self._sample_cell(cells) if self.randomize_start else (0, 0)
            goal = (
                self._sample_cell(cells, exclude={start})
                if self.randomize_goal
                else (self.size - 1, self.size - 1)
            )
            if start == goal:
                continue

            free = [c for c in cells if c not in (start, goal)]
            obstacles = self._sample_obstacles(free, n_obstacles)

            length = shortest_path_length(self.size, obstacles, start, goal)
            if length is None:
                continue
            if self.min_path_length is not None and length < self.min_path_length:
                continue
            return (
                np.array(start, dtype=np.int64),
                np.array(goal, dtype=np.int64),
                obstacles,
            )

        # Fallback: an empty grid is always solvable.
        return (
            np.array([0, 0], dtype=np.int64),
            np.array([self.size - 1, self.size - 1], dtype=np.int64),
            set(),
        )

    def _sample_cell(
        self, cells: list[tuple[int, int]], exclude: set | None = None
    ) -> tuple[int, int]:
        exclude = exclude or set()
        while True:
            idx = int(self.np_random.integers(0, len(cells)))
            if cells[idx] not in exclude:
                return cells[idx]

    def _sample_obstacles(self, free: list[tuple[int, int]], count: int) -> set[tuple[int, int]]:
        if count <= 0 or not free:
            return set()
        count = min(count, len(free))
        chosen = self.np_random.choice(len(free), size=count, replace=False)
        return {free[int(i)] for i in np.atleast_1d(chosen)}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if self.randomize:
            self._start, self._goal, self._obstacles = self._sample_layout()
        else:
            self._obstacles = set(self._fixed_obstacles)

        self._agent = self._start.copy()
        self._optimal_length = shortest_path_length(
            self.size, self._obstacles, self.agent, self.goal
        )
        self._prev_potential = self._potential()

        observation = self._get_obs()
        info = self._get_info()
        if self.render_mode == "human":
            self.render()
        return observation, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")

        action = int(action)
        if self.slip_prob > 0.0 and self.np_random.random() < self.slip_prob:
            action = int(self.np_random.integers(0, len(_ACTION_TO_DELTA)))

        delta = np.array(_ACTION_TO_DELTA[action], dtype=np.int64)
        candidate = self._agent + delta

        out_of_bounds = bool(np.any(candidate < 0) or np.any(candidate >= self.size))
        hits_obstacle = tuple(candidate) in self._obstacles

        if out_of_bounds or hits_obstacle:
            reward = _WALL_PENALTY
        else:
            self._agent = candidate
            reward = _STEP_COST

        terminated = bool(np.array_equal(self._agent, self._goal))
        if terminated:
            reward = _GOAL_REWARD

        if self.reward_shaping:
            reward += self._shaping_reward(terminated)

        observation = self._get_obs()
        info = self._get_info()
        if self.render_mode == "human":
            self.render()

        # Truncation is delegated to the TimeLimit wrapper (max_episode_steps).
        return observation, reward, terminated, False, info

    def render(self) -> Any | None:
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        if self.render_mode not in ("human", "ansi"):
            return None

        rows = []
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                if np.array_equal(self._agent, (r, c)):
                    cells.append("A")
                elif np.array_equal(self._goal, (r, c)):
                    cells.append("G")
                elif (r, c) in self._obstacles:
                    cells.append("#")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        grid = "\n".join(rows)

        if self.render_mode == "human":
            print(grid + "\n")
            return None
        return grid

    def _render_rgb(self, cell: int = 32) -> np.ndarray:
        """Render the grid as an ``(H, W, 3)`` uint8 image (for video capture)."""
        side = self.size * cell
        img = np.full((side, side, 3), 255, dtype=np.uint8)

        for r, c in self._obstacles:
            img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = (60, 60, 60)

        gr, gc = self._goal
        img[gr * cell : (gr + 1) * cell, gc * cell : (gc + 1) * cell] = (40, 180, 80)

        ar, ac = self._agent
        img[ar * cell : (ar + 1) * cell, ac * cell : (ac + 1) * cell] = (50, 110, 220)

        img[::cell, :, :] = 200  # horizontal grid lines
        img[:, ::cell, :] = 200  # vertical grid lines
        return img

    def close(self) -> None:  # noqa: D401 - nothing to release
        pass
