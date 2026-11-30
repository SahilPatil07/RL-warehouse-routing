"""Custom Stable-Baselines3 callbacks for rl_env training."""

from __future__ import annotations

import logging
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

LOGGER = logging.getLogger("rl_env.training.callbacks")


class WallClockCallback(BaseCallback):
    """Stop at the next environment step after the requested training budget."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Training seconds must be finite and positive")
        self.seconds = seconds
        self.started_at = 0.0

    def _on_training_start(self) -> None:
        self.started_at = time.monotonic()

    def _on_step(self) -> bool:
        return time.monotonic() - self.started_at < self.seconds


class CurriculumCallback(BaseCallback):
    """Increase obstacle difficulty once the agent reliably succeeds.

    Reads recent ``is_success`` flags from the model's episode-info buffer
    (populated because the environments are Monitor-wrapped with
    ``info_keywords=("is_success",)``). When the rolling success rate crosses the
    threshold, the obstacle count on every worker environment is incremented via
    :meth:`GridWorldEnv.set_difficulty` - the observation shape is unchanged, so
    the policy network stays valid.
    """

    def __init__(
        self,
        initial_obstacles: int,
        max_obstacles: int,
        success_threshold: float = 0.85,
        check_freq: int = 10_000,
        obstacle_increment: int = 1,
        min_episodes: int = 50,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.current_obstacles = int(initial_obstacles)
        self.max_obstacles = int(max_obstacles)
        self.success_threshold = float(success_threshold)
        self.check_freq = int(check_freq)
        self.obstacle_increment = int(obstacle_increment)
        self.min_episodes = int(min_episodes)
        self._last_check = 0

    def _recent_success_rate(self) -> float | None:
        buffer = list(self.model.ep_info_buffer or [])
        successes = [ep["is_success"] for ep in buffer if "is_success" in ep]
        if len(successes) < self.min_episodes:
            return None
        return float(np.mean(successes))

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check < self.check_freq:
            return True
        self._last_check = self.num_timesteps

        if self.current_obstacles >= self.max_obstacles:
            return True

        rate = self._recent_success_rate()
        if rate is None or rate < self.success_threshold:
            return True

        self.current_obstacles = min(
            self.current_obstacles + self.obstacle_increment, self.max_obstacles
        )
        self.training_env.env_method("set_difficulty", n_obstacles=self.current_obstacles)
        self.logger.record("curriculum/n_obstacles", self.current_obstacles)
        self.logger.record("curriculum/success_rate", rate)
        if self.verbose:
            LOGGER.info(
                "Curriculum: success=%.2f -> obstacles now %d (step %d)",
                rate,
                self.current_obstacles,
                self.num_timesteps,
            )
        return True
