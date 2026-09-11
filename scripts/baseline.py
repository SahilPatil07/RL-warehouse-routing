"""Reference baselines for contextualising a trained agent's performance.

Runs two non-learned policies on the same environment configuration:

- **random**: samples uniformly random actions (lower bound).
- **optimal**: follows the BFS shortest path via the environment's expert
  oracle (upper bound / oracle ceiling).

A trained agent should sit close to the optimal baseline and far above random.

Usage:
    python scripts/baseline.py --config configs/ppo.yaml
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rl_env.training import (
    configure_logging,
    load_config,
    normalize_env_kwargs,
    write_json,
)

LOGGER = logging.getLogger("rl_env.baseline")

Policy = Callable[[gym.Env, Any], int]


def random_policy(env: gym.Env, obs: Any) -> int:
    return int(env.action_space.sample())


def optimal_policy(env: gym.Env, obs: Any) -> int:
    action = env.unwrapped.optimal_action()
    # None only when already at the goal; any action is terminal-safe there.
    return int(action) if action is not None else 0


def evaluate_policy(
    policy: Policy,
    env_id: str,
    env_kwargs: dict[str, Any],
    episodes: int,
    seeds: list[int],
) -> dict[str, Any]:
    rewards, lengths, successes, efficiencies = [], [], [], []
    for seed in seeds:
        env = gym.make(env_id, **env_kwargs)
        for episode in range(episodes):
            obs, info = env.reset(seed=seed * 1000 + episode)
            optimal_length = info.get("optimal_length")
            done = False
            total_reward = 0.0
            steps = 0
            success = False
            while not done:
                action = policy(env, obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated
                success = bool(info.get("is_success", terminated))
            rewards.append(total_reward)
            lengths.append(steps)
            successes.append(float(success))
            efficiencies.append(
                float(optimal_length) / steps if success and optimal_length and steps > 0 else 0.0
            )
        env.close()

    solved = [e for e, s in zip(efficiencies, successes, strict=True) if s]
    return {
        "reward_mean": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "length_mean": float(np.mean(lengths)),
        "path_optimality": float(np.mean(solved)) if solved else 0.0,
        "n_episodes": len(rewards),
    }


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Run reference baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--report", type=Path, default=Path("results/baselines.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg.get("eval", {}) or {}
    env_id = cfg["env_id"]
    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))
    episodes = args.episodes or int(eval_cfg.get("n_eval_episodes", 20))
    seeds = args.seeds or list(eval_cfg.get("seeds", [0, 1, 2, 3, 4]))

    policies: dict[str, Policy] = {
        "random": random_policy,
        "optimal": optimal_policy,
    }
    results = {
        name: evaluate_policy(policy, env_id, env_kwargs, episodes, seeds)
        for name, policy in policies.items()
    }

    LOGGER.info("Baselines over %d episodes (%d seeds):", episodes * len(seeds), len(seeds))
    LOGGER.info("%-10s %8s %10s %10s", "policy", "success", "reward", "optimality")
    for name, m in results.items():
        LOGGER.info(
            "%-10s %7.1f%% %10.3f %9.1f%%",
            name,
            100.0 * m["success_rate"],
            m["reward_mean"],
            100.0 * m["path_optimality"],
        )

    write_json(args.report, {"env_id": env_id, "seeds": seeds, "baselines": results})
    LOGGER.info("Wrote report to %s", args.report)


if __name__ == "__main__":
    main()
