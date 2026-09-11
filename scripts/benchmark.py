"""Benchmark multiple RL algorithms on the same environment configuration.

Trains each requested algorithm (PPO / A2C / DQN) for an equal number of
timesteps, evaluates deterministically across seeds, and writes a comparison
table (JSON + Markdown). Useful for the "which algorithm should we use?"
question that clients often ask.

Usage:
    python scripts/benchmark.py --config configs/ppo.yaml --algorithms PPO A2C DQN \
        --timesteps 50000
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rl_env.training import (
    ALGORITHMS,
    configure_logging,
    load_config,
    make_vec,
    normalize_env_kwargs,
    set_global_seeds,
    write_json,
)

LOGGER = logging.getLogger("rl_env.benchmark")


def _evaluate(model, env_id, env_kwargs, episodes, seeds) -> dict[str, float]:
    rewards, successes, effs = [], [], []
    for seed in seeds:
        env = gym.make(env_id, **env_kwargs)
        for episode in range(episodes):
            obs, info = env.reset(seed=seed * 1000 + episode)
            optimal_length = info.get("optimal_length")
            done, total, steps, success = False, 0.0, 0, False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total += float(reward)
                steps += 1
                done = terminated or truncated
                success = bool(info.get("is_success", terminated))
            rewards.append(total)
            successes.append(float(success))
            effs.append(
                float(optimal_length) / steps if success and optimal_length and steps > 0 else 0.0
            )
        env.close()
    solved = [e for e, s in zip(effs, successes, strict=True) if s]
    return {
        "reward_mean": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "path_optimality": float(np.mean(solved)) if solved else 0.0,
    }


def _write_markdown(path: Path, timesteps: int, results: dict[str, Any]) -> None:
    lines = [
        f"# Algorithm benchmark ({timesteps:,} timesteps)",
        "",
        "| Algorithm | Success rate | Mean reward | Path optimality | Train time (s) |",
        "| --------- | ------------ | ----------- | --------------- | -------------- |",
    ]
    for algo, m in results.items():
        lines.append(
            f"| {algo} | {100 * m['success_rate']:.1f}% | {m['reward_mean']:.3f} "
            f"| {100 * m['path_optimality']:.1f}% | {m['train_seconds']:.1f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Benchmark RL algorithms.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--algorithms", nargs="+", default=["PPO", "A2C", "DQN"])
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg.get("eval", {}) or {}
    bench_cfg = cfg.get("benchmark", {}) or {}

    env_id = cfg["env_id"]
    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))
    seed = int(cfg.get("seed", 42))
    n_envs = int(cfg.get("n_envs", 1))
    timesteps = args.timesteps or int(cfg["total_timesteps"])
    episodes = int(eval_cfg.get("n_eval_episodes", 20))
    seeds = list(eval_cfg.get("seeds", [0, 1, 2, 3, 4]))
    per_algo_kwargs = bench_cfg.get("algorithm_kwargs", {})

    results: dict[str, Any] = {}
    for algo_name in args.algorithms:
        algo_name = algo_name.upper()
        if algo_name not in ALGORITHMS:
            LOGGER.warning("Skipping unknown algorithm %s", algo_name)
            continue

        set_global_seeds(seed)
        # DQN only supports a single environment.
        algo_n_envs = 1 if algo_name == "DQN" else n_envs
        train_env = make_vec(env_id, algo_n_envs, seed, env_kwargs)
        model = ALGORITHMS[algo_name](
            "MlpPolicy",
            train_env,
            seed=seed,
            verbose=0,
            **per_algo_kwargs.get(algo_name, {}),
        )

        LOGGER.info("Training %s for %d timesteps...", algo_name, timesteps)
        start = time.perf_counter()
        model.learn(total_timesteps=timesteps)
        train_seconds = time.perf_counter() - start
        train_env.close()

        metrics = _evaluate(model, env_id, env_kwargs, episodes, seeds)
        metrics["train_seconds"] = train_seconds
        results[algo_name] = metrics
        LOGGER.info(
            "%s: success=%.1f%% reward=%.3f optimality=%.1f%% (%.1fs)",
            algo_name,
            100 * metrics["success_rate"],
            metrics["reward_mean"],
            100 * metrics["path_optimality"],
            train_seconds,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "benchmark.json",
        {"env_id": env_id, "timesteps": timesteps, "results": results},
    )
    _write_markdown(args.output / "benchmark.md", timesteps, results)
    LOGGER.info("Wrote benchmark to %s", args.output)


if __name__ == "__main__":
    main()
