"""Rigorous evaluation of a trained rl_env agent.

Runs deterministic rollouts across multiple seeds and reports reward
(mean, std, 95% CI, min/max), success rate, and episode-length statistics.
Writes a JSON report and exits non-zero if a configured success-rate gate is
not met (useful for CI / promotion pipelines).

Usage:
    python scripts/evaluate.py --run runs/PPO_20260904-101500
    python scripts/evaluate.py --model runs/.../best_model/best_model.zip --render
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from rl_env.evaluation import evaluate_rubric
from rl_env.training import (
    ALGORITHMS,
    configure_logging,
    load_config,
    normalize_env_kwargs,
    resolve_model_path,
    write_json,
)

LOGGER = logging.getLogger("rl_env.evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an rl_env agent.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=str, help="Run directory (uses best_model).")
    src.add_argument("--model", type=str, help="Explicit path to a saved model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ppo.yaml"),
        help="Config providing env_id / env_kwargs (and eval defaults).",
    )
    parser.add_argument("--algorithm", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None, help="Episodes per seed.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions.")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--require-rubric", action="store_true", help="Fail any unmet rubric criterion."
    )
    return parser.parse_args()


def run_episodes(
    model: BaseAlgorithm,
    env_id: str,
    env_kwargs: dict[str, Any],
    episodes: int,
    seeds: list[int],
    deterministic: bool,
    render: bool,
) -> list[dict[str, Any]]:
    if not 1 <= episodes <= 1000:
        raise ValueError("Episodes per seed must be between 1 and 1000 to avoid reset-seed overlap")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Evaluation seeds must be nonempty, unique, and nonnegative")
    render_mode = "human" if render else None
    records: list[dict[str, Any]] = []
    for seed in seeds:
        env = gym.make(env_id, render_mode=render_mode, **env_kwargs)
        for episode in range(episodes):
            obs, info = env.reset(seed=seed * 1000 + episode)
            optimal_length = info.get("optimal_length")
            done = False
            total_reward = 0.0
            steps = 0
            success = False
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated
                success = bool(info.get("is_success", terminated))
            # Path optimality: optimal / actual (1.0 == took the shortest route).
            efficiency = (
                float(optimal_length) / steps if success and optimal_length and steps > 0 else 0.0
            )
            records.append(
                {
                    "seed": seed,
                    "episode": episode,
                    "reward": total_reward,
                    "length": steps,
                    "success": success,
                    "optimal_length": optimal_length,
                    "efficiency": efficiency,
                }
            )
        env.close()
    return records


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = np.array([r["reward"] for r in records], dtype=float)
    lengths = np.array([r["length"] for r in records], dtype=float)
    successes = np.array([r["success"] for r in records], dtype=float)
    n = len(records)
    reward_std = float(rewards.std(ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * reward_std / math.sqrt(n) if n > 1 else 0.0
    # Mean path optimality over successful episodes only.
    solved = [r["efficiency"] for r in records if r["success"]]
    path_optimality = float(np.mean(solved)) if solved else 0.0
    return {
        "n_episodes": n,
        "reward_mean": float(rewards.mean()),
        "reward_std": reward_std,
        "reward_ci95": float(ci95),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "success_rate": float(successes.mean()),
        "path_optimality": path_optimality,
        "length_mean": float(lengths.mean()),
        "length_std": float(lengths.std(ddof=1)) if n > 1 else 0.0,
    }


def main() -> int:
    configure_logging()
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg.get("eval", {}) or {}

    algo_name = (args.algorithm or cfg.get("algorithm", "PPO")).upper()
    if algo_name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algo_name!r}.")

    model_path = resolve_model_path(args.model, args.run)
    LOGGER.info("Loading %s model from %s", algo_name, model_path)
    model = ALGORITHMS[algo_name].load(model_path)

    env_id = cfg["env_id"]
    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))
    episodes = (
        args.episodes if args.episodes is not None else int(eval_cfg.get("n_eval_episodes", 20))
    )
    seeds = args.seeds or list(eval_cfg.get("seeds", [0, 1, 2, 3, 4]))
    deterministic = not args.stochastic

    records = run_episodes(model, env_id, env_kwargs, episodes, seeds, deterministic, args.render)
    metrics = summarise(records)
    rubric = evaluate_rubric(records, eval_cfg.get("rubric"))
    LOGGER.info("Rubric: %d/100 (%s)", rubric["score"], "PASS" if rubric["passed"] else "FAIL")
    for criterion in rubric["criteria"]:
        LOGGER.info(
            "  %s: %.4f >= %.4f [%s]",
            criterion["metric"],
            criterion["observed"],
            criterion["minimum"],
            "PASS" if criterion["passed"] else "FAIL",
        )

    LOGGER.info("Evaluation over %d episodes (%d seeds)", metrics["n_episodes"], len(seeds))
    LOGGER.info(
        "  reward   : %.3f +/- %.3f (95%% CI +/- %.3f)  [min %.3f, max %.3f]",
        metrics["reward_mean"],
        metrics["reward_std"],
        metrics["reward_ci95"],
        metrics["reward_min"],
        metrics["reward_max"],
    )
    LOGGER.info("  success  : %.1f%%", 100.0 * metrics["success_rate"])
    LOGGER.info("  optimality: %.1f%% of shortest path", 100.0 * metrics["path_optimality"])
    LOGGER.info("  ep length: %.2f +/- %.2f", metrics["length_mean"], metrics["length_std"])

    report = {
        "model_path": str(model_path),
        "algorithm": algo_name,
        "env_id": env_id,
        "seeds": seeds,
        "deterministic": deterministic,
        "metrics": metrics,
        "episodes": records,
        "rubric": rubric,
    }
    report_path = args.report or (
        Path(args.run) / "evaluation_report.json" if args.run else Path("evaluation_report.json")
    )
    write_json(report_path, report)
    LOGGER.info("Wrote report to %s", report_path)

    if args.require_rubric and not rubric["passed"]:
        LOGGER.error("Evaluation rubric FAILED.")
        return 1

    # Promotion gate: fail if success rate below the configured threshold.
    threshold = eval_cfg.get("success_threshold")
    if threshold is not None and metrics["success_rate"] < float(threshold):
        LOGGER.error(
            "Success rate %.1f%% is below gate %.1f%% -> FAIL",
            100.0 * metrics["success_rate"],
            100.0 * float(threshold),
        )
        return 1
    LOGGER.info("Evaluation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
