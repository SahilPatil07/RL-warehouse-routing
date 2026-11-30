"""Paired-seed policy versus random baseline for cooperative navigation."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rl_env.governance import sha256_file, wilson_lower_bound
from rl_env.training import load_config, resolve_model_path, write_json


def evaluate_policy(model, env_kwargs: dict, seeds: list[int]) -> dict:
    env = gym.make("rl_env/CooperativeNavigation-v0", **env_kwargs)
    records = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            reward_sum = 0.0
            steps = 0
            done = False
            while not done:
                action = (
                    env.action_space.sample()
                    if model is None
                    else model.predict(observation, deterministic=True)[0]
                )
                observation, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                steps += 1
                done = terminated or truncated
            records.append(
                {
                    "seed": seed,
                    "reward": reward_sum,
                    "final_coverage": info["coverage"],
                    "final_mean_landmark_distance": info["mean_landmark_distance"],
                    "collision_step_fraction": info["collision_steps"] / steps,
                    "success": info["is_success"],
                }
            )
    finally:
        env.close()
    successes = sum(record["success"] for record in records)
    return {
        "episodes": records,
        "metrics": {
            "n_episodes": len(records),
            "success_rate": successes / len(records),
            "success_wilson_lower_95": wilson_lower_bound(successes, len(records)),
            **{
                name: float(np.mean([record[name] for record in records]))
                for name in (
                    "reward",
                    "final_coverage",
                    "final_mean_landmark_distance",
                    "collision_step_fraction",
                )
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--model", type=Path, help="Explicit checkpoint; defaults to run best model."
    )
    parser.add_argument(
        "--report", type=Path, help="Output path; defaults inside the run directory."
    )
    parser.add_argument("--episodes", default=100, type=int)
    parser.add_argument("--seed-start", default=50000, type=int)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed_start < 0:
        parser.error("Episodes must be positive and seed-start nonnegative")
    cfg = load_config(args.run / "config.snapshot.yaml")
    if cfg["env_id"] != "rl_env/CooperativeNavigation-v0":
        parser.error("Run must use CooperativeNavigation-v0")
    path = resolve_model_path(str(args.model) if args.model else None, str(args.run))
    model = PPO.load(path)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    kwargs = cfg.get("env_kwargs", {})
    kwargs = {**kwargs, **(cfg.get("eval", {}).get("env_kwargs") or {})}
    report = {
        "domain": "MPE2 Simple Spread",
        "control": "centralized joint-action PPO",
        "model_sha256": sha256_file(path),
        "env_kwargs": kwargs,
        "success_definition": "All landmarks within coverage_radius at final step, no final-step collisions",
        "policy": evaluate_policy(model, kwargs, seeds),
        "random": evaluate_policy(None, kwargs, seeds),
    }
    write_json(args.report or args.run / "cooperative_evaluation.json", report)
    for label in ("policy", "random"):
        print(label, report[label]["metrics"])


if __name__ == "__main__":
    main()
