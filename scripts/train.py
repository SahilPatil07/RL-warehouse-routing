"""Production-grade training entry point for rl_env agents.

Trains an agent (PPO/A2C/DQN) with separate train/eval environments, periodic
checkpoints, best-model selection on evaluation performance, optional
early-stopping, and full run reproducibility metadata.

Usage:
    python scripts/train.py --config configs/ppo.yaml
    python scripts/train.py --config configs/ppo.yaml --run-name experiment_a
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnRewardThreshold,
)

from rl_env.training import (
    ALGORITHMS,
    apply_overrides,
    build_run_dir,
    collect_metadata,
    configure_logging,
    load_config,
    make_vec,
    normalize_env_kwargs,
    resolve_policy_kwargs,
    set_global_seeds,
    write_json,
)
from rl_env.training.callbacks import CurriculumCallback, WallClockCallback

LOGGER = logging.getLogger("rl_env.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an rl_env agent.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--resume", type=Path, help="Continue a trusted checkpoint in a new run.")
    parser.add_argument("--max-seconds", type=float, help="Training budget; checked between steps.")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Override the auto-generated timestamped run name.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total_timesteps from the config (useful for smoke tests).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="Hydra-style config overrides, e.g. --set algorithm_kwargs.learning_rate=0.001 n_envs=8.",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log this run to MLflow (requires the 'track' extra).",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    cfg = load_config(args.config)
    apply_overrides(cfg, args.overrides)
    if args.timesteps is not None:
        cfg["total_timesteps"] = args.timesteps
    budget_callback = WallClockCallback(args.max_seconds) if args.max_seconds is not None else None
    if args.run_name and (Path(cfg.get("output_dir", "runs")) / args.run_name).exists():
        raise ValueError("Run directory already exists; choose a new run name")
    cfg["resume_from"] = str(args.resume) if args.resume else None
    cfg["max_seconds"] = args.max_seconds

    algo_name = str(cfg.get("algorithm", "PPO")).upper()
    if algo_name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algo_name!r}; choose from {sorted(ALGORITHMS)}.")
    algo_cls = ALGORITHMS[algo_name]

    seed = int(cfg["seed"])
    n_envs = int(cfg.get("n_envs", 1))
    env_id = cfg["env_id"]
    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))

    set_global_seeds(seed)
    run_dir = build_run_dir(cfg.get("output_dir", "runs"), algo_name, args.run_name)
    LOGGER.info("Run directory: %s", run_dir)

    # Persist an audit trail: exact config + environment metadata.
    write_json(run_dir / "metadata.json", collect_metadata(cfg))
    with (run_dir / "config.snapshot.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)

    # Separate environments for training and evaluation (offset seed).
    train_env = make_vec(env_id, n_envs, seed, env_kwargs, monitor_dir=str(run_dir / "monitor"))
    eval_env_kwargs = dict(env_kwargs)
    eval_env_kwargs.update(normalize_env_kwargs((cfg.get("eval") or {}).get("env_kwargs")))
    eval_env = make_vec(env_id, 1, seed + 10_000, eval_env_kwargs)

    policy_kwargs = resolve_policy_kwargs(cfg)
    if args.resume:
        model = algo_cls.load(
            args.resume,
            env=train_env,
            seed=seed,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            **cfg.get("algorithm_kwargs", {}),
        )
    else:
        model = algo_cls(
            cfg.get("policy", "MlpPolicy"),
            train_env,
            seed=seed,
            tensorboard_log=str(run_dir / "tb"),
            policy_kwargs=policy_kwargs,
            verbose=1,
            **cfg.get("algorithm_kwargs", {}),
        )
    starting_timesteps = model.num_timesteps

    eval_cfg = cfg.get("eval", {}) or {}
    ckpt_cfg = cfg.get("checkpoint", {}) or {}

    # SB3 callbacks are invoked every env step, so divide by n_envs.
    eval_freq = max(int(eval_cfg.get("eval_freq", 5_000)) // n_envs, 1)
    save_freq = max(int(ckpt_cfg.get("save_freq", 10_000)) // n_envs, 1)

    stop_callback = None
    reward_threshold = eval_cfg.get("stop_reward_threshold")
    if reward_threshold is not None:
        stop_callback = StopTrainingOnRewardThreshold(
            reward_threshold=float(reward_threshold), verbose=1
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "best_model"),
        log_path=str(run_dir / "eval"),
        eval_freq=eval_freq,
        n_eval_episodes=int(eval_cfg.get("n_eval_episodes", 20)),
        deterministic=True,
        render=False,
        callback_on_new_best=stop_callback,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=str(run_dir / "checkpoints"),
        name_prefix=algo_name.lower(),
    )

    callbacks: list = [eval_callback, checkpoint_callback]
    if budget_callback is not None:
        callbacks.append(budget_callback)

    # Optional curriculum: ramp obstacle difficulty as the agent succeeds.
    curriculum_cfg = cfg.get("curriculum")
    if curriculum_cfg:
        initial_obstacles = int(
            env_kwargs.get("n_obstacles", curriculum_cfg.get("initial_obstacles", 0))
        )
        callbacks.append(
            CurriculumCallback(
                initial_obstacles=initial_obstacles,
                max_obstacles=int(curriculum_cfg["max_obstacles"]),
                success_threshold=float(curriculum_cfg.get("success_threshold", 0.85)),
                check_freq=int(curriculum_cfg.get("check_freq", 10_000)),
                obstacle_increment=int(curriculum_cfg.get("obstacle_increment", 1)),
                min_episodes=int(curriculum_cfg.get("min_episodes", 50)),
            )
        )

    LOGGER.info(
        "Training %s for %s timesteps (%d envs, seed=%d)",
        algo_name,
        cfg["total_timesteps"],
        n_envs,
        seed,
    )
    model.learn(
        total_timesteps=int(cfg["total_timesteps"]),
        callback=CallbackList(callbacks),
        tb_log_name=algo_name,
        reset_num_timesteps=not bool(args.resume),
    )

    final_path = run_dir / "final_model"
    model.save(final_path)

    summary = {
        "algorithm": algo_name,
        "env_id": env_id,
        "requested_timesteps": int(cfg["total_timesteps"]),
        "total_timesteps": model.num_timesteps,
        "additional_timesteps": model.num_timesteps - starting_timesteps,
        "seed": seed,
        "best_mean_reward": float(eval_callback.best_mean_reward),
        "final_model": str(final_path.with_suffix(".zip")),
        "best_model": str(run_dir / "best_model" / "best_model.zip"),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "summary.json", summary)

    # Point evaluators at the most recent run.
    latest_pointer = Path(cfg.get("output_dir", "runs")) / "LATEST"
    latest_pointer.write_text(str(run_dir), encoding="utf-8")

    train_env.close()
    eval_env.close()

    if args.mlflow or (cfg.get("tracking", {}) or {}).get("mlflow"):
        from rl_env.training.tracking import log_run_to_mlflow

        experiment = (cfg.get("tracking", {}) or {}).get("experiment", "rl_env")
        log_run_to_mlflow(cfg, summary, run_dir, experiment=experiment)

    LOGGER.info("Best mean eval reward: %.3f", eval_callback.best_mean_reward)
    LOGGER.info("Best model: %s", summary["best_model"])
    LOGGER.info("Final model: %s", summary["final_model"])


if __name__ == "__main__":
    main()
