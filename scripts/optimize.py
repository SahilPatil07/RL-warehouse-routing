"""Hyperparameter optimization for rl_env agents using Optuna.

Runs a pruned search over the algorithm's hyperparameters, evaluating each
trial on a held-out environment. Writes the best parameters as a ready-to-merge
config snippet.

Usage:
    python scripts/optimize.py --config configs/ppo.yaml --trials 30 --trial-timesteps 40000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import optuna
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.callbacks import EvalCallback

from rl_env.training import (
    ALGORITHMS,
    configure_logging,
    load_config,
    make_vec,
    normalize_env_kwargs,
    set_global_seeds,
    write_json,
)

LOGGER = logging.getLogger("rl_env.optimize")


class TrialEvalCallback(EvalCallback):
    """EvalCallback that reports to Optuna and prunes unpromising trials."""

    def __init__(self, eval_env: Any, trial: optuna.Trial, **kwargs: Any) -> None:
        super().__init__(eval_env, **kwargs)
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        continue_training = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return continue_training


def suggest_ppo_params(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Suggest PPO hyperparameters -> (algorithm_kwargs, policy_kwargs)."""
    net = trial.suggest_categorical("net_arch", ["64,64", "128,128", "256,256"])
    algorithm_kwargs = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [512, 1024, 2048]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "n_epochs": trial.suggest_int("n_epochs", 3, 15),
        "gamma": trial.suggest_float("gamma", 0.9, 0.9999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.99),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        "ent_coef": trial.suggest_float("ent_coef", 1e-5, 0.1, log=True),
    }
    policy_kwargs = {"net_arch": [int(x) for x in net.split(",")]}
    return algorithm_kwargs, policy_kwargs


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Optuna HPO for rl_env agents.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--trial-timesteps", type=int, default=40_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/hpo"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    algo_name = str(cfg.get("algorithm", "PPO")).upper()
    if algo_name != "PPO":
        raise ValueError("This search space currently targets PPO only.")
    algo_cls = ALGORITHMS[algo_name]

    env_id = cfg["env_id"]
    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))
    base_seed = int(cfg["seed"])

    def objective(trial: optuna.Trial) -> float:
        set_global_seeds(base_seed + trial.number)
        algorithm_kwargs, policy_kwargs = suggest_ppo_params(trial)

        train_env = make_vec(env_id, args.n_envs, base_seed + trial.number, env_kwargs)
        eval_env = make_vec(env_id, 1, base_seed + 9_000 + trial.number, env_kwargs)
        model = algo_cls(
            cfg.get("policy", "MlpPolicy"),
            train_env,
            seed=base_seed + trial.number,
            policy_kwargs=policy_kwargs,
            verbose=0,
            **algorithm_kwargs,
        )
        eval_freq = max(args.trial_timesteps // (5 * args.n_envs), 1)
        callback = TrialEvalCallback(
            eval_env,
            trial,
            n_eval_episodes=args.eval_episodes,
            eval_freq=eval_freq,
            deterministic=True,
            verbose=0,
        )
        try:
            model.learn(total_timesteps=args.trial_timesteps, callback=callback)
        finally:
            train_env.close()
            eval_env.close()

        if callback.is_pruned:
            raise optuna.TrialPruned()
        return float(callback.last_mean_reward)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=base_seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    LOGGER.info("Starting %d trials x %d timesteps...", args.trials, args.trial_timesteps)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    best = study.best_trial
    LOGGER.info("Best trial #%d: mean_reward=%.3f", best.number, best.value)
    for key, value in best.params.items():
        LOGGER.info("  %s = %s", key, value)

    net_arch = [int(x) for x in best.params.pop("net_arch").split(",")]
    tuned_config = {
        "policy_kwargs": {"net_arch": net_arch},
        "algorithm_kwargs": best.params,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "study.json",
        {
            "best_value": best.value,
            "best_trial": best.number,
            "n_trials": len(study.trials),
            "best_params": best.params | {"net_arch": net_arch},
        },
    )
    with (args.output / "best_config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(tuned_config, fh, sort_keys=False)
    LOGGER.info("Wrote tuned config to %s", args.output / "best_config.yaml")


if __name__ == "__main__":
    main()
