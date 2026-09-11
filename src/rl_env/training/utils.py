"""Helpers for reproducible training and evaluation runs.

Centralises config loading, seeding, environment construction, run-directory
layout, and run metadata so that ``train.py`` and ``evaluate.py`` stay thin.
"""

from __future__ import annotations

import json
import logging
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecEnv

import rl_env  # noqa: F401 - registers rl_env/GridWorld-v0

LOGGER = logging.getLogger("rl_env.training")

# Algorithms selectable from a config's ``algorithm`` field.
ALGORITHMS: dict[str, type[BaseAlgorithm]] = {"PPO": PPO, "A2C": A2C, "DQN": DQN}

# Package versions worth recording for reproducibility.
_TRACKED_PACKAGES = ("gymnasium", "stable-baselines3", "torch", "numpy")


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a mapping.")
    return cfg


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply Hydra-style ``dotted.key=value`` overrides to a config in place.

    Values are parsed as YAML so ``lr=0.001``, ``n_envs=8`` and ``flag=true``
    get their natural types.
    """
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must be of the form key=value.")
        key, _, raw = item.partition("=")
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


def normalize_env_kwargs(env_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Coerce YAML-loaded env kwargs into what the environment expects."""
    env_kwargs = dict(env_kwargs or {})
    obstacles = env_kwargs.get("obstacles")
    if obstacles:
        env_kwargs["obstacles"] = [tuple(o) for o in obstacles]
    return env_kwargs


def resolve_policy_kwargs(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Build policy_kwargs, injecting a named feature extractor if requested."""
    from rl_env.training.policies import FEATURE_EXTRACTORS

    policy_kwargs = dict(cfg.get("policy_kwargs") or {})
    name = cfg.get("features_extractor")
    if name:
        if name not in FEATURE_EXTRACTORS:
            raise ValueError(
                f"Unknown features_extractor {name!r}; choose from {sorted(FEATURE_EXTRACTORS)}."
            )
        policy_kwargs["features_extractor_class"] = FEATURE_EXTRACTORS[name]
        features_dim = cfg.get("features_dim")
        if features_dim:
            policy_kwargs["features_extractor_kwargs"] = {"features_dim": int(features_dim)}
    return policy_kwargs or None


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and Torch (via SB3) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    set_random_seed(seed)


def make_vec(
    env_id: str,
    n_envs: int,
    seed: int,
    env_kwargs: dict[str, Any],
    monitor_dir: str | None = None,
) -> VecEnv:
    """Build a Monitor-wrapped vectorised environment.

    ``is_success`` is recorded so evaluation callbacks can report success rate.
    """
    return make_vec_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
        monitor_dir=monitor_dir,
        monitor_kwargs={"info_keywords": ("is_success",)},
    )


def build_run_dir(base_dir: str | Path, algo: str, run_name: str | None) -> Path:
    """Create a timestamped run directory with the standard sub-folders."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = run_name or f"{algo}_{timestamp}"
    run_dir = Path(base_dir) / name
    for sub in ("checkpoints", "best_model", "eval", "tb", "monitor"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def collect_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Snapshot the environment used for a run, for auditability."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: _package_version(p) for p in _TRACKED_PACKAGES},
        "config": config,
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def resolve_model_path(model: str | None, run: str | None) -> Path:
    """Resolve a model path from an explicit path or a run directory.

    When given a run directory, prefers ``best_model/best_model.zip`` and falls
    back to ``final_model.zip``.
    """
    if model:
        return Path(model)
    if run:
        run_dir = Path(run)
        best = run_dir / "best_model" / "best_model.zip"
        if best.exists():
            return best
        final = run_dir / "final_model.zip"
        if final.exists():
            return final
        raise FileNotFoundError(f"No best_model or final_model found under {run_dir}")
    raise ValueError("Provide either --model <path> or --run <run_dir>.")
