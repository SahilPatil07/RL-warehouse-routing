"""Optional MLflow experiment tracking for rl_env runs.

Kept isolated with a lazy import so the core training path has no hard
dependency on MLflow. Enable via ``pip install -e ".[track]"`` and a config
``tracking: {mlflow: true}`` block (or ``--mlflow`` on the CLI).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("rl_env.training.tracking")


def _flatten(prefix: str, node: Any, out: dict[str, Any]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), value, out)
    elif isinstance(node, (list, tuple)):
        out[prefix] = ",".join(map(str, node))
    else:
        out[prefix] = node


def log_run_to_mlflow(
    cfg: dict[str, Any],
    summary: dict[str, Any],
    run_dir: str | Path,
    experiment: str = "rl_env",
) -> None:
    """Log config params, headline metrics, and artifacts to MLflow."""
    try:
        import mlflow
    except ImportError:
        LOGGER.warning("mlflow not installed; skipping tracking (pip install -e '.[track]').")
        return

    run_dir = Path(run_dir)
    params: dict[str, Any] = {}
    _flatten("", cfg, params)

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_dir.name):
        # MLflow caps param value length; truncate defensively.
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        for key in ("best_mean_reward", "total_timesteps", "seed"):
            if key in summary:
                mlflow.log_metric(key, float(summary[key]))
        for artifact in ("summary.json", "metadata.json", "config.snapshot.yaml"):
            path = run_dir / artifact
            if path.exists():
                mlflow.log_artifact(str(path))
        best = run_dir / "best_model" / "best_model.zip"
        if best.exists():
            mlflow.log_artifact(str(best), artifact_path="model")
    LOGGER.info("Logged run to MLflow experiment %r", experiment)
