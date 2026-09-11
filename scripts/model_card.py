"""Generate a Markdown model card from a run's artifacts.

Aggregates ``summary.json``, ``metadata.json`` and ``evaluation_report.json``
into a standard model card - the documentation reviewers and clients expect.

Usage:
    python scripts/model_card.py --run runs/cnn
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger("rl_env.model_card")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a model card.")
    parser.add_argument("--run", type=str, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = Path(args.run)
    summary = _load(run_dir / "summary.json")
    metadata = _load(run_dir / "metadata.json")
    report = _load(run_dir / "evaluation_report.json")
    metrics = report.get("metrics", {})
    packages = metadata.get("packages", {})

    def row(label: str, value: Any) -> str:
        return f"| {label} | {value} |"

    lines = [
        f"# Model Card - {run_dir.name}",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "| ----- | ----- |",
        row("Algorithm", summary.get("algorithm", "n/a")),
        row("Environment", summary.get("env_id", "n/a")),
        row("Total timesteps", summary.get("total_timesteps", "n/a")),
        row("Seed", summary.get("seed", "n/a")),
        row("Best mean eval reward", summary.get("best_mean_reward", "n/a")),
        "",
        "## Evaluation (held-out seeds)",
        "",
        "| Metric | Value |",
        "| ------ | ----- |",
        row("Episodes", metrics.get("n_episodes", "n/a")),
        row("Success rate", f"{100 * metrics['success_rate']:.1f}%" if metrics else "n/a"),
        row(
            "Reward (mean +/- 95% CI)",
            f"{metrics.get('reward_mean', float('nan')):.3f} "
            f"+/- {metrics.get('reward_ci95', float('nan')):.3f}"
            if metrics
            else "n/a",
        ),
        row(
            "Path optimality",
            f"{100 * metrics['optimality']:.1f}%" if "optimality" in metrics else "n/a",
        ),
        row(
            "Episode length (mean)",
            f"{metrics.get('length_mean', float('nan')):.2f}" if metrics else "n/a",
        ),
        "",
        "## Intended use",
        "",
        "- Navigation / shortest-path routing on discrete grids with obstacles.",
        "- Research, benchmarking, and demonstration of the training pipeline.",
        "",
        "## Limitations",
        "",
        "- Trained and evaluated on synthetic grid layouts; not validated on real data.",
        "- Performance depends on obstacle density and grid size matching training.",
        "",
        "## Reproducibility",
        "",
        "| Field | Value |",
        "| ----- | ----- |",
        row("Git commit", metadata.get("git_commit", "n/a")),
        row("Python", metadata.get("python", "n/a")),
        row("Platform", metadata.get("platform", "n/a")),
        row("gymnasium", packages.get("gymnasium", "n/a")),
        row("stable-baselines3", packages.get("stable-baselines3", "n/a")),
        row("torch", packages.get("torch", "n/a")),
        "",
    ]

    output = args.output or (run_dir / "MODEL_CARD.md")
    output.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote %s", output)


if __name__ == "__main__":
    main()
