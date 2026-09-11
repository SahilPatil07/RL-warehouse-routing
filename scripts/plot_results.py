"""Plot learning curves from a training run's evaluation history.

Reads ``<run>/eval/evaluations.npz`` (written by SB3's EvalCallback) and saves
reward + success-rate curves as a PNG.

Usage:
    python scripts/plot_results.py --run runs/cnn
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI-safe backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger("rl_env.plot")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training learning curves.")
    parser.add_argument("--run", type=str, required=True, help="Run directory.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    npz_path = Path(args.run) / "eval" / "evaluations.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"No evaluation history at {npz_path}")

    data = np.load(npz_path)
    timesteps = data["timesteps"]
    reward_mean = data["results"].mean(axis=1)
    reward_std = data["results"].std(axis=1)
    has_success = "successes" in data.files

    n_plots = 2 if has_success else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4.5), squeeze=False)

    ax = axes[0][0]
    ax.plot(timesteps, reward_mean, color="#2A6DB2", label="mean eval reward")
    ax.fill_between(
        timesteps,
        reward_mean - reward_std,
        reward_mean + reward_std,
        color="#2A6DB2",
        alpha=0.2,
    )
    ax.set_xlabel("timesteps")
    ax.set_ylabel("episode reward")
    ax.set_title("Evaluation reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    if has_success:
        ax2 = axes[0][1]
        ax2.plot(timesteps, data["successes"].mean(axis=1), color="#2E8B57")
        ax2.set_ylim(0, 1)
        ax2.set_xlabel("timesteps")
        ax2.set_ylabel("success rate")
        ax2.set_title("Evaluation success rate")
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    output = args.output or (Path(args.run) / "learning_curves.png")
    fig.savefig(output, dpi=120)
    LOGGER.info("Wrote %s", output)


if __name__ == "__main__":
    main()
