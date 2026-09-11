"""Ablation study: quantify the impact of the CNN policy and reward shaping.

Trains several variants (short budget) via the standard pipeline, evaluates each
on held-out seeds, and writes a comparison table + bar chart. This is the
"I measure and compare" evidence that separates senior work from a demo.

Usage:
    python scripts/ablation.py --config configs/ppo_cnn.yaml --timesteps 150000
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger("rl_env.ablation")

# name -> list of Hydra-style overrides applied on top of the base config.
VARIANTS: dict[str, list[str]] = {
    "mlp_baseline": ["features_extractor=null", "env_kwargs.reward_shaping=false"],
    "cnn": ["features_extractor=grid_cnn", "env_kwargs.reward_shaping=false"],
    "cnn_shaping": ["features_extractor=grid_cnn", "env_kwargs.reward_shaping=true"],
}


def run(cmd: list[str]) -> None:
    LOGGER.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an ablation study.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_cnn.yaml"))
    parser.add_argument("--timesteps", type=int, default=150_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--output", type=Path, default=Path("results/ablation"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    results: dict[str, float] = {}

    for name, overrides in VARIANTS.items():
        run_name = f"ablation_{name}"
        run(
            [
                py,
                "scripts/train.py",
                "--config",
                str(args.config),
                "--run-name",
                run_name,
                "--timesteps",
                str(args.timesteps),
                "--set",
                *overrides,
            ]
        )
        report = args.output / f"{name}.json"
        run(
            [
                py,
                "scripts/evaluate.py",
                "--run",
                f"runs/{run_name}",
                "--config",
                str(args.config),
                "--seeds",
                *map(str, args.seeds),
                "--report",
                str(report),
            ]
        )
        if report.exists():
            metrics = json.loads(report.read_text(encoding="utf-8"))["metrics"]
            results[name] = metrics["success_rate"]
            LOGGER.info("%s -> success_rate=%.3f", name, results[name])

    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(list(results), [100 * v for v in results.values()], color="#2A6DB2")
    ax.set_ylabel("held-out success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Ablation ({args.timesteps} timesteps)")
    for i, v in enumerate(results.values()):
        ax.text(i, 100 * v + 1, f"{100 * v:.0f}%", ha="center")
    fig.tight_layout()
    fig.savefig(args.output / "ablation.png", dpi=120)
    LOGGER.info("Wrote %s", args.output / "ablation.png")


if __name__ == "__main__":
    main()
