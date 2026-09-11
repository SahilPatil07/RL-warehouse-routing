"""Record rollout videos (GIF) of a trained agent for demos and READMEs.

Rolls the policy out on the ``rgb_array`` renderer and writes an animated GIF.

Usage:
    python scripts/record_video.py --run runs/flagship --config configs/ppo_random.yaml
    python scripts/record_video.py --model path/to/model.zip --episodes 3 --output demo.gif
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from rl_env.training import (
    ALGORITHMS,
    configure_logging,
    load_config,
    normalize_env_kwargs,
    resolve_model_path,
)

LOGGER = logging.getLogger("rl_env.record")


def upscale(frame: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upscale so small grids render as crisp, larger GIFs."""
    if factor <= 1:
        return frame
    return frame.repeat(factor, axis=0).repeat(factor, axis=1)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Record agent rollout GIFs.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=str, help="Run directory (uses best_model).")
    src.add_argument("--model", type=str, help="Explicit path to a saved model.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--algorithm", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    algo_name = (args.algorithm or cfg.get("algorithm", "PPO")).upper()
    if algo_name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algo_name!r}.")

    model_path = resolve_model_path(args.model, args.run)
    LOGGER.info("Loading %s model from %s", algo_name, model_path)
    model = ALGORITHMS[algo_name].load(model_path)

    env_kwargs = normalize_env_kwargs(cfg.get("env_kwargs"))
    env = gym.make(cfg["env_id"], render_mode="rgb_array", **env_kwargs)

    frames: list[np.ndarray] = []
    successes = 0
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            frames.append(upscale(env.render(), args.scale))
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        frames.append(upscale(env.render(), args.scale))
        # Hold the final frame briefly so the outcome is visible.
        frames.extend([frames[-1]] * args.fps)
        successes += int(bool(info.get("is_success", terminated)))
    env.close()

    output = args.output or (Path(args.run) / "rollout.gif" if args.run else Path("rollout.gif"))
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output), frames, fps=args.fps, loop=0)
    LOGGER.info(
        "Wrote %d-frame GIF (%d/%d episodes solved) to %s",
        len(frames),
        successes,
        args.episodes,
        output,
    )


if __name__ == "__main__":
    main()
