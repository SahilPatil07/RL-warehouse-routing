# Model Card - cnn

## Overview

| Field | Value |
| ----- | ----- |
| Algorithm | PPO |
| Environment | rl_env/GridWorld-v0 |
| Total timesteps | 400000 |
| Seed | 42 |
| Best mean eval reward | 1.57614 |

## Evaluation (held-out seeds)

| Metric | Value |
| ------ | ----- |
| Episodes | 200 |
| Success rate | 91.5% |
| Reward (mean +/- 95% CI) | 0.867 +/- 0.440 |
| Path optimality | n/a |
| Episode length (mean) | 22.27 |

## Intended use

- Navigation / shortest-path routing on discrete grids with obstacles.
- Research, benchmarking, and demonstration of the training pipeline.

## Limitations

- Trained and evaluated on synthetic grid layouts; not validated on real data.
- Performance depends on obstacle density and grid size matching training.

## Reproducibility

| Field | Value |
| ----- | ----- |
| Git commit | unknown |
| Python | 3.14.6 |
| Platform | Windows-11-10.0.26200-SP0 |
| gymnasium | 1.0.0 |
| stable-baselines3 | 2.9.0 |
| torch | 2.14.0 |
