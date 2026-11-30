# Warehouse Routing RL

A reinforcement learning project for navigation in simulated grid environments.
It brings together a Gymnasium environment, PPO training, reference baselines,
evaluation gates, and model serving in one reproducible workflow.

The repository also includes [Local LLM Studio](local_llm_studio/README.md), a
separate early-stage experiment for local dataset validation and LoRA fine-tuning.

![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
[![CI](https://github.com/SahilPatil07/RL-warehouse-routing/actions/workflows/ci.yml/badge.svg)](https://github.com/SahilPatil07/RL-warehouse-routing/actions/workflows/ci.yml)

## Demo

The trained policy navigates a simulated grid with obstacles and a goal:

<p align="center">
  <img src="docs/rollout.gif" alt="A trained agent navigating a grid with obstacles" width="300">
</p>

Blue is the agent, green is the goal, and dark cells are obstacles. The GIF
shows an example rollout, not a guarantee of success on every layout.
To run a small baseline comparison locally, start at the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[train]"
python scripts/baseline.py --config configs/ppo_random.yaml --episodes 10 --seeds 200 201 --report results/demo_baselines.json
```

This compares random actions with the built-in breadth-first search (BFS)
shortest-path oracle and writes an aggregate report. It does not download a
trained model. The exact random-policy results vary between runs.

## Results

The committed CNN PPO report records **91.5% success over 200 evaluation
episodes** across five seed groups, with **97.3% mean shortest-path efficiency
among successful episodes**. The policy was trained for 400,000 timesteps using
one training seed. The saved random and BFS baseline runs used different seed
groups, so they are useful context rather than a paired comparison.

![Training curves](docs/learning_curves.png)

See the [evaluation report](docs/results/evaluation_report.json),
[training configuration](docs/results/config.snapshot.yaml), and
[results notes](docs/results/README.md) for the recorded evidence. The trained
checkpoint itself is not included; reproducing a model requires training a new run.

Two later experiments are documented separately:

- A GridWorld continuation reached 497/500 successes on fresh evaluation seeds
  for the original three-obstacle setup. The report is local to that run and is
  not committed. See [measured local runs](docs/usage.md#measured-local-runs-2026-09-15).
- A three-agent cooperative navigation experiment achieved 0/500 strict
  completions on its final test. It improved landmark coverage over random
  actions but is not a solved task. See [the cooperative results](docs/usage.md#shape-compatible-reset-curriculum).

These are synthetic simulations, not evidence of performance or safety in a real
warehouse. Evaluation across independent training seeds and more demanding
scenarios remains future work.

## What is included

| Area | Implementation |
| --- | --- |
| Environments | GridWorld, warehouse-framed routing, stochastic transitions, and optional three-agent cooperative navigation |
| Training | Stable-Baselines3, configurable PPO runs, curriculum learning, checkpoints, and bounded continuation |
| Evaluation | Random and BFS baselines, per-episode reports, success and path-efficiency metrics, and an optional qualification rubric |
| Model lifecycle | Versioned artifacts, SHA-256 integrity checks, promotion gates, and a FastAPI inference service |
| Experiment tools | Optuna search, learning curves, rollout recording, model cards, and optional MLflow tracking |

## Train and evaluate

Install the training and test extras, then train a new policy. Run names must be
new; existing run directories are not overwritten.

```powershell
python -m pip install -e ".[train,test]"
python scripts/train.py --config configs/ppo.yaml --run-name demo
python scripts/evaluate.py --run runs/demo --config configs/ppo.yaml
```

The fixed-map configuration is a small pipeline demo. For the procedural CNN
configuration, cooperative navigation, evaluation thresholds, and promotion
commands, see the [usage guide](docs/usage.md). Training runs write checkpoints,
configuration snapshots, metadata, and evaluation reports under `runs/`.

## Repository guide

| Path | Purpose |
| --- | --- |
| [src/rl_env](src/rl_env) | Environments, training utilities, evaluation, and serving |
| [configs](configs) | Training and evaluation configurations |
| [scripts](scripts) | Baselines, training, evaluation, promotion, and visualization |
| [tests](tests) | Unit and integration tests |
| [docs](docs) | Usage, architecture, model card, and saved results |
| [local_llm_studio](local_llm_studio) | Separate local-first LLM training experiment |

## Development

```powershell
python -m pip install -e ".[train,test,dev]"
python -m pytest
python -m ruff check src scripts tests
python -m mypy src
```

The [CI workflow](.github/workflows/ci.yml) runs a Python version matrix and
additional training and LLM Studio checks. See [architecture](docs/architecture.md)
for the pipeline and [Local LLM Studio](local_llm_studio/README.md) for its
installation, synthetic routing results, and limitations.