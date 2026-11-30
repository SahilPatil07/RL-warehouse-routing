# RL_ENV — Production-Grade GridWorld Reinforcement Learning

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type checked: mypy](https://img.shields.io/badge/types-mypy-2A6DB2)](https://mypy-lang.org/)

An end-to-end reinforcement-learning project built on **[Gymnasium](https://gymnasium.farama.org/)**
and **[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)** that demonstrates the
engineering practices expected of a real ML system — not just a training script.

An agent learns to navigate **procedurally generated, guaranteed-solvable** grid mazes to a
goal while avoiding obstacles, trained with an automatic **difficulty curriculum** and measured
against a **BFS expert oracle**.

## Results

The flagship agent (CNN policy + reward shaping + curriculum) trained for 400k timesteps and
evaluated on **200 held-out mazes (5 unseen seeds)** it never trained on:

<p align="center">
  <img src="docs/rollout.gif" alt="Trained agent solving unseen mazes" width="220">
</p>

| Metric (held-out) | Random | **CNN agent** | BFS oracle |
| ----------------- | ------ | ------------- | ---------- |
| Success rate      | ~82%   | **91.5%**     | 100%       |
| Path optimality   | ~14%   | **97.3%**     | 100%       |

Switching from an MLP to a CNN over the grid observation lifted held-out success from **~25% → 91.5%**
— the agent generalizes to unseen layouts rather than memorizing.

![Learning curves](docs/learning_curves.png)

Metrics behind these numbers are committed under [`docs/results/`](docs/results) (evaluation
report, baselines, run metadata) — see [Results detail](#results-artifacts) below.

## Pipeline architecture

```mermaid
flowchart LR
    A[Procedural generation\nBFS solvability guarantee] --> B[Baseline\nrandom vs BFS oracle]
    B --> C[Train\nPPO/A2C/DQN + curriculum + CNN]
    C --> D[Evaluate\nheld-out seeds + promotion gate]
    D --> E{Promotion gates passed?}
    E -- yes --> R[Versioned registry\nSHA-256 manifest]
    R --> F[Serve verified model\nFastAPI /predict]
    E -- no --> C
    C --> G[Optimize\nOptuna HPO]
    G --> C
```

Full diagrams (training-run internals, component map) are in [docs/architecture.md](docs/architecture.md).

## Highlights

| Capability | What it demonstrates |
| ---------- | -------------------- |
| **Procedural generation** with a BFS solvability guarantee | Every episode is a fresh, always-winnable maze — the agent must *generalize*, not memorize. |
| **CNN policy + reward shaping** | A CNN over the grid observation plus BFS potential-based shaping to close the generalization gap. |
| **Curriculum learning** | Obstacle difficulty ramps automatically as the rolling success rate crosses a threshold. |
| **Expert oracle + baselines + ablation** | Random and BFS-optimal baselines and an MLP-vs-CNN ablation give every metric a reference point. |
| **Rigorous evaluation** | Multi-seed, held-out maps, reward ± 95% CI, success rate, and **path-optimality** vs. shortest path. |
| **Model governance** | Point + Wilson confidence gates, immutable versioned artifacts, SHA-256 manifests, atomic production pointers, and rollback. |
| **Reproducibility** | Global seeding + per-run `metadata.json` (git commit, package versions, platform) + config snapshot. |
| **Experiment tooling** | Optuna HPO (pruned), MLflow tracking, learning-curve plots, auto model cards, rollout GIFs. |
| **Serving** | A FastAPI inference microservice + Docker image — deploy the policy, not just train it. |
| **Multiple environments** | `GridWorld`, business-framed `WarehouseRouting`, and stochastic `WindyGridWorld`. |
| **Full quality gate** | `ruff`, `mypy`, `bandit`, tiered `pytest` (unit + integration) with coverage, GitHub Actions CI, Docker, pre-commit, mkdocs. |

## Local LLM fine-tuning companion

This repository also contains an isolated early-stage [Local LLM Studio](local_llm_studio/README.md)
subproject for local JSONL validation and LoRA fine-tuning of existing causal language models. It is
separate from the RL package and does not upload datasets. The training workflow requires installing
its optional Hugging Face stack and has not yet been exercised on GPU hardware.

## Project structure

```
RL_ENV/
├── src/rl_env/
│   ├── __init__.py             # registers GridWorld / WarehouseRouting / WindyGridWorld
│   ├── envs/
│   │   ├── grid_world.py       # the environment (procedural, curriculum, shaping, slip, renders)
│   │   └── pathfinding.py      # BFS: solvability, optimal-path metric, expert oracle
│   ├── training/
│   │   ├── utils.py            # config, overrides, seeding, env construction, run metadata
│   │   ├── policies.py         # CNN feature extractor for grid observations
│   │   ├── callbacks.py        # CurriculumCallback (auto difficulty ramp)
│   │   └── tracking.py         # optional MLflow logging
│   ├── governance.py           # promotion gates, manifests, artifact integrity
│   └── serving/app.py          # FastAPI inference service
├── scripts/
│   ├── train.py                # training pipeline (best-model, checkpoints, curriculum, overrides)
│   ├── evaluate.py             # multi-seed generalization eval + success-rate gate
│   ├── baseline.py             # random agent vs. BFS expert oracle
│   ├── benchmark.py            # PPO / A2C / DQN comparison table
│   ├── optimize.py             # Optuna hyperparameter search (pruned)
│   ├── ablation.py             # MLP vs CNN vs CNN+shaping comparison
│   ├── plot_results.py         # learning-curve PNGs
│   ├── model_card.py           # auto-generated MODEL_CARD.md
│   ├── promote.py              # approve + publish a versioned model artifact
│   └── record_video.py         # render rollout GIFs of a trained agent
├── configs/
│   ├── ppo.yaml                # fixed-map config (fast, deterministic demo)
│   ├── ppo_random.yaml         # procedural + curriculum (MLP)
│   └── ppo_cnn.yaml            # procedural + curriculum + CNN + reward shaping (flagship)
├── docs/, mkdocs.yml           # mkdocs-material documentation site
├── tests/                      # unit (env, pathfinding) + integration (training, serving) tiers
├── .github/workflows/ci.yml    # lint + type + security + test matrix + smoke-train
├── Dockerfile, Dockerfile.serve, .pre-commit-config.yaml, pyproject.toml
```

## The environment

| Aspect       | Definition                                                                    |
| ------------ | ----------------------------------------------------------------------------- |
| Action space | `Discrete(4)` — 0=up, 1=right, 2=down, 3=left                                  |
| Observation  | `coords` mode: normalized `[agent, goal]`; `grid` mode: multi-channel tensor  |
| Reward       | −0.01 per step, −0.1 for hitting a wall/obstacle, +1.0 at goal                 |
| Termination  | Agent reaches the goal                                                         |
| Truncation   | After `max_episode_steps` (TimeLimit wrapper)                                  |
| Procedural   | `randomize`, `n_obstacles`, `randomize_start/goal`, `min_path_length`         |
| Guarantees   | Generated layouts are always solvable (BFS-checked)                            |
| Extras       | `is_success` info flag, BFS `optimal_length` / `optimal_action` expert oracle |
| Render modes | `human`, `ansi`, `rgb_array` (video capture)                                  |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[train,test,dev]"

# Optional extras: Optuna HPO and GIF recording
pip install -e ".[optimize,viz]"
```

## Quick start

```powershell
# 1. Reference points: random policy vs. BFS-optimal oracle
python scripts/baseline.py --config configs/ppo_random.yaml

# 2. Train on procedurally generated mazes (CNN + curriculum + reward shaping)
python scripts/train.py --config configs/ppo_cnn.yaml --run-name flagship

# 3. Evaluate generalization on HELD-OUT seeds (writes a JSON report + gate)
python scripts/evaluate.py --run runs/flagship --config configs/ppo_cnn.yaml --seeds 100 101 102

# Promote only after point, confidence-bound, sample-size, and optimality gates pass
python scripts/promote.py --run runs/flagship --version 1.0.0

# 4. Analyze: learning curves, model card, ablation, demo GIF
python scripts/plot_results.py --run runs/flagship
python scripts/model_card.py --run runs/flagship
python scripts/ablation.py --config configs/ppo_cnn.yaml --timesteps 150000
python scripts/record_video.py --run runs/flagship --config configs/ppo_cnn.yaml

# 5. Compare algorithms / tune hyperparameters
python scripts/benchmark.py --algorithms PPO A2C DQN --timesteps 100000
python scripts/optimize.py --config configs/ppo.yaml --trials 30 --trial-timesteps 40000

# 6. Serve the approved artifact; checksum is verified before model load
$env:RL_ENV_REGISTRY="registry"; $env:RL_ENV_MODEL_NAME="warehouse-routing"
uvicorn rl_env.serving.app:app --port 8000
# curl -X POST localhost:8000/predict -d '{"observation": [[[...]]]}'

# Config overrides (Hydra-style) and MLflow tracking
python scripts/train.py --config configs/ppo_cnn.yaml --set n_envs=8 algorithm_kwargs.learning_rate=0.0005 --mlflow

# Inspect training curves (reward, success rate, curriculum difficulty)
tensorboard --logdir runs
```

For a fast, deterministic demo use the fixed-map config, which early-stops in seconds:

```powershell
python scripts/train.py --config configs/ppo.yaml --run-name demo
python scripts/evaluate.py --run runs/demo --config configs/ppo.yaml   # -> 100% success, optimal paths
```

### Each training run produces

```
runs/<name>/
├── best_model/best_model.zip   # best model by eval reward (auto-selected)
├── final_model.zip             # model at end of training
├── checkpoints/                # periodic snapshots
├── eval/evaluations.npz        # eval reward history
├── tb/                         # TensorBoard logs (incl. curriculum/n_obstacles)
├── monitor/                    # per-env episode logs
├── config.snapshot.yaml        # exact config used
├── metadata.json               # git commit, package versions, platform
├── summary.json                # headline results
└── evaluation_report.json      # per-episode metrics from evaluate.py
```

## Using the environment directly

```python
import gymnasium as gym
import rl_env  # registers the environment

# Procedurally generated, guaranteed-solvable mazes
env = gym.make(
    "rl_env/GridWorld-v0",
    size=8,
    randomize=True,
    n_obstacles=10,
    min_path_length=6,
    render_mode="ansi",
)
obs, info = env.reset(seed=0)
print(env.unwrapped.optimal_length)     # BFS shortest-path length
print(env.unwrapped.optimal_action())   # expert next move
env.close()
```

## Development

```powershell
ruff check src scripts tests          # lint
ruff format src scripts tests         # auto-format
mypy src                              # type-check
pytest -m "not integration"           # fast unit tests (no torch)
pytest                                # full suite (unit + integration)
pytest --cov=rl_env                   # with coverage
pre-commit install                    # enable git hooks
```

The test suite is **tiered**: unit tests (environment + pathfinding) run without the RL stack,
while integration tests (training utilities + curriculum) auto-skip when Stable-Baselines3 is
absent — so the lint/type/test CI job stays fast and torch-free.

## Results artifacts

Full metrics, reproducibility metadata, and a business-impact write-up live in
[`docs/results/README.md`](docs/results/README.md) — evaluation reports, baseline comparisons,
exact config snapshots, and package/git versions for the headline run, alongside
[`docs/architecture.md`](docs/architecture.md) (pipeline + run-internals diagrams) and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Where to go next

- Image observations + CNN policy for pixel-based control.
- Recurrent policies (`RecurrentPPO`) for partial observability.
- Multi-agent variant via PettingZoo.
- Distributed training / larger sweeps with Ray RLlib.
