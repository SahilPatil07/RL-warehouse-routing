# Architecture

## End-to-end pipeline

```mermaid
flowchart LR
    A[Procedural generation\nBFS solvability guarantee] --> B[Baseline\nrandom vs BFS oracle]
    B --> C[Train\nPPO/A2C/DQN + curriculum + CNN]
    C --> D[Evaluate\nheld-out seeds + promotion gate]
    D --> E{Promotion gates passed?}
    E -- yes --> REG[Versioned registry\nmodel + report + SHA-256 manifest]
    REG --> F[Serve verified artifact\nFastAPI /predict]
    E -- no --> C
    C --> G[Optimize\nOptuna HPO]
    G --> C
    C --> H[Track\nMLflow]
    D --> I[Report\nmodel card, plots, GIF]
```

## Training run internals

```mermaid
flowchart TD
    subgraph Run["runs/&lt;name&gt;/"]
        direction LR
        M[Monitor-wrapped\nvec envs] --> P[PPO/A2C/DQN]
        P -->|periodic| CK[checkpoints/]
        P -->|eval_freq| EV[EvalCallback]
        EV -->|new best| BM[best_model/]
        P --> CC[CurriculumCallback\nraises obstacle count]
        CC --> M
        P --> FM[final_model.zip]
    end
    BM --> Report[evaluate.py]
    Report --> RPT[evaluation_report.json\nsuccess rate, CI, optimality]
```

## Component map

| Component | Description |
| --------- | ----------- |
| `generate` | BFS-verified solvable procedural mazes |
| `baseline` | random policy vs. BFS-optimal oracle |
| `train` | PPO/A2C/DQN, curriculum, CNN policy, reward shaping |
| `evaluate` | multi-seed held-out generalization + promotion gate |
| `promote` | Wilson confidence gate + immutable model manifest + production pointer |
| `optimize` | Optuna hyperparameter search (pruned) |
| `serve` | FastAPI inference microservice with artifact-integrity verification |

## Package layout

- `src/rl_env/envs/grid_world.py` — the environment (procedural generation,
  curriculum hook, reward shaping, stochastic slip, three render modes).
- `src/rl_env/envs/pathfinding.py` — BFS used for the solvability guarantee,
  the optimal-path metric, and the expert oracle.
- `src/rl_env/training/` — config/seeding/env helpers, the CNN feature
  extractor, the curriculum callback, and optional MLflow tracking.
- `src/rl_env/governance.py` — promotion decisions, Wilson confidence bounds,
  SHA-256 manifests, and serving-time artifact verification.
- `src/rl_env/serving/app.py` — FastAPI inference service.
- `scripts/` — train, evaluate, baseline, benchmark, optimize, ablation,
  plot_results, model_card, record_video.

## Design choices

- **Observation modes**: compact `coords` for fixed maps; `grid` planes for the
  CNN so the policy can see obstacles and generalize.
- **Policy-invariant reward shaping**: `gamma * Phi(s') - Phi(s)` with
  `Phi(s) = -BFS_distance`, which speeds learning without changing the optimum.
- **Tiered tests**: unit tests run without the RL stack; integration tests
  auto-skip when Stable-Baselines3 is absent, keeping CI fast.

