# RL_ENV

A production-grade reinforcement-learning project: a custom
[Gymnasium](https://gymnasium.farama.org/) environment plus an end-to-end
training, evaluation, optimization, and **serving** pipeline.

## Why it exists

Most RL demos stop at "it trained." This project demonstrates the full
lifecycle an ML engineer ships:

**generate → baseline → train (curriculum + CNN) → tune (Optuna) →
evaluate (gated) → benchmark → visualize → serve.**

## Highlights

- Procedurally generated, BFS-verified **solvable** mazes.
- **CNN policy** + potential-based reward shaping to generalize to unseen maps.
- Automatic **difficulty curriculum**.
- Rigorous evaluation vs. a **BFS expert oracle** with a CI promotion gate.
- **Optuna** hyperparameter search, **MLflow** tracking, **FastAPI** serving.
- Full quality gate: ruff, mypy, tiered pytest, GitHub Actions, Docker.

See [Usage](usage.md) to get started.
