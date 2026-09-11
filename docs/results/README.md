# Results

Full metrics and reproducibility artifacts for the flagship CNN run (`runs/cnn`,
400k timesteps, `configs/ppo_cnn.yaml`).

## Headline (held-out generalization)

200 episodes across 5 seeds the agent never trained on:

| Metric | Random policy | **CNN agent** | BFS oracle (upper bound) |
| ------ | -------------- | -------------- | ------------------------ |
| Success rate | ~82% | **91.5%** | 100% |
| Path optimality | ~14% | **97.3%** | 100% |
| Reward (mean ± 95% CI) | ~-2.4 | **0.87 ± 0.44** | ~0.95 |

An MLP baseline on the same task generalized to only ~25% held-out success —
switching to a CNN over the grid observation (plus BFS potential-based reward
shaping and a difficulty curriculum) closed most of the gap to the oracle.

## Where this matters (business framing)

The same environment is registered as `rl_env/WarehouseRouting-v0` — a grid of
cells with obstacles (shelving/congestion) and a randomly placed pick target,
which maps directly onto:

- **Automated warehouse routing** — routing a picking robot/AGV around
  obstacles to a target bin, re-planning as the map changes.
- **Last-mile / indoor navigation** — an agent that must reach a goal in a
  partially blocked space without a hand-coded planner.
- **Generalization under distribution shift** — the promotion gate and
  held-out evaluation are the same pattern used to certify a model is safe to
  deploy on layouts it hasn't seen, before it goes near real hardware.

## Files in this folder

| File | Contents |
| ---- | -------- |
| `evaluation_report.json` | Full per-episode results for the 91.5% / 97.3% headline numbers |
| `summary.json` | Training run headline (algorithm, timesteps, best eval reward) |
| `metadata.json` | Reproducibility snapshot: git commit, package versions, platform |
| `config.snapshot.yaml` | Exact hyperparameters used for this run |
| `baselines.json` | Random-policy vs. BFS-oracle reference metrics |

See [`../learning_curves.png`](../learning_curves.png) for the training curve,
[`../rollout.gif`](../rollout.gif) for a rollout on unseen mazes, and
[`../MODEL_CARD.md`](../MODEL_CARD.md) for the full model card.

Regenerate any of this with:

```powershell
python scripts/evaluate.py --run runs/cnn --config configs/ppo_cnn.yaml --seeds 200 201 202 203 204
python scripts/plot_results.py --run runs/cnn
python scripts/model_card.py --run runs/cnn
python scripts/record_video.py --run runs/cnn --config configs/ppo_cnn.yaml
```
