# Results

Full metrics and reproducibility artifacts for the flagship CNN run (`runs/cnn`,
400k timesteps, `configs/ppo_cnn.yaml`).

## GridWorld evaluation

The saved PPO evaluation covers 200 episodes across five evaluation seed groups
(200-204). It reports 91.5% success and 97.3% mean path efficiency among
successful episodes. The baseline report is a separate run over 150 episodes
in seed groups 10-14, so these numbers are context, not a paired comparison.

| Saved run | Episodes | Success rate | Path efficiency, successful episodes |
| --------- | -------: | -----------: | -----------------------------------: |
| PPO CNN | 200 | 91.5% | 97.3% |
| Random policy | 150 | 82.0% | 14.1% |
| BFS oracle | 150 | 100% | 100% |

These are simulated grid tasks, not real warehouse trials. The PPO result is
from one training seed; evaluation seeds do not establish variability across
independent training runs. Reward uses shaping and is not directly comparable
across configurations. The trained checkpoint is not included in this repository.

## Scope

`rl_env/WarehouseRouting-v0` provides a warehouse-framed grid environment for
experimentation. Its discrete simulation does not model real robot dynamics,
operational constraints, or safety requirements. Evaluation gates help compare
experiments; passing them is not a safety certification.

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

After training a new checkpoint as described in [Usage](../usage.md), generate
corresponding artifacts for that run with:

```powershell
python scripts/evaluate.py --run runs/cnn --config configs/ppo_cnn.yaml --seeds 200 201 202 203 204
python scripts/plot_results.py --run runs/cnn
python scripts/model_card.py --run runs/cnn
python scripts/record_video.py --run runs/cnn --config configs/ppo_cnn.yaml
```
