# Usage

## Install

```bash
python -m venv .venv
. .venv/bin/activate           # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[train,test,dev]"
# optional: pip install -e ".[optimize,viz,plot,track,serve,docs]"
```

## Train

```bash
# Fixed-map demo (early-stops in seconds)
python scripts/train.py --config configs/ppo.yaml --run-name demo

# Flagship: procedural maps + curriculum + CNN + reward shaping
python scripts/train.py --config configs/ppo_cnn.yaml --run-name cnn
```

Config values can be overridden Hydra-style:

```bash
python scripts/train.py --config configs/ppo_cnn.yaml \
    --set algorithm_kwargs.learning_rate=0.0005 n_envs=8
```

## Evaluate (held-out maps + promotion gate)

```bash
python scripts/evaluate.py --run runs/cnn --config configs/ppo_cnn.yaml --seeds 100 101 102
```

## Analyze

```bash
python scripts/plot_results.py --run runs/cnn          # learning curves PNG
python scripts/ablation.py --config configs/ppo_cnn.yaml # MLP vs CNN vs +shaping
python scripts/model_card.py --run runs/cnn            # MODEL_CARD.md
python scripts/record_video.py --run runs/cnn --config configs/ppo_cnn.yaml
```

## Optimize (Optuna)

```bash
python scripts/optimize.py --config configs/ppo.yaml --trials 30 --trial-timesteps 40000
```

## Serve (FastAPI)

```bash
RL_ENV_RUN=runs/cnn uvicorn rl_env.serving.app:app --port 8000
curl -X POST localhost:8000/predict -H "content-type: application/json" \
     -d '{"observation": [0.0, 0.0, 1.0, 1.0]}'
```

## Environments

| ID | Description |
| -- | ----------- |
| `rl_env/GridWorld-v0` | Base grid navigation (fixed or procedural). |
| `rl_env/WarehouseRouting-v0` | Business-framed: procedural, obstacle-rich routing. |
| `rl_env/WindyGridWorld-v0` | Stochastic "slip" transitions. |
