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

## Bounded continuation and harder-domain training

Continue a trusted checkpoint in a new run directory with `--resume` and
`--max-seconds`. The time limit is checked between training steps, not a hard
process deadline; evaluation, gradient updates, and final saving can add time.
Existing named run directories are rejected. Run summaries record both total
and additional timesteps.

```bash
pip install -e ".[train,multiagent]"
python scripts/train.py --config configs/ppo_cooperative.yaml \
    --run-name cooperative_demo --max-seconds 720
python scripts/evaluate_cooperative.py --run runs/cooperative_demo \
    --episodes 200 --seed-start 60000
```

The harder domain uses MPE2 Simple Spread: three agents must cover three
landmarks while avoiding collisions. This baseline is centralized joint-action
PPO with concatenated observations, not decentralized multi-agent PPO. Strict
success means every landmark is within 0.1 world units of an agent at the final
step and there are no final-step collisions. It does not imply a collision-free
trajectory. Reports also measure the fraction of steps with any collision.

The domain-specific evaluator writes `cooperative_evaluation.json` inside the
run directory, including model SHA-256, environment parameters, episode records,
and a random-action baseline using the same reset seeds. Use this evaluator,
not the GridWorld shortest-path rubric, for cooperative navigation.

### Measured local runs (2026-09-15)

The GridWorld continuation `cnn_refine_20260915` achieved 198/200 successes
(99.0%) on the previously used seed groups 200-204 and 497/500 (99.4%) on fresh
seed groups 900-904. The fresh-suite Wilson lower 95% endpoint is approximately
98.25%. This is one trained policy evaluated on the original 3-obstacle task,
not evidence of equivalent performance at higher obstacle counts or across
independent training seeds.

The initial cooperative run was interrupted. A three-minute continuation from
its 200,000-step checkpoint, `cooperative_recovery_20260915`, completed with
335,176 cumulative timesteps. Its best validation-reward checkpoint was tested
on 200 new paired seeds (60000-60199):

| Metric | Joint PPO | Random actions |
| -- | --: | --: |
| Strict final-state completion | 0/200 | 0/200 |
| Mean final landmark coverage | 9.83% | 0.83% |
| Mean final nearest-agent distance | 0.382 | 1.101 |
| Steps with any agent collision | 2.36% | 2.53% |
| Mean episode reward | -64.12 | -134.11 |

This is an incomplete learning baseline, not a solved task or a deployment
candidate. Better distance and reward do not establish successful coordination.
Further development needs a separate validation suite, controlled training
experiments, and independent training seeds before a new untouched final test.

### Shape-compatible reset curriculum

A two-agent checkpoint cannot be transferred into the current three-agent
network because both the concatenated observation width and `MultiDiscrete`
action width change. `ppo_cooperative_curriculum.yaml` therefore keeps three
agents and optionally places each one a fixed distance from a distinct landmark
at reset. `eval.env_kwargs.start_distance: null` guarantees that checkpoint
validation and reporting still use the standard MPE2 random starts.

```bash
python scripts/train.py --config configs/ppo_cooperative_curriculum.yaml \
    --resume runs/cooperative_recovery_20260915/final_model.zip \
    --run-name cooperative_near_20260915 --max-seconds 120
python scripts/train.py --config configs/ppo_cooperative_curriculum.yaml \
    --resume runs/cooperative_near_20260915/final_model.zip \
    --run-name cooperative_standard_20260915 --max-seconds 180 \
    --set env_kwargs.start_distance=null
```

The easy stage added 110,456 steps and the standard stage added 95,144 steps,
ending at 540,776 cumulative steps. Best-reward and final checkpoints were
compared on seeds 70000-70199; the final checkpoint had greater final coverage
(16.67% versus 9.67%) and lower mean landmark distance (0.339 versus 0.369), so
it was selected before opening the final-test suite.

On 500 untouched paired seeds (80000-80499), the selected final checkpoint had
0/500 strict successes, 16.87% mean final coverage, 0.329 mean nearest-agent
distance, and collision exposure on 2.786% of steps. Random actions had 0/500
strict successes, 0.80% coverage, 1.138 mean distance, and 2.34% collision
exposure. The curriculum improved proximity and coverage but not strict task
completion, and its collision exposure was slightly worse than random. The
policy is therefore not qualified. The report is
`runs/cooperative_standard_20260915/final_test_evaluation.json`.

Use explicit checkpoint and report paths when preserving selection provenance:

```bash
python scripts/evaluate_cooperative.py \
    --run runs/cooperative_standard_20260915 \
    --model runs/cooperative_standard_20260915/final_model.zip \
    --episodes 500 --seed-start 80000 \
    --report runs/cooperative_standard_20260915/final_test_evaluation.json
```

## Evaluate (metrics + qualification rubric)

```bash
python scripts/evaluate.py --run runs/cnn --config configs/ppo_cnn.yaml \
        --seeds 200 201 202 203 204 --episodes 40 --require-rubric
```

Every new evaluation report includes a `rubric` scorecard, observed values,
thresholds, criterion results, and per-evaluation-seed metrics. The CLI prints
each criterion. Without `--require-rubric`, the rubric is advisory and the
existing configured success-rate gate still applies. With the flag, any unmet
criterion returns exit code 1 after writing the report.

| Criterion | Default minimum | Points |
| -- | --: | --: |
| Episode count | 100 | 10 |
| Distinct evaluation-seed groups | 5 | 10 |
| Episodes in every seed group | 20 | 10 |
| Episode success rate | 0.85 | 20 |
| Lower endpoint of 95% Wilson success interval | 0.80 | 20 |
| Mean shortest-path efficiency, successes only | 0.90 | 10 |
| Mean shortest-path efficiency, all episodes (failures = 0) | 0.80 | 10 |
| Worst evaluation-seed group's success rate | 0.75 | 10 |

The score is the sum of points for passed criteria, not model accuracy or a
production-readiness rating. All eight criteria must pass for rubric acceptance.
Reward and episode-length statistics remain in the report's `metrics` section;
reward is not scored because shaping changes its scale.

Override thresholds in the training/evaluation YAML:

```yaml
eval:
    rubric:
        n_episodes: 200
        n_eval_seeds: 5
        min_episodes_per_seed: 40
        success_rate: 0.90
        success_wilson_lower_95: 0.85
        path_optimality_success_only: 0.95
        efficiency_all_episodes: 0.85
        worst_seed_success_rate: 0.80
```

Use unique nonnegative evaluation seeds and 1-1000 episodes per seed. Duplicate
episode identities, malformed outcomes, and invalid thresholds are rejected.
Choose thresholds before inspecting final-test results. Reserve separate seeds
and scenarios for tuning and final testing; this command does not enforce split
provenance. Different reset seeds do not necessarily produce different maps,
especially with fixed layouts. Wilson intervals assume independent Bernoulli
outcomes and can overstate certainty when episodes are correlated.

This rubric evaluates one saved policy. It does not yet measure independent
training-seed variability, run obstacle/slip stress scenarios, or compare a
challenger against a champion. The promotion CLI retains its separate gates;
use enforced evaluation as a preceding pipeline step, as CI does.

## Promote (model governance)

```bash
python scripts/promote.py --run runs/cnn --version 1.0.0 \
    --min-success-rate 0.85 --min-success-lower-bound 0.80 \
    --min-path-optimality 0.90 --min-episodes 100
```

Promotion creates `registry/warehouse-routing/1.0.0/` with the approved model,
evaluation report, and an immutable SHA-256 manifest. `production.json` is
updated atomically only when every gate passes. Rollback is a controlled pointer
change to a previously approved version; registered version directories are
never overwritten.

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

Production mode loads the approved version and verifies its checksum before
deserializing the policy:

```bash
RL_ENV_REGISTRY=registry RL_ENV_MODEL_NAME=warehouse-routing \
    uvicorn rl_env.serving.app:app --port 8000
```

## Environments

| ID | Description |
| -- | ----------- |
| `rl_env/GridWorld-v0` | Base grid navigation (fixed or procedural). |
| `rl_env/WarehouseRouting-v0` | Business-framed: procedural, obstacle-rich routing. |
| `rl_env/WindyGridWorld-v0` | Stochastic "slip" transitions. |
| `rl_env/CooperativeNavigation-v0` | MPE2 three-agent cooperative navigation; requires the `multiagent` extra. |
