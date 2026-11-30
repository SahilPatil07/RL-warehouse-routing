"""Record-derived evaluation metrics and a versioned qualification rubric."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from rl_env.governance import wilson_lower_bound

DEFAULT_THRESHOLDS: dict[str, float] = {
    "n_episodes": 100,
    "n_eval_seeds": 5,
    "min_episodes_per_seed": 20,
    "success_rate": 0.85,
    "success_wilson_lower_95": 0.80,
    "path_optimality_success_only": 0.90,
    "efficiency_all_episodes": 0.80,
    "worst_seed_success_rate": 0.75,
}

WEIGHTS = dict(zip(DEFAULT_THRESHOLDS, (10, 10, 10, 20, 20, 10, 10, 10), strict=True))


def evaluate_rubric(
    records: list[dict[str, Any]], thresholds: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Score all required criteria; reject missing, duplicate, or invalid evidence."""
    limits = DEFAULT_THRESHOLDS.copy()
    if thresholds is not None:
        unknown = thresholds.keys() - limits.keys()
        if unknown:
            raise ValueError(f"Unknown rubric thresholds: {sorted(unknown)}")
        limits.update(thresholds)
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid threshold {name}")
        if not math.isfinite(value):
            raise ValueError(f"Non-finite threshold {name}")
        if name in {"n_episodes", "n_eval_seeds", "min_episodes_per_seed"}:
            if value < 1 or int(value) != value:
                raise ValueError(f"{name} must be a positive integer")
        elif not 0 <= value <= 1:
            raise ValueError(f"{name} must be between zero and one")

    if not records:
        raise ValueError("Rubric requires episode records")
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    identities: set[tuple[int, int]] = set()
    for record in records:
        seed, episode = record.get("seed"), record.get("episode")
        if type(seed) is not int or type(episode) is not int or episode < 0:
            raise ValueError("Each record requires integer seed and nonnegative episode")
        identity = (seed, episode)
        if identity in identities:
            raise ValueError(f"Duplicate episode: {identity}")
        identities.add(identity)
        success, efficiency = record.get("success"), record.get("efficiency")
        if type(success) is not bool:
            raise ValueError("Episode success must be a boolean")
        if (
            isinstance(efficiency, bool)
            or not isinstance(efficiency, (int, float))
            or not math.isfinite(efficiency)
            or not 0 <= efficiency <= 1
            or (not success and efficiency != 0)
        ):
            raise ValueError("Efficiency must be finite, in [0, 1], and zero for failures")
        groups[seed].append(record)

    per_seed = []
    for seed, group in sorted(groups.items()):
        successes = sum(record["success"] for record in group)
        per_seed.append(
            {
                "seed": seed,
                "n_episodes": len(group),
                "success_rate": successes / len(group),
                "success_wilson_lower_95": wilson_lower_bound(successes, len(group)),
                "efficiency_all_episodes": sum(record["efficiency"] for record in group)
                / len(group),
            }
        )
    total = len(records)
    successes = sum(record["success"] for record in records)
    efficiency_sum = sum(record["efficiency"] for record in records)
    metrics = {
        "n_episodes": total,
        "n_eval_seeds": len(groups),
        "min_episodes_per_seed": min(len(group) for group in groups.values()),
        "success_rate": successes / total,
        "success_wilson_lower_95": wilson_lower_bound(successes, total),
        "path_optimality_success_only": efficiency_sum / successes if successes else 0.0,
        "efficiency_all_episodes": efficiency_sum / total,
        "worst_seed_success_rate": min(group["success_rate"] for group in per_seed),
    }
    criteria = [
        {
            "metric": name,
            "observed": metrics[name],
            "minimum": minimum,
            "weight": WEIGHTS[name],
            "passed": metrics[name] >= minimum,
        }
        for name, minimum in limits.items()
    ]
    return {
        "schema_version": 1,
        "rubric_id": "routing-evaluation-v1",
        "passed": all(item["passed"] for item in criteria),
        "score": sum(item["weight"] for item in criteria if item["passed"]),
        "max_score": 100,
        "criteria": criteria,
        "metrics": metrics,
        "per_eval_seed": per_seed,
        "limitations": [
            "Score is weighted criterion completion, not model accuracy.",
            "Evaluation seeds do not establish independent training-seed robustness.",
            "Wilson bounds assume independent Bernoulli outcomes; correlated layouts can weaken them.",
            "No stress scenarios or held-out split provenance are verified by this rubric.",
        ],
    }
