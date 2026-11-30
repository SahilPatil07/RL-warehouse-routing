"""Qualification criteria must expose weak groups and invalid evidence."""

from __future__ import annotations

import pytest

from rl_env.evaluation import evaluate_rubric


def _records() -> list[dict]:
    return [
        {"seed": seed, "episode": episode, "success": True, "efficiency": 1.0}
        for seed in range(5)
        for episode in range(20)
    ]


def test_perfect_candidate_passes_all_criteria() -> None:
    result = evaluate_rubric(_records())
    assert result["passed"]
    assert result["score"] == result["max_score"] == 100
    assert len(result["per_eval_seed"]) == 5


def test_aggregate_success_cannot_hide_weak_seed() -> None:
    records = _records()
    for record in records[:10]:
        record.update(success=False, efficiency=0.0)
    result = evaluate_rubric(records)
    assert result["metrics"]["success_rate"] == 0.9
    assert result["metrics"]["path_optimality_success_only"] == 1.0
    assert result["metrics"]["efficiency_all_episodes"] == 0.9
    assert result["metrics"]["worst_seed_success_rate"] == 0.5
    assert not result["passed"]
    assert result["score"] == 90


def test_single_seed_is_not_sufficient_coverage() -> None:
    records = _records()
    for index, record in enumerate(records):
        record.update(seed=0, episode=index)
    result = evaluate_rubric(records)
    assert not result["passed"]
    assert result["metrics"]["n_eval_seeds"] == 1


def test_all_failures_have_zero_efficiency() -> None:
    records = _records()
    for record in records:
        record.update(success=False, efficiency=0.0)
    result = evaluate_rubric(records)
    assert result["metrics"]["path_optimality_success_only"] == 0
    assert result["metrics"]["success_wilson_lower_95"] == 0
    assert not result["passed"]


@pytest.mark.parametrize("records", [[], [{"success": True}], _records() * 2])
def test_missing_or_duplicate_evidence_rejected(records) -> None:
    with pytest.raises(ValueError):
        evaluate_rubric(records)


@pytest.mark.parametrize(
    "patch",
    [
        {"success": "false"},
        {"efficiency": float("nan")},
        {"efficiency": float("inf")},
        {"efficiency": -0.1},
        {"efficiency": 1.1},
        {"success": False, "efficiency": 1.0},
    ],
)
def test_invalid_record_rejected(patch) -> None:
    records = _records()
    records[0].update(patch)
    with pytest.raises(ValueError):
        evaluate_rubric(records)


@pytest.mark.parametrize(
    "thresholds",
    [{"unknown": 0}, {"success_rate": float("nan")}, {"n_episodes": 0}, {"n_eval_seeds": 1.5}],
)
def test_invalid_threshold_rejected(thresholds) -> None:
    with pytest.raises(ValueError):
        evaluate_rubric(_records(), thresholds)


def test_custom_thresholds_are_recorded() -> None:
    result = evaluate_rubric(_records(), {"n_episodes": 101})
    assert not result["passed"]
    assert result["criteria"][0]["minimum"] == 101
