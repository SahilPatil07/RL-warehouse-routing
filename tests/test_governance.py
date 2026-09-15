"""Tests for model promotion and artifact integrity governance."""

from __future__ import annotations

import pytest

from rl_env.governance import (
    PromotionRejectedError,
    assess_report,
    build_manifest,
    verify_artifact,
    wilson_lower_bound,
)


def _report(successes: int = 95, total: int = 100, optimality: float = 0.97) -> dict:
    return {
        "algorithm": "PPO",
        "env_id": "rl_env/WarehouseRouting-v0",
        "metrics": {
            "n_episodes": total,
            "success_rate": successes / total,
            "path_optimality": optimality,
        },
        "episodes": [{"success": index < successes} for index in range(total)],
    }


def test_wilson_lower_bound_penalises_small_samples() -> None:
    assert wilson_lower_bound(9, 10) < wilson_lower_bound(90, 100)


def test_assess_report_approves_robust_candidate() -> None:
    decision = assess_report(
        _report(),
        min_success_rate=0.90,
        min_success_lower_bound=0.85,
        min_path_optimality=0.95,
        min_episodes=100,
    )
    assert decision["approved"] is True
    assert decision["observed"]["success_rate_wilson_lower_bound_95"] > 0.85


def test_assess_report_rejects_underpowered_candidate() -> None:
    decision = assess_report(
        _report(successes=10, total=10),
        min_success_rate=0.90,
        min_success_lower_bound=0.80,
        min_path_optimality=0.90,
        min_episodes=100,
    )
    assert decision["approved"] is False
    assert decision["checks"]["minimum_episodes"] is False


def test_manifest_verifies_and_detects_tampering(tmp_path) -> None:
    model = tmp_path / "model.zip"
    model.write_bytes(b"approved model bytes")
    decision = assess_report(
        _report(),
        min_success_rate=0.90,
        min_success_lower_bound=0.85,
        min_path_optimality=0.95,
        min_episodes=100,
    )
    manifest = build_manifest(
        model_path=model,
        report=_report(),
        decision=decision,
        model_name="warehouse-routing",
        version="1.0.0",
        source_commit="abc123",
    )
    verify_artifact(model, manifest)
    model.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        verify_artifact(model, manifest)


def test_manifest_rejects_failed_decision(tmp_path) -> None:
    model = tmp_path / "model.zip"
    model.write_bytes(b"candidate")
    decision = assess_report(
        _report(successes=50),
        min_success_rate=0.90,
        min_success_lower_bound=0.85,
        min_path_optimality=0.95,
        min_episodes=100,
    )
    with pytest.raises(PromotionRejectedError, match="promotion gates"):
        build_manifest(
            model_path=model,
            report=_report(successes=50),
            decision=decision,
            model_name="warehouse-routing",
            version="1.0.0",
            source_commit="abc123",
        )
