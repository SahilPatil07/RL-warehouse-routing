"""Model promotion and artifact-integrity primitives.

The governance layer is deliberately framework-independent: it evaluates a
JSON report, creates an immutable manifest, and verifies that the deployed
model bytes still match the approved artifact.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PromotionRejectedError(ValueError):
    """Raised when a candidate fails one or more promotion gates."""


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Wilson lower confidence bound for a Bernoulli success proportion."""
    if total <= 0:
        return 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = proportion + z * z / (2.0 * total)
    margin = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4 * total**2))
    return max(0.0, (centre - margin) / denominator)


def assess_report(
    report: dict[str, Any],
    *,
    min_success_rate: float,
    min_success_lower_bound: float,
    min_path_optimality: float,
    min_episodes: int,
) -> dict[str, Any]:
    """Evaluate a report against deterministic and statistical gates."""
    metrics = report.get("metrics", {})
    episodes = report.get("episodes", [])
    total = int(metrics.get("n_episodes", len(episodes)))
    successes = sum(bool(episode.get("success")) for episode in episodes)
    success_rate = float(metrics.get("success_rate", successes / total if total else 0.0))
    path_optimality = float(metrics.get("path_optimality", 0.0))
    lower_bound = wilson_lower_bound(successes, total)

    checks = {
        "minimum_episodes": total >= min_episodes,
        "success_rate": success_rate >= min_success_rate,
        "success_rate_wilson_lower_bound": lower_bound >= min_success_lower_bound,
        "path_optimality": path_optimality >= min_path_optimality,
    }
    return {
        "approved": all(checks.values()),
        "checks": checks,
        "observed": {
            "episodes": total,
            "successes": successes,
            "success_rate": success_rate,
            "success_rate_wilson_lower_bound_95": lower_bound,
            "path_optimality": path_optimality,
        },
        "thresholds": {
            "min_episodes": min_episodes,
            "min_success_rate": min_success_rate,
            "min_success_lower_bound": min_success_lower_bound,
            "min_path_optimality": min_path_optimality,
        },
    }


def build_manifest(
    *,
    model_path: str | Path,
    report: dict[str, Any],
    decision: dict[str, Any],
    model_name: str,
    version: str,
    source_commit: str,
) -> dict[str, Any]:
    """Create the immutable record associated with an approved model."""
    if not decision["approved"]:
        failed = [name for name, passed in decision["checks"].items() if not passed]
        raise PromotionRejectedError(f"Candidate failed promotion gates: {', '.join(failed)}")
    path = Path(model_path)
    return {
        "schema_version": 1,
        "model_name": model_name,
        "version": version,
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "algorithm": report.get("algorithm"),
        "environment": report.get("env_id"),
        "artifact": {
            "filename": "model.zip",
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        },
        "promotion": decision,
    }


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def verify_artifact(model_path: str | Path, manifest: dict[str, Any]) -> None:
    """Raise when deployed model bytes differ from the approved manifest."""
    expected = manifest.get("artifact", {}).get("sha256")
    actual = sha256_file(model_path)
    if not expected or actual != expected:
        raise RuntimeError(
            f"Model integrity verification failed: expected {expected}, got {actual}"
        )
