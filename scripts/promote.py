"""Promote an evaluated candidate to the filesystem model registry.

Promotion requires enough held-out episodes, a point success threshold, a
Wilson lower confidence bound, and path optimality. Approved artifacts are
copied into an immutable version directory with a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path

from rl_env.governance import assess_report, build_manifest
from rl_env.training import resolve_model_path, write_json

LOGGER = logging.getLogger("rl_env.promote")


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote an evaluated model.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-name", default="warehouse-routing")
    parser.add_argument("--version", required=True, help="Immutable release version, e.g. 1.0.0.")
    parser.add_argument("--registry", type=Path, default=Path("registry"))
    parser.add_argument("--min-success-rate", type=float, default=0.85)
    parser.add_argument("--min-success-lower-bound", type=float, default=0.80)
    parser.add_argument("--min-path-optimality", type=float, default=0.90)
    parser.add_argument("--min-episodes", type=int, default=100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    report_path = args.run / "evaluation_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluate the run first; report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    decision = assess_report(
        report,
        min_success_rate=args.min_success_rate,
        min_success_lower_bound=args.min_success_lower_bound,
        min_path_optimality=args.min_path_optimality,
        min_episodes=args.min_episodes,
    )
    if not decision["approved"]:
        LOGGER.error("Promotion rejected: %s", decision)
        return 1

    model_path = resolve_model_path(None, str(args.run))
    version_dir = args.registry / args.model_name / args.version
    if version_dir.exists():
        raise FileExistsError(f"Refusing to overwrite immutable version: {version_dir}")
    version_dir.mkdir(parents=True)
    destination = version_dir / "model.zip"
    shutil.copy2(model_path, destination)
    shutil.copy2(report_path, version_dir / "evaluation_report.json")

    manifest = build_manifest(
        model_path=destination,
        report=report,
        decision=decision,
        model_name=args.model_name,
        version=args.version,
        source_commit=_git_commit(),
    )
    write_json(version_dir / "manifest.json", manifest)

    pointer = args.registry / args.model_name / "production.json"
    pointer_tmp = pointer.with_suffix(".tmp")
    write_json(pointer_tmp, {"version": args.version, "manifest": f"{args.version}/manifest.json"})
    pointer_tmp.replace(pointer)
    LOGGER.info("Promoted %s:%s -> %s", args.model_name, args.version, version_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
