"""Evaluation CLI report and gate integration without training a model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("stable_baselines3")
pytestmark = pytest.mark.integration


@pytest.fixture(name="evaluator")
def evaluator_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("required,expected", [(False, 0), (True, 1)])
def test_rubric_report_written_before_gate(evaluator, monkeypatch, tmp_path, required, expected):
    report_path = tmp_path / "report.json"
    arguments = ["evaluate.py", "--model", "model.zip", "--report", str(report_path)]
    if required:
        arguments.append("--require-rubric")
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(evaluator, "load_config", lambda _: {"env_id": "rl_env/GridWorld-v0"})
    monkeypatch.setattr(evaluator, "resolve_model_path", lambda *_: Path("model.zip"))
    monkeypatch.setattr(evaluator, "ALGORITHMS", {"PPO": Mock()})
    records = [
        {"seed": 0, "episode": 0, "success": True, "efficiency": 1.0, "reward": 1, "length": 8}
    ]
    monkeypatch.setattr(evaluator, "run_episodes", lambda *args: records)
    assert evaluator.main() == expected
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert not report["rubric"]["passed"]
    assert report["metrics"]["success_rate"] == 1.0
    assert report["rubric"]["metrics"]["n_episodes"] == 1


@pytest.mark.parametrize(
    "episodes,seeds", [(0, [0]), (1001, [0, 1]), (1, []), (1, [0, 0]), (1, [-1])]
)
def test_invalid_rollout_sampling_rejected(evaluator, episodes, seeds):
    with pytest.raises(ValueError):
        evaluator.run_episodes(Mock(), "rl_env/GridWorld-v0", {}, episodes, seeds, True, False)
