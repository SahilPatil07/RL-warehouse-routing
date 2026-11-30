"""Verify that evaluation never silently uses the easy training resets."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("stable_baselines3")
pytestmark = pytest.mark.integration


def test_evaluator_uses_validation_reset_settings(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_cooperative.py"
    spec = importlib.util.spec_from_file_location("cooperative_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.argv", [str(path), "--run", str(tmp_path)])
    monkeypatch.setattr(
        module,
        "load_config",
        lambda _: {
            "env_id": "rl_env/CooperativeNavigation-v0",
            "env_kwargs": {"n_agents": 3, "start_distance": 0.2},
            "eval": {"env_kwargs": {"start_distance": None}},
        },
    )
    monkeypatch.setattr(module, "resolve_model_path", lambda *_: "model.zip")
    monkeypatch.setattr(module, "sha256_file", lambda _: "test-digest")
    monkeypatch.setattr(module, "PPO", Mock())
    evaluator = Mock(return_value={"metrics": {}})
    monkeypatch.setattr(module, "evaluate_policy", evaluator)
    module.main()
    assert evaluator.call_count == 2
    for call in evaluator.call_args_list:
        assert call.args[1] == {"n_agents": 3, "start_distance": None}
        assert call.args[2] == list(range(50000, 50100))


def test_explicit_checkpoint_and_report_are_used(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_cooperative.py"
    spec = importlib.util.spec_from_file_location("cooperative_explicit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = tmp_path / "final_report.json"
    model = tmp_path / "final_model.zip"
    monkeypatch.setattr(
        "sys.argv",
        [str(path), "--run", str(tmp_path), "--model", str(model), "--report", str(report)],
    )
    monkeypatch.setattr(
        module,
        "load_config",
        lambda _: {"env_id": "rl_env/CooperativeNavigation-v0", "env_kwargs": {}},
    )
    resolver = Mock(return_value=model)
    monkeypatch.setattr(module, "resolve_model_path", resolver)
    monkeypatch.setattr(module, "sha256_file", lambda _: "test-digest")
    monkeypatch.setattr(module, "PPO", Mock())
    monkeypatch.setattr(module, "evaluate_policy", Mock(return_value={"metrics": {}}))
    writer = Mock()
    monkeypatch.setattr(module, "write_json", writer)
    module.main()
    resolver.assert_called_once_with(str(model), str(tmp_path))
    assert writer.call_args.args[0] == report
