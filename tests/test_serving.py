"""Integration test for the FastAPI serving app.

Requires the training stack (to build a model), FastAPI, and httpx. Skipped
automatically when any are missing.
"""

from __future__ import annotations

import gymnasium as gym
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from stable_baselines3 import PPO  # noqa: E402

import rl_env  # noqa: E402, F401 - registers environments
from rl_env.governance import assess_report, build_manifest  # noqa: E402
from rl_env.training import write_json  # noqa: E402

pytestmark = pytest.mark.integration


def test_predict_endpoint(tmp_path, monkeypatch) -> None:
    env = gym.make("rl_env/GridWorld-v0", size=4)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64)
    model_path = tmp_path / "model.zip"
    model.save(model_path)

    monkeypatch.setenv("RL_ENV_MODEL_PATH", str(model_path))
    monkeypatch.setenv("RL_ENV_ALGO", "PPO")

    from fastapi.testclient import TestClient

    from rl_env.serving.app import _load_model, app

    _load_model.cache_clear()  # avoid a stale model from another test
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    response = client.post("/predict", json={"observation": [0.0, 0.0, 1.0, 1.0]})
    assert response.status_code == 200
    assert 0 <= response.json()["action"] <= 3

    bad = client.post("/predict", json={"observation": "not-an-array"})
    assert bad.status_code == 422


def test_registry_model_is_integrity_checked(tmp_path, monkeypatch) -> None:
    env = gym.make("rl_env/GridWorld-v0", size=4)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64)
    version_dir = tmp_path / "registry" / "warehouse-routing" / "1.0.0"
    version_dir.mkdir(parents=True)
    model_path = version_dir / "model.zip"
    model.save(model_path)

    report = {
        "algorithm": "PPO",
        "env_id": "rl_env/GridWorld-v0",
        "metrics": {"n_episodes": 100, "success_rate": 1.0, "path_optimality": 1.0},
        "episodes": [{"success": True} for _ in range(100)],
    }
    decision = assess_report(
        report,
        min_success_rate=0.9,
        min_success_lower_bound=0.9,
        min_path_optimality=0.9,
        min_episodes=100,
    )
    manifest = build_manifest(
        model_path=model_path,
        report=report,
        decision=decision,
        model_name="warehouse-routing",
        version="1.0.0",
        source_commit="abc123",
    )
    write_json(version_dir / "manifest.json", manifest)
    write_json(
        version_dir.parent / "production.json",
        {"version": "1.0.0", "manifest": "1.0.0/manifest.json"},
    )

    monkeypatch.delenv("RL_ENV_MODEL_PATH", raising=False)
    monkeypatch.delenv("RL_ENV_RUN", raising=False)
    monkeypatch.setenv("RL_ENV_REGISTRY", str(tmp_path / "registry"))
    monkeypatch.setenv("RL_ENV_MODEL_NAME", "warehouse-routing")

    from fastapi.testclient import TestClient

    from rl_env.serving.app import _load_model, app

    _load_model.cache_clear()
    client = TestClient(app)
    response = client.post("/predict", json={"observation": [0.0, 0.0, 1.0, 1.0]})
    assert response.status_code == 200

    _load_model.cache_clear()
    model_path.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        _load_model()
