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
