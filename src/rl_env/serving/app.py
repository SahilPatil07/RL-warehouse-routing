"""FastAPI inference service for a trained rl_env policy.

Exposes the policy over HTTP so it can be deployed like any ML microservice.

Run:
    RL_ENV_MODEL_PATH=runs/cnn/best_model/best_model.zip \
        uvicorn rl_env.serving.app:app --host 0.0.0.0 --port 8000

Then POST an observation:
    curl -X POST localhost:8000/predict -H "content-type: application/json" \
         -d '{"observation": [0.0, 0.0, 1.0, 1.0]}'
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rl_env.governance import load_manifest, verify_artifact
from rl_env.training import ALGORITHMS, resolve_model_path

app = FastAPI(title="rl_env policy server", version="1.0.0")


class PredictRequest(BaseModel):
    observation: list[Any] = Field(..., description="Observation matching the model's space.")
    deterministic: bool = True


class PredictResponse(BaseModel):
    action: int


@lru_cache(maxsize=1)
def _load_model() -> Any:
    """Load the policy once, from env-configured path/algorithm."""
    algo = os.environ.get("RL_ENV_ALGO", "PPO").upper()
    if algo not in ALGORITHMS:
        raise RuntimeError(f"Unknown RL_ENV_ALGO {algo!r}.")
    registry = os.environ.get("RL_ENV_REGISTRY")
    model_name = os.environ.get("RL_ENV_MODEL_NAME")
    model_path = os.environ.get("RL_ENV_MODEL_PATH")
    run_dir = os.environ.get("RL_ENV_RUN")
    manifest_path: Path | None = None
    if registry and model_name:
        pointer_path = Path(registry) / model_name / "production.json"
        pointer = load_manifest(pointer_path)
        manifest_path = pointer_path.parent / pointer["manifest"]
        path = manifest_path.parent / "model.zip"
    else:
        if not model_path and not run_dir:
            raise RuntimeError(
                "Set RL_ENV_MODEL_PATH, RL_ENV_RUN, or RL_ENV_REGISTRY + RL_ENV_MODEL_NAME."
            )
        path = resolve_model_path(model_path, run_dir)
    if manifest_path is not None:
        verify_artifact(path, load_manifest(manifest_path))
    return ALGORITHMS[algo].load(path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    model = _load_model()
    return {
        "algorithm": os.environ.get("RL_ENV_ALGO", "PPO").upper(),
        "observation_space": str(model.observation_space),
        "action_space": str(model.action_space),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    model = _load_model()
    try:
        obs = np.asarray(request.observation, dtype=np.float32)
        action, _ = model.predict(obs, deterministic=request.deterministic)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid observation: {exc}") from exc
    return PredictResponse(action=int(action))
