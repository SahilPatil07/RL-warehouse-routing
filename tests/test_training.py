"""Integration tests for the training layer.

These exercise ``rl_env.training`` (config, seeding, env construction, run
metadata) and the curriculum callback. They require the RL training stack
(Stable-Baselines3 / PyTorch); when it is absent the whole module is skipped so
the lightweight test job stays dependency-free.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from rl_env.training import (  # noqa: E402 - imported after the skip guard
    ALGORITHMS,
    apply_overrides,
    build_run_dir,
    collect_metadata,
    load_config,
    make_vec,
    normalize_env_kwargs,
    resolve_model_path,
    resolve_policy_kwargs,
    set_global_seeds,
    write_json,
)
from rl_env.training.callbacks import CurriculumCallback  # noqa: E402
from rl_env.training.policies import GridFeaturesExtractor  # noqa: E402

pytestmark = pytest.mark.integration


def test_normalize_env_kwargs_converts_obstacles_to_tuples() -> None:
    out = normalize_env_kwargs({"size": 5, "obstacles": [[1, 1], [2, 3]]})
    assert out["obstacles"] == [(1, 1), (2, 3)]
    assert all(isinstance(o, tuple) for o in out["obstacles"])


def test_normalize_env_kwargs_handles_none() -> None:
    assert normalize_env_kwargs(None) == {}


def test_load_config_roundtrip(tmp_path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("algorithm: PPO\nseed: 7\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg == {"algorithm": "PPO", "seed": 7}


def test_write_json_roundtrip(tmp_path) -> None:
    import json

    path = tmp_path / "nested" / "out.json"
    write_json(path, {"a": 1, "b": [1, 2]})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "b": [1, 2]}


def test_collect_metadata_has_expected_keys() -> None:
    meta = collect_metadata({"seed": 1})
    for key in ("timestamp_utc", "git_commit", "python", "platform", "packages", "config"):
        assert key in meta
    assert meta["config"] == {"seed": 1}
    assert "stable-baselines3" in meta["packages"]


def test_set_global_seeds_is_reproducible() -> None:
    set_global_seeds(123)
    first = np.random.rand(5)
    set_global_seeds(123)
    second = np.random.rand(5)
    assert np.allclose(first, second)


def test_algorithms_registry() -> None:
    assert set(ALGORITHMS) == {"PPO", "A2C", "DQN"}


def test_build_run_dir_creates_subfolders(tmp_path) -> None:
    run_dir = build_run_dir(tmp_path, "PPO", run_name="unit")
    assert run_dir.name == "unit"
    for sub in ("checkpoints", "best_model", "eval", "tb", "monitor"):
        assert (run_dir / sub).is_dir()


def test_resolve_model_path_prefers_best_model(tmp_path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "best_model").mkdir(parents=True)
    best = run_dir / "best_model" / "best_model.zip"
    best.write_bytes(b"")
    (run_dir / "final_model.zip").write_bytes(b"")
    assert resolve_model_path(None, str(run_dir)) == best


def test_resolve_model_path_falls_back_to_final(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    final = run_dir / "final_model.zip"
    final.write_bytes(b"")
    assert resolve_model_path(None, str(run_dir)) == final


def test_resolve_model_path_errors() -> None:
    with pytest.raises(ValueError):
        resolve_model_path(None, None)
    with pytest.raises(FileNotFoundError):
        resolve_model_path(None, "does-not-exist")


def test_make_vec_builds_working_env() -> None:
    env = make_vec("rl_env/GridWorld-v0", n_envs=2, seed=0, env_kwargs={"size": 4})
    try:
        assert env.num_envs == 2
        obs = env.reset()
        assert obs.shape[0] == 2
    finally:
        env.close()


class _FakeModel:
    def __init__(self, buffer: list[dict]) -> None:
        self.ep_info_buffer = buffer


def test_curriculum_success_rate_requires_min_episodes() -> None:
    cb = CurriculumCallback(initial_obstacles=0, max_obstacles=5, min_episodes=3)
    cb.model = _FakeModel([{"is_success": True}, {"is_success": True}])
    assert cb._recent_success_rate() is None


def test_curriculum_success_rate_computes_mean() -> None:
    cb = CurriculumCallback(initial_obstacles=0, max_obstacles=5, min_episodes=3)
    cb.model = _FakeModel([{"is_success": True}, {"is_success": False}, {"is_success": True}])
    assert cb._recent_success_rate() == pytest.approx(2 / 3)


def test_apply_overrides_sets_nested_typed_values() -> None:
    cfg = {"algorithm_kwargs": {"learning_rate": 0.001}, "n_envs": 4}
    apply_overrides(cfg, ["algorithm_kwargs.learning_rate=0.01", "n_envs=8", "flag=true"])
    assert cfg["algorithm_kwargs"]["learning_rate"] == 0.01
    assert cfg["n_envs"] == 8
    assert cfg["flag"] is True


def test_apply_overrides_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        apply_overrides({}, ["missing_equals"])


def test_resolve_policy_kwargs_injects_cnn() -> None:
    kwargs = resolve_policy_kwargs(
        {"features_extractor": "grid_cnn", "features_dim": 64, "policy_kwargs": {"net_arch": [32]}}
    )
    assert kwargs["features_extractor_class"] is GridFeaturesExtractor
    assert kwargs["features_extractor_kwargs"] == {"features_dim": 64}
    assert kwargs["net_arch"] == [32]


def test_resolve_policy_kwargs_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        resolve_policy_kwargs({"features_extractor": "nope"})


def test_grid_cnn_forward_shape() -> None:
    import torch

    env = make_vec("rl_env/GridWorld-v0", 1, 0, {"size": 5, "observation_mode": "grid"})
    try:
        extractor = GridFeaturesExtractor(env.observation_space, features_dim=48)
        obs = torch.as_tensor(env.observation_space.sample()[None]).float()
        assert extractor(obs).shape == (1, 48)
    finally:
        env.close()
