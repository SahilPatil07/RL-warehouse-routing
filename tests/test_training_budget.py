"""Training budgets are bounded and validated before learning."""

import pytest

pytest.importorskip("stable_baselines3")

from rl_env.training.callbacks import WallClockCallback  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_budget(seconds):
    with pytest.raises(ValueError):
        WallClockCallback(seconds)


def test_budget_stops_after_deadline(monkeypatch):
    clock = iter([100.0, 109.0, 110.0])
    monkeypatch.setattr("rl_env.training.callbacks.time.monotonic", lambda: next(clock))
    callback = WallClockCallback(10)
    callback._on_training_start()
    assert callback._on_step()
    assert not callback._on_step()
