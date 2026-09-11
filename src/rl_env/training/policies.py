"""Custom feature extractors / policies for rl_env.

The ``"grid"`` observation is a ``(3, H, W)`` stack of agent / goal / obstacle
planes. Feeding it to an MLP discards spatial structure; a small CNN preserves
it and generalizes far better to unseen layouts.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class GridFeaturesExtractor(BaseFeaturesExtractor):
    """A compact CNN for small multi-channel grid observations."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        assert observation_space.shape is not None
        n_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flat = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


# Name -> class registry, selectable from a training config.
FEATURE_EXTRACTORS: dict[str, type[BaseFeaturesExtractor]] = {
    "grid_cnn": GridFeaturesExtractor,
}
