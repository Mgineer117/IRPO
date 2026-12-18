"""Reward normalization, critic network, and advantage utilities."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from torch import Tensor, nn


class _RunningVariance(nn.Module):
    """Variance-only reward normalizer matching the research reward RMS use."""

    def __init__(self, shape: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, values: Tensor) -> None:
        values = values.detach().reshape(-1, self.mean.numel()).float()
        batch_count = torch.tensor(float(values.shape[0]), device=values.device)
        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)
        count = self.count
        delta = batch_mean - self.mean
        total = count + batch_count
        mean = self.mean + delta * batch_count / total
        m2 = self.var * count + batch_var * batch_count + delta.square() * count * batch_count / total
        self.mean.copy_(mean)
        self.var.copy_(m2 / total)
        self.count.copy_(total)


class _StateEncoder(nn.Module):
    def __init__(self, observation_space: spaces.Box, output_dim: int, depth: int) -> None:
        super().__init__()
        input_dim = int(np.prod(observation_space.shape))
        layers: list[nn.Module] = [nn.Flatten()]
        width = 512
        for index in range(depth):
            layers.extend((nn.Linear(input_dim if index == 0 else width, width), nn.ReLU()))
        layers.extend((nn.Linear(width, output_dim), nn.ReLU()))
        self.body = nn.Sequential(*layers)

    def forward(self, observations: Tensor) -> Tensor:
        return self.body(observations.float())


class _ValueNetwork(nn.Module):
    def __init__(self, observation_space: spaces.Box) -> None:
        super().__init__()
        self.encoder = _StateEncoder(observation_space, 512, depth=2)
        self.value = nn.Linear(512, 1)

    def forward(self, observations: Tensor) -> Tensor:
        return self.value(self.encoder(observations))


def _gae(
    rewards: Tensor,
    terminations: Tensor,
    truncations: Tensor,
    values: Tensor,
    next_values: Tensor,
    gamma: float,
    gae_lambda: float,
    n_steps: int,
    n_envs: int,
) -> tuple[Tensor, Tensor]:
    """GAE over time-major VecEnv rollouts, retaining time-limit bootstrap."""

    shape = (n_steps, n_envs)
    reward = rewards.reshape(shape)
    terminated = terminations.reshape(shape)
    truncated = truncations.reshape(shape)
    value = values.reshape(shape)
    next_value = next_values.reshape(shape)
    advantages = torch.zeros_like(reward)
    running = torch.zeros(n_envs, device=rewards.device)
    for index in range(n_steps - 1, -1, -1):
        done = torch.maximum(terminated[index], truncated[index])
        delta = reward[index] + gamma * next_value[index] * (1.0 - terminated[index]) - value[index]
        running = delta + gamma * gae_lambda * running * (1.0 - done)
        advantages[index] = running
    return advantages.flatten(), (value + advantages).flatten()
