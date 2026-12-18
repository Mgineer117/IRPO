"""ALLO's offline pretraining, online fitting, and intrinsic rewards."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from torch import Tensor, nn
from tqdm.auto import tqdm

from .intrinsic import _RunningVariance
from .replay import TrajectoryReplay

if TYPE_CHECKING:
    from .irpo import _Rollout


def terminal_observations(observations: np.ndarray, dones: np.ndarray, infos: list[dict]) -> np.ndarray:
    """Use the final observation in each SB3 VecEnv slot that just reset."""
    successors = observations.copy()
    for index in np.flatnonzero(dones):
        successors[index] = infos[index]["terminal_observation"]
    return successors


class ALLOReward(nn.Module):
    """ALLO temporal eigenfunctions, frozen while IRPO updates its policies."""

    def __init__(
        self,
        num_options: int,
        learning_rate: float,
        position_indices: tuple[int, ...],
        discount: float,
        pretrain_updates: int,
        goal_indices: tuple[int, ...] | None = None,
        replay: TrajectoryReplay | None = None,
    ) -> None:
        super().__init__()
        self.num_options = num_options
        self.position_indices = position_indices
        self.goal_indices = goal_indices
        self.replay = replay
        layers: list[nn.Module] = []
        dimensions = [len(position_indices), 512, 512, 512, 512, self.encoder_output_dim]
        for index, (in_dim, out_dim) in enumerate(zip(dimensions, dimensions[1:])):
            layer = nn.Linear(in_dim, out_dim)
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("leaky_relu"))
            is_output = index == len(dimensions) - 2
            nn.init.constant_(layer.bias, 0.0 if is_output else 0.01)
            layers.append(layer)
            if not is_output:
                layers.append(nn.LeakyReLU())
        self.encoder = nn.Sequential(*layers)
        self.reward_rms = _RunningVariance(num_options)
        self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=learning_rate)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lambda step: 1.0 if replay is not None else max(0.0, 1.0 - step / pretrain_updates)
        )
        self.discount = discount
        self.register_buffer("duals", torch.zeros(self.encoder_output_dim, self.encoder_output_dim))
        self.register_buffer("barrier", torch.tril(2 * torch.ones(self.encoder_output_dim, self.encoder_output_dim)))
        self.register_buffer("dual_velocities", torch.zeros(self.encoder_output_dim, self.encoder_output_dim))

    @property
    def encoder_output_dim(self) -> int:
        return max(10, self.num_options // 2 + 2)

    def pretrain_offline(
        self, env: VecEnv, timesteps: int, updates: int, batch_size: int,
    ) -> int:
        """Fit ALLO before IRPO starts and return the number of environment steps used."""
        observation = env.reset()
        steps = (timesteps + env.num_envs - 1) // env.num_envs
        observations, successors, done_flags = [], [], []
        with tqdm(range(steps), desc="ALLO sampling", unit="step", leave=False, disable=None) as progress:
            for _ in progress:
                actions = np.asarray([env.action_space.sample() for _ in range(env.num_envs)])
                following, _, dones, infos = env.step(actions)
                terminal = terminal_observations(following, dones, infos)
                observations.append(observation[:, self.position_indices])
                successors.append(terminal[:, self.position_indices])
                done_flags.append(dones.copy())
                observation = following
        replay = TrajectoryReplay(capacity=None, replacement=0, bin_width=1.0)
        replay.add([(
            np.asarray(observations, dtype=np.float32), np.asarray(successors, dtype=np.float32),
            np.asarray(done_flags, dtype=bool),
        )])
        with tqdm(range(updates), desc="ALLO pretraining", unit="update", leave=False, disable=None) as progress:
            samples = (np.random.randint(len(replay), size=batch_size) for _ in progress)
            self.fit_replay(replay, samples)
        return steps * env.num_envs

    def update_from_rollouts(self, rollouts: list[_Rollout], epochs: int, batch_size: int) -> dict[str, float]:
        batches = (
            (
                rollout.observations[:, self.position_indices].reshape(rollout.n_steps, rollout.n_envs, -1).cpu().numpy(),
                rollout.next_observations[:, self.position_indices].reshape(rollout.n_steps, rollout.n_envs, -1).cpu().numpy(),
                torch.logical_or(rollout.terminations, rollout.truncations)
                .reshape(rollout.n_steps, rollout.n_envs).cpu().numpy(),
            )
            for rollout in rollouts
        )
        replay_stats = self.replay.add(batches)
        minibatches = self.replay.epochs(epochs, batch_size)
        total = epochs * ((len(self.replay) + batch_size - 1) // batch_size)
        with tqdm(minibatches, total=total, desc="ALLO online", unit="update", leave=False, disable=None) as progress:
            fit_stats = self.fit_replay(self.replay, progress)
        return {**replay_stats, **fit_stats}

    def fit_replay(self, replay: TrajectoryReplay, minibatches: Iterable[np.ndarray]) -> dict[str, float]:
        self.train().requires_grad_(True)
        total_loss = 0.0
        updates = 0
        try:
            for anchors in minibatches:
                total_loss += self._fit_minibatch(*replay.minibatch(anchors, self.discount, self.duals.device))
                updates += 1
        finally:
            self.eval().requires_grad_(False)
        return {"allo_loss": total_loss / updates, "allo_updates": updates}

    def _fit_minibatch(self, first: Tensor, second: Tensor, independent_first: Tensor, independent_second: Tensor) -> float:
        phi_first, phi_second = self.encoder(first), self.encoder(second)
        graph_loss = (phi_first - phi_second).square().mean(dim=0).sum()
        independent_first, independent_second = self.encoder(independent_first), self.encoder(independent_second)
        identity = torch.eye(self.encoder_output_dim, device=first.device)
        error_first = torch.tril(independent_first.T @ independent_first.detach() / len(first) - identity)
        error_second = torch.tril(independent_second.T @ independent_second.detach() / len(first) - identity)
        error = 0.5 * (error_first + error_second)
        quadratic_error = error_first * error_second
        loss = graph_loss + (self.duals.detach() * error).sum() + self.barrier[0, 0].detach() * quadratic_error.sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite ALLO loss")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
        self.optimizer.step()
        self.lr_scheduler.step()
        with torch.no_grad():
            updated_duals = (self.duals + 1e-3 * error).clamp(0, 100)
            delta = updated_duals - self.duals
            velocity_norm = torch.linalg.vector_norm(self.dual_velocities)
            update_rate = 1.0 if torch.isclose(velocity_norm, velocity_norm.new_zeros(()), rtol=1e-10, atol=1e-13) else 0.1
            self.dual_velocities.add_(update_rate * (delta - self.dual_velocities))
            self.duals.copy_(torch.tril(updated_duals))
            self.barrier.add_(quadratic_error.clamp_min(0).mean()).clamp_(0, 100)
        return loss.item()

    def rewards(self, batch: _Rollout, options: list[int]) -> dict[int, Tensor]:
        with torch.no_grad():
            observations = batch.observations[:, self.position_indices]
            successors = batch.next_observations[:, self.position_indices]
            current, following = self.encoder(observations), self.encoder(successors)
            if self.goal_indices is not None:
                goal = self.encoder(batch.observations[:, self.goal_indices])[:, :self.num_options]
                current = nn.functional.normalize(current[:, :self.num_options], dim=-1, eps=1e-8)
                following = nn.functional.normalize(following[:, :self.num_options], dim=-1, eps=1e-8)
                goal = nn.functional.normalize(goal, dim=-1, eps=1e-8)
                shared = ((following - current) * goal).sum(dim=-1) / 2
                return dict.fromkeys(options, shared)
            difference = following - current
            raw = torch.stack([
                difference[:, option // 2 + 1] * (1 if option % 2 else -1)
                for option in range(self.num_options)
            ], dim=1)
            self.reward_rms.update(raw)
            normalized = raw / torch.sqrt(self.reward_rms.var + 1e-8)
        return {option: normalized[:, option] for option in options}

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.lr_scheduler.state_dict(),
            "replay": self.replay.state_dict() if self.replay is not None else None,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["scheduler"])
        if self.replay is not None:
            self.replay.load_state_dict(state["replay"])
