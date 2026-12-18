"""Intrinsic Reward Policy Optimization for Stable-Baselines3."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from gymnasium import spaces
from torch import Tensor, nn
from torch.func import functional_call

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from .allo import ALLOReward, terminal_observations
from .intrinsic import _ValueNetwork, _gae
from .replay import TrajectoryReplay


@dataclass
class _Rollout:
    """Time-major rollout flattened across vector environments."""

    observations: Tensor
    next_observations: Tensor
    actions: Tensor
    rewards: Tensor
    terminations: Tensor
    truncations: Tensor
    n_steps: int
    n_envs: int

class _PolicyAction(nn.Module):
    def __init__(self, policy: ActorCriticPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.policy(observations)


class _PolicyEvaluation(nn.Module):
    def __init__(self, policy: ActorCriticPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observations: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        return self.policy.evaluate_actions(observations, actions)


class _PolicyDistribution(nn.Module):
    def __init__(self, policy: ActorCriticPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observations: Tensor) -> torch.distributions.Distribution:
        return self.policy.get_distribution(observations).distribution


class _OptionCriticBank(nn.Module):
    """Per-option intrinsic and extrinsic critics."""

    def __init__(
        self, observation_space: spaces.Box, num_options: int, learning_rate: float,
        gamma: float, gae_lambda: float,
    ) -> None:
        super().__init__()
        self.intrinsic = nn.ModuleList(_ValueNetwork(observation_space) for _ in range(num_options))
        self.extrinsic = nn.ModuleList(_ValueNetwork(observation_space) for _ in range(num_options))
        self.intrinsic_optimizers = [torch.optim.Adam(critic.parameters(), lr=learning_rate) for critic in self.intrinsic]
        self.extrinsic_optimizers = [torch.optim.Adam(critic.parameters(), lr=learning_rate) for critic in self.extrinsic]
        self.gamma, self.gae_lambda = gamma, gae_lambda

    def targets(self, batch: _Rollout, option: int, rewards: Tensor, intrinsic: bool) -> tuple[Tensor, Tensor]:
        critic = (self.intrinsic if intrinsic else self.extrinsic)[option]
        with torch.no_grad():
            advantages, returns = _gae(
                rewards, batch.terminations, batch.truncations, critic(batch.observations).flatten(),
                critic(batch.next_observations).flatten(),
                1.0 if intrinsic else self.gamma, self.gae_lambda, batch.n_steps, batch.n_envs,
            )
        return advantages, returns

    def update(self, batch: _Rollout, option: int, intrinsic: bool, returns: Tensor) -> float:
        critics = self.intrinsic if intrinsic else self.extrinsic
        optimizers = self.intrinsic_optimizers if intrinsic else self.extrinsic_optimizers
        critic = critics[option]
        losses: list[float] = []
        # Fit each critic on the full rollout for 10 passes.
        for _ in range(10):
            loss = nn.functional.mse_loss(critic(batch.observations).flatten(), returns)
            optimizers[option].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            optimizers[option].step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "intrinsic_optimizers": [optimizer.state_dict() for optimizer in self.intrinsic_optimizers],
            "extrinsic_optimizers": [optimizer.state_dict() for optimizer in self.extrinsic_optimizers],
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        for optimizer, value in zip(self.intrinsic_optimizers, state["intrinsic_optimizers"]):
            optimizer.load_state_dict(value)
        for optimizer, value in zip(self.extrinsic_optimizers, state["extrinsic_optimizers"]):
            optimizer.load_state_dict(value)


class IRPO(OnPolicyAlgorithm):
    """IRPO with differentiable subpolicy updates and a TRPO meta update.

    Each training iteration interleaves VecEnv rollouts and optimization.
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": ActorCriticPolicy,
    }

    def __init__(
        self,
        policy: str | type[ActorCriticPolicy],
        env: GymEnv | str | None,
        n_steps: int = 2048,
        gamma: float = 0.99,
        gae_lambda: float = 0.98,
        ent_coef: float = 0.0,
        # Subpolicy hyperparameters.
        num_options: int = 1,
        subpolicy_learning_rate: float = 1e-3,
        num_subpolicy_updates: int = 5,
        # ALLO hyperparameters.
        allo_pretrain_timesteps: int = 200_000,
        allo_pretrain_updates: int = 10_000,
        allo_mode: Literal["offline", "online"] = "offline",
        allo_position_indices: tuple[int, ...] | None = None,
        allo_goal_indices: tuple[int, ...] | None = None,
        allo_discount: float = 0.99,
        # Meta-policy hyperparameters.
        temperature_anneal_timing: float = 0.5,
        target_kl: float = 1e-4,
        # Logging and device.
        option_env: VecEnv | None = None,
        allo_env: VecEnv | None = None,
        eval_env: VecEnv | None = None,
        tensorboard_log: str | None = None,
        policy_kwargs: dict[str, Any] | None = None,
        verbose: int = 0,
        seed: int | None = None,
        device: torch.device | str = "auto",
        _init_setup_model: bool = True,
    ) -> None:
        super().__init__(
            policy,
            env,
            # SB3 creates a policy optimizer, but IRPO updates the meta-policy with TRPO.
            learning_rate=0.0,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=0.0,
            max_grad_norm=0.0,
            use_sde=False,
            sde_sample_freq=-1,
            stats_window_size=100,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=False,
            supported_action_spaces=(spaces.Box, spaces.Discrete),
        )
        self.num_options = num_options
        self.num_subpolicy_updates = num_subpolicy_updates
        self.subpolicy_learning_rate = subpolicy_learning_rate
        self.allo_pretrain_timesteps = allo_pretrain_timesteps
        self.allo_pretrain_updates = allo_pretrain_updates
        self.allo_mode = allo_mode
        self.allo_position_indices = allo_position_indices
        self.allo_goal_indices = allo_goal_indices
        self.allo_discount = allo_discount
        self.allo_batch_size = 256
        self.allo_pretrained = False
        self._allo_pretraining_steps = 0
        self.temperature_anneal_timing = temperature_anneal_timing
        self.performance_gains = torch.zeros(num_options, device=self.device)
        self.target_kl = target_kl
        self.option_env = option_env
        self.allo_env = allo_env
        self._option_last_obs: np.ndarray | None = None
        self.evaluation_policy: ActorCriticPolicy
        self.eval_env = eval_env

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.allo_position_indices is None:
            self.allo_position_indices = self.env.get_attr("allo_position_indices")[0]
        if self.env is not None and self.allo_goal_indices is None and self.env.has_attr("allo_goal_indices"):
            self.allo_goal_indices = self.env.get_attr("allo_goal_indices")[0]

        replay = None
        if self.allo_mode == "online":
            replay = TrajectoryReplay(200_000, 10_000, bin_width=0.05)

        self.intrinsic_provider = ALLOReward(
            self.num_options, 1e-4,
            discount=self.allo_discount,
            pretrain_updates=self.allo_pretrain_updates, position_indices=self.allo_position_indices,
            goal_indices=self.allo_goal_indices, replay=replay,
        ).to(self.device)

        self.option_critics = _OptionCriticBank(
            self.observation_space, self.num_options, 1e-3, self.gamma, self.gae_lambda,
        ).to(self.device)

        self._action_module = _PolicyAction(self.policy)
        self._evaluation_module = _PolicyEvaluation(self.policy)
        self._distribution_module = _PolicyDistribution(self.policy)
        self.intrinsic_provider.eval().requires_grad_(False)
        self.evaluation_policy = deepcopy(self.policy)

    def _collect_rollouts(
        self, env: VecEnv, parameters: list[dict[str, Tensor]], callback: BaseCallback,
    ) -> list[_Rollout] | None:
        meta_rollout = env is self.env
        observation = self._last_obs if meta_rollout else self._option_last_obs
        if observation is None:
            observation = env.reset()
        observations, next_observations, rollout_actions = [], [], []
        rollout_rewards, terminations, truncations = [], [], []

        for _ in range(self.n_steps):
            with torch.no_grad():
                sampled = []
                for option, params in enumerate(parameters):
                    slots = slice(option * self.n_envs, (option + 1) * self.n_envs)
                    tensor = obs_as_tensor(observation[slots], self.device)
                    actions, _, _ = functional_call(self._action_module, params, (tensor,))
                    sampled.append(actions.cpu().numpy())
                actions = np.concatenate(sampled)
            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self._update_info_buffer(infos, dones)
            truncated = dones & np.asarray([info.get("TimeLimit.truncated", False) for info in infos], dtype=bool)
            observations.append(observation.copy())
            next_observations.append(terminal_observations(new_obs, dones, infos))
            rollout_actions.append(actions.copy())
            rollout_rewards.append(rewards.astype(np.float32))
            terminations.append((dones & ~truncated).astype(np.float32))
            truncations.append(truncated.astype(np.float32))
            observation = new_obs
            if meta_rollout:
                self._last_obs = new_obs
                self._last_episode_starts = dones
            else:
                self._option_last_obs = new_obs
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return None

        def flatten(values: list[np.ndarray], option: int) -> Tensor:
            slots = slice(option * self.n_envs, (option + 1) * self.n_envs)
            return torch.as_tensor(np.asarray(values)[:, slots], device=self.device).flatten(0, 1)

        rollouts = []
        for option in range(len(parameters)):
            rollouts.append(_Rollout(
                observations=flatten(observations, option),
                next_observations=flatten(next_observations, option),
                actions=flatten(rollout_actions, option),
                rewards=flatten(rollout_rewards, option),
                terminations=flatten(terminations, option),
                truncations=flatten(truncations, option),
                n_steps=self.n_steps,
                n_envs=self.n_envs,
            ))
        return rollouts

    def _policy_loss(self, params: dict[str, Tensor], batch: _Rollout, advantages: Tensor) -> Tensor:
        actions = batch.actions
        if isinstance(self.action_space, spaces.Discrete):
            actions = actions.long().flatten()
        _, log_prob, entropy = functional_call(self._evaluation_module, params, (batch.observations, actions))
        loss = -(log_prob * advantages).mean()
        if entropy is not None:
            loss -= self.ent_coef * entropy.mean()
        return loss

    def _adapt(self, params: dict[str, Tensor], batch: _Rollout, advantages: Tensor) -> dict[str, Tensor]:
        loss = self._policy_loss(params, batch, advantages)
        gradients = torch.autograd.grad(loss, tuple(params.values()), create_graph=True, allow_unused=True)
        return {
            name: value - self.subpolicy_learning_rate * (gradient if gradient is not None else torch.zeros_like(value))
            for (name, value), gradient in zip(params.items(), gradients)
        }

    def predict(self, observation: np.ndarray, state: tuple[np.ndarray, ...] | None = None, episode_start: np.ndarray | None = None, deterministic: bool = False):
        return self.evaluation_policy.predict(observation, state, episode_start, deterministic)

    @staticmethod
    def _flat(tensors: tuple[Tensor, ...]) -> Tensor:
        return torch.cat([tensor.reshape(-1) for tensor in tensors])

    def _meta_update(self, loss: Tensor, observations: Tensor, old_params: dict[str, Tensor]) -> tuple[float, float]:
        """Use the full rollouts for the outer gradient and the TRPO KL."""
        damping, cg_steps, backtrack_iters, backtrack_coeff = 0.1, 5, 10, 0.7
        parameters = tuple(self.policy.parameters())
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        gradient = self._flat(tuple(value if value is not None else torch.zeros_like(parameter) for parameter, value in zip(parameters, gradients))).detach()
        gradient_norm = gradient.norm().item()
        if not torch.isfinite(gradient).all() or gradient_norm == 0:
            return gradient_norm, float("nan")
        frozen_old_params = {name: value.detach().clone() for name, value in old_params.items()}
        with torch.no_grad():
            old_distribution = functional_call(self._distribution_module, frozen_old_params, (observations,))

        def kl() -> Tensor:
            new_distribution = self.policy.get_distribution(observations).distribution
            return torch.distributions.kl_divergence(old_distribution, new_distribution).mean()

        def fisher_vector_product(vector: Tensor) -> Tensor:
            first = torch.autograd.grad(kl(), parameters, create_graph=True, allow_unused=True)
            flat_first = self._flat(tuple(value if value is not None else torch.zeros_like(parameter) for parameter, value in zip(parameters, first)))
            second = torch.autograd.grad((flat_first * vector).sum(), parameters, allow_unused=True)
            return self._flat(tuple(value if value is not None else torch.zeros_like(parameter) for parameter, value in zip(parameters, second))).detach() + damping * vector

        solution, residual, direction = torch.zeros_like(gradient), gradient.clone(), gradient.clone()
        residual_norm = torch.dot(residual, residual)
        for _ in range(cg_steps):
            curvature_direction = fisher_vector_product(direction)
            denominator = torch.dot(direction, curvature_direction)
            if not torch.isfinite(denominator) or denominator.abs() < 1e-12:
                break
            alpha = residual_norm / denominator
            solution += alpha * direction
            residual -= alpha * curvature_direction
            next_residual_norm = torch.dot(residual, residual)
            if not torch.isfinite(next_residual_norm) or next_residual_norm < 1e-10:
                break
            direction = residual + next_residual_norm / (residual_norm + 1e-8) * direction
            residual_norm = next_residual_norm
        curvature = 0.5 * torch.dot(solution, fisher_vector_product(solution))
        if not torch.isfinite(curvature) or curvature <= 1e-12:
            return gradient_norm, float("nan")
        full_step = solution / torch.sqrt(curvature / self.target_kl)
        original = self._flat(tuple(parameter.detach() for parameter in parameters))

        def set_parameters(flat: Tensor) -> None:
            offset = 0
            with torch.no_grad():
                for parameter in parameters:
                    size = parameter.numel()
                    parameter.copy_(flat[offset: offset + size].reshape_as(parameter))
                    offset += size

        success, kl_value = False, float("nan")
        for backtrack in range(backtrack_iters):
            set_parameters(original - backtrack_coeff**backtrack * full_step)
            kl_value = kl().item()
            if np.isfinite(kl_value) and kl_value <= self.target_kl:
                success = True
                break
        if not success:
            set_parameters(original)
        return gradient_norm, kl_value

    def train(self, callback: BaseCallback) -> bool:
        """Run an outer iteration, returning False when the callback stops collection."""

        # Collect a meta-rollout with the current meta-policy parameters.
        meta_params = {f"policy.{name}": parameter for name, parameter in self.policy.named_parameters()}
        meta_rollouts = self._collect_rollouts(self.env, [meta_params], callback)
        if meta_rollouts is None:
            return False
        meta_rollout = meta_rollouts[0]

        provider = self.intrinsic_provider
        initial_rewards = provider.rewards(meta_rollout, list(range(self.num_options)))
        subpolicies = [meta_params] * self.num_options
        option_rollouts = [meta_rollout] * self.num_options
        option_losses, scores = [], []
        intrinsic_critic_losses, extrinsic_critic_losses = [], []

        for update in range(self.num_subpolicy_updates):
            for option, rollout in enumerate(option_rollouts):
                rewards = initial_rewards[option] if update == 0 else provider.rewards(rollout, [option])[option]
                advantages, returns = self.option_critics.targets(rollout, option, rewards, intrinsic=True)
                loss = self.option_critics.update(rollout, option, intrinsic=True, returns=returns)
                intrinsic_critic_losses.append(loss)
                subpolicies[option] = self._adapt(subpolicies[option], rollout, self._normalize_advantages(advantages))
            if update < self.num_subpolicy_updates - 1:
                option_rollouts = self._collect_rollouts(self.option_env, subpolicies, callback)
                if option_rollouts is None:
                    return False

        # Score all fully adapted subpolicies on fresh extrinsic rollouts.
        option_rollouts = self._collect_rollouts(self.option_env, subpolicies, callback)
        if option_rollouts is None:
            return False

        for option, rollout in enumerate(option_rollouts):
            advantages, returns = self.option_critics.targets(rollout, option, rollout.rewards, intrinsic=False)
            loss = self.option_critics.update(rollout, option, intrinsic=False, returns=returns)
            extrinsic_critic_losses.append(loss)
            option_losses.append(self._policy_loss(subpolicies[option], rollout, self._normalize_advantages(advantages)))
            rewards = rollout.rewards.reshape(rollout.n_steps, rollout.n_envs)
            discount = torch.pow(torch.tensor(self.gamma, device=self.device), torch.arange(rollout.n_steps, device=self.device))
            scores.append((rewards * discount[:, None]).sum(dim=0).mean())

        scores = torch.stack(scores)
        ema_beta = 0.9995
        self.performance_gains.mul_(ema_beta).add_(scores, alpha=1.0 - ema_beta)
        anneal_timesteps = self._total_timesteps * self.temperature_anneal_timing
        temperature = max(0.0, 1.0 - self.num_timesteps / anneal_timesteps) if anneal_timesteps else 0.0
        selected_option = self.performance_gains.argmax().item()
        if temperature > 0.0:
            weights = torch.softmax((self.performance_gains - self.performance_gains[selected_option]) / temperature, dim=0)
        else:
            best = self.performance_gains == self.performance_gains[selected_option]
            weights = best / best.sum()
        with torch.no_grad():
            for name, parameter in self.evaluation_policy.named_parameters():
                parameter.copy_(subpolicies[selected_option][f"policy.{name}"].detach())
        meta_loss = torch.sum(torch.stack(option_losses) * weights)
        gradient_norm, kl = self._meta_update(meta_loss, meta_rollout.observations, meta_params)
        self._n_updates += 1

        if provider.replay is not None:
            # Reuse the final-subpolicy rollouts collected for extrinsic scoring.
            for name, value in provider.update_from_rollouts(
                option_rollouts, epochs=10, batch_size=self.allo_batch_size,
            ).items():
                self.logger.record(f"allo/{name}", value)

        self.logger.record("train/meta_loss", meta_loss.item())
        self.logger.record("train/meta_gradient_norm", gradient_norm)
        self.logger.record("train/meta-policy kl", kl)
        self.logger.record("train/intrinsic_critic_loss", np.mean(intrinsic_critic_losses))
        self.logger.record("train/extrinsic_critic_loss", np.mean(extrinsic_critic_losses))
        self.logger.record("train/option_return", scores[selected_option].item())
        self.logger.record("train/option_ema_return", self.performance_gains[selected_option].item())
        self.logger.record("train/selected_option", selected_option)
        self.logger.record("train/temperature", temperature)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if self._allo_pretraining_steps:
            self.logger.record("train/allo_pretraining_timesteps", self._allo_pretraining_steps)
        return True

    @staticmethod
    def _normalize_advantages(advantages: Tensor) -> Tensor:
        return (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 10,
        tb_log_name: str = "IRPO",
        progress_bar: bool = False,
    ) -> IRPO:
        self._option_last_obs = None
        provider = self.intrinsic_provider
        pretraining_steps = 0
        if self.allo_mode == "offline" and not self.allo_pretrained:
            pretraining_steps = provider.pretrain_offline(
                self.allo_env, self.allo_pretrain_timesteps, self.allo_pretrain_updates,
                self.allo_batch_size,
            )
            self._allo_pretraining_steps = pretraining_steps
            self._last_obs = None
            self.allo_pretrained = True

        total_timesteps, callback = self._setup_learn(
            total_timesteps, callback, True, tb_log_name, progress_bar,
        )
        self.num_timesteps += pretraining_steps
        callback.on_training_start(locals(), globals())
        iteration = 0
        while self.num_timesteps < total_timesteps:
            callback.on_rollout_start()
            continue_training = self.train(callback)
            callback.on_rollout_end()
            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)
            if log_interval and iteration % log_interval == 0:
                rewards, lengths = evaluate_policy(
                    self, self.eval_env, n_eval_episodes=32, return_episode_rewards=True,
                )
                self.logger.record("eval/mean_reward", np.mean(rewards))
                self.logger.record("eval/mean_ep_length", np.mean(lengths))
                self.dump_logs(iteration)

        callback.on_training_end()
        return self

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        return ["policy", "intrinsic_provider", "option_critics", "evaluation_policy"], ["performance_gains"]

    def _excluded_save_params(self) -> list[str]:
        return [
            *super()._excluded_save_params(), "eval_env", "option_env", "allo_env", "_option_last_obs",
            "_action_module", "_evaluation_module", "_distribution_module",
        ]
