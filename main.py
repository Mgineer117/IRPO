"""Train IRPO and ALLO on MiniGrid and Gymnasium-Robotics tasks."""

import argparse
from contextlib import closing, nullcontext
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch import nn

from irpo import IRPO
from irpo.envs import TASKS, make_env
from irpo.visualize import plot_allo


PPO_PARAMS = {
    "policy": "MlpPolicy",
    "policy_kwargs": {"net_arch": [128, 128], "activation_fn": nn.Tanh},
    "n_steps": 512,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.001,
    "seed": 42,
    "device": "auto",
    "verbose": 1,
}


class ALLOVisualization(BaseCallback):
    def __init__(self, task: str) -> None:
        super().__init__()
        self.task = task

    def _on_training_start(self) -> None:
        provider = self.model.intrinsic_provider
        log_dir = Path(self.model.logger.dir)
        plot_allo(provider.encoder, provider.num_options, self.task, log_dir / "allo_potentials.svg")
        torch.save(provider.encoder.state_dict(), log_dir / "allo_encoder.pt")

    def _on_step(self) -> bool:
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=TASKS, required=True)
    parser.add_argument("--allo-mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--allo-discount", type=float, default=0.99)
    parser.add_argument("--allo-pretrain-timesteps", type=int, default=200_000)
    parser.add_argument("--allo-pretrain-updates", type=int, default=5_000)
    parser.add_argument("--timesteps", type=int, default=50_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument(
        "--temperature-anneal-timing", type=float, default=0.1,
        help="Fraction of total timesteps at which the temperature reaches zero",
    )
    parser.add_argument("--num-options", type=int, default=4)
    parser.add_argument("--num-subpolicy-updates", type=int, default=5)
    parser.add_argument("--subpolicy-learning-rate", type=float, default=0.01)
    parser.add_argument("--target-kl", type=float, default=0.001)
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    seed = PPO_PARAMS["seed"]

    output = args.output or Path("runs") / args.env / args.allo_mode / str(seed)
    output.mkdir(parents=True, exist_ok=True)

    env_kwargs = {"task": args.env}
    with (
        (
            closing(make_vec_env(
                make_env, seed=seed,
                env_kwargs={"task": args.env, "reset_horizon": args.allo_pretrain_timesteps},
            )) if args.allo_mode == "offline" else nullcontext(None)
        ) as allo_env,
        closing(make_vec_env(make_env, n_envs=args.n_envs, seed=seed, env_kwargs=env_kwargs)) as train_env,
        closing(make_vec_env(
            make_env, n_envs=args.n_envs * args.num_options, seed=seed + 1,
            env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv,
        )) as option_env,
        closing(make_vec_env(make_env, n_envs=32, seed=seed + 2, env_kwargs=env_kwargs)) as eval_env,
    ):
        model = IRPO(
            env=train_env,
            allo_env=allo_env,
            option_env=option_env,
            eval_env=eval_env,
            allo_mode=args.allo_mode,
            allo_discount=args.allo_discount,
            allo_pretrain_timesteps=args.allo_pretrain_timesteps,
            allo_pretrain_updates=args.allo_pretrain_updates,
            num_options=args.num_options,
            num_subpolicy_updates=args.num_subpolicy_updates,
            subpolicy_learning_rate=args.subpolicy_learning_rate,
            target_kl=args.target_kl,
            temperature_anneal_timing=args.temperature_anneal_timing,
            tensorboard_log=str(output / "tensorboard"),
            **PPO_PARAMS,
        )
        visualization = ALLOVisualization(args.env) if args.allo_mode == "offline" and args.env != "fetchreach" else None
        model.learn(args.timesteps, callback=visualization)
        model.save(output / "irpo")
        print(f"Saved {output / 'irpo.zip'} after {model.num_timesteps:,} IRPO transitions")


if __name__ == "__main__":
    main()
