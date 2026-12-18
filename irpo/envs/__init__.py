"""Register MiniGrid mazes and build the shared SB3 environments."""

from contextlib import redirect_stderr
from io import StringIO

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .grid import Maze
from .maps import ANTMAZE_MAPS, MAZES, POINTMAZE_MAPS

TASKS = (*MAZES, *POINTMAZE_MAPS, *ANTMAZE_MAPS, "fetchreach")

for env_id in MAZES:
    gym.register(
        id=env_id, entry_point="irpo.envs.grid:Maze", kwargs={"grid_type": env_id},
    )


class GoalObservation(gym.ObservationWrapper):
    """Flatten goal observations in state, achieved goal, desired goal order."""

    def __init__(self, env: gym.Env, *, goal_conditioned_allo: bool = False) -> None:
        super().__init__(env)
        source = env.observation_space
        self.keys = tuple(key for key in ("observation", "achieved_goal", "desired_goal") if key in source.spaces)
        low = np.concatenate([source[key].low for key in self.keys])
        high = np.concatenate([source[key].high for key in self.keys])
        self.observation_space = spaces.Box(low.astype(np.float32), high.astype(np.float32))
        position_start = source["observation"].shape[0] if "observation" in source.spaces else 0
        goal_start = position_start + source["achieved_goal"].shape[0]
        self.allo_position_indices = tuple(range(position_start, goal_start))
        self.allo_goal_indices = (
            tuple(range(goal_start, goal_start + source["desired_goal"].shape[0])) if goal_conditioned_allo else None
        )

    def observation(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([observation[key] for key in self.keys]).astype(np.float32)


class FetchSuccessReward(gym.Wrapper):
    """Shift the native sparse reward to 0/1 and end episodes on success."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        success = bool(info["is_success"])
        return observation, float(reward) + 1.0, terminated or success, truncated, info


def make_env(task: str, reset_horizon: int | None = None) -> gym.Env:
    """Make one environment for either IRPO or an SB3 baseline."""
    if task in MAZES:
        return GoalObservation(Maze(grid_type=task, max_steps=reset_horizon))
    with redirect_stderr(StringIO()):
        import gymnasium_robotics  # Register its Gymnasium environments.

    if task in POINTMAZE_MAPS:
        env = gym.make(
            "PointMaze_UMaze-v3", maze_map=POINTMAZE_MAPS[task], reward_type="sparse",
            continuing_task=False, max_episode_steps=reset_horizon or 500,
        )
    elif task in ANTMAZE_MAPS:
        env = gym.make(
            "AntMaze_UMaze-v5", maze_map=ANTMAZE_MAPS[task], reward_type="sparse",
            continuing_task=False, max_episode_steps=reset_horizon or 1000,
        )
    elif task == "fetchreach":
        env = gym.make("FetchReach-v4", reward_type="sparse", max_episode_steps=reset_horizon or 50)
        env = FetchSuccessReward(env)
    else:
        raise ValueError(f"Unknown task {task!r}")
    return GoalObservation(env, goal_conditioned_allo=task == "fetchreach")
