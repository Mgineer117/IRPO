"""Sparse navigation on fixed layouts using native MiniGrid."""

import numpy as np
from gymnasium import spaces
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Wall
from minigrid.minigrid_env import MiniGridEnv

from .maps import MAZES


class Maze(MiniGridEnv):
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))  # Left, right, up, down.

    def __init__(
        self, grid_type: str = "maze-v1", max_steps: int | None = None, render_mode: str | None = None,
    ) -> None:
        self.layout = MAZES[grid_type]
        self.start = self._cells("r")[0]
        self.goal = self._cells("g")[0]
        super().__init__(
            MissionSpace(lambda: "get to the goal"), width=len(self.layout[0]), height=len(self.layout),
            max_steps=150 if max_steps is None else max_steps, render_mode=render_mode,
        )
        self.action_space = spaces.Discrete(len(self.moves))
        self.observation_space = spaces.Dict({
            key: spaces.Box(0, np.array([self.width - 1, self.height - 1]), dtype=np.int32)
            for key in ("achieved_goal", "desired_goal")
        })

    def _cells(self, marker: int | str) -> list[tuple[int, int]]:
        return [(x, y) for y, row in enumerate(self.layout) for x, cell in enumerate(row) if cell == marker]

    def _gen_grid(self, width: int, height: int) -> None:
        self.grid = Grid(width, height)
        for x, y in self._cells(1):
            self.put_obj(Wall(), x, y)
        self.agent_pos = self.start
        self.agent_dir = 0
        self.put_obj(Goal(), *self.goal)

    def gen_obs(self) -> dict[str, np.ndarray]:
        return {
            "achieved_goal": np.array(self.agent_pos, dtype=np.int32),
            "desired_goal": np.array(self.goal, dtype=np.int32),
        }

    def step(self, action):
        dx, dy = self.moves[action]
        x, y = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        if not isinstance(self.grid.get(x, y), Wall):
            self.agent_pos = (x, y)
        self.step_count += 1
        success = self.agent_pos == self.goal
        if self.render_mode == "human":
            self.render()
        return self.gen_obs(), float(success), success, self.step_count >= self.max_steps, {}
