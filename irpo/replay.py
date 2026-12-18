"""Spatially balanced ALLO replay with intact rollout trajectories."""

from collections.abc import Iterable, Iterator

import numpy as np
import torch
from torch import Tensor


class TrajectoryReplay:
    def __init__(self, capacity: int | None, replacement: int, bin_width: float) -> None:
        self.capacity = capacity
        self.replacement = replacement
        self.bin_width = bin_width
        self.states = np.empty((0, 0), dtype=np.float32)
        self.trajectory = np.empty(0, dtype=np.int64)
        self.time = np.empty(0, dtype=np.int64)
        self.context: dict[int, np.ndarray] = {}
        self.next_trajectory = 0

    def __len__(self) -> int:
        return len(self.trajectory)

    def _bins(self, states: np.ndarray) -> np.ndarray:
        return np.floor(states / self.bin_width + 1e-7).astype(np.int64)

    def _fair_order(self, states: np.ndarray) -> np.ndarray:
        # Random tie breaking within each round of one candidate per occupied bin.
        _, labels = np.unique(self._bins(states), axis=0, return_inverse=True)
        order = np.lexsort((np.random.random(len(labels)), labels))
        starts = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1]
        ranks = np.arange(len(labels)) - np.repeat(starts, np.diff(np.r_[starts, len(labels)]))
        return order[np.lexsort((np.random.random(len(labels)), ranks))]

    def add(self, batches: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, int]:
        """Add positions, successor positions and done flags in time-by-worker order."""
        states, trajectory_ids, times = [], [], []
        context = self.context.copy()
        next_id = self.next_trajectory
        for positions, successors, dones in batches:
            for worker in range(positions.shape[1]):
                begin = 0
                ends = np.flatnonzero(dones[:, worker]).tolist()
                if not ends or ends[-1] != len(positions) - 1:
                    ends.append(len(positions) - 1)
                for last in ends:
                    segment = positions[begin:last + 1, worker]
                    following = successors[begin:last + 1, worker]
                    context[next_id] = np.concatenate((segment, following[-1:]))
                    states.append(segment)
                    trajectory_ids.append(np.full(len(segment), next_id, dtype=np.int64))
                    times.append(np.arange(len(segment)))
                    next_id += 1
                    begin = last + 1

        incoming = np.concatenate(states)
        ids = np.concatenate(trajectory_ids)
        times = np.concatenate(times)
        count, previous = len(incoming), len(self)
        if self.capacity is not None and previous:
            occupied = len(np.unique(self._bins(self.states), axis=0))
            if self.capacity - previous < occupied:
                take = self._fair_order(incoming)[:self.replacement]
                incoming, ids, times = incoming[take], ids[take], times[take]
        if previous:
            incoming = np.concatenate((self.states, incoming))
            ids = np.concatenate((self.trajectory, ids))
            times = np.concatenate((self.time, times))
        if self.capacity is not None:
            _, counts = np.unique(self._bins(incoming), axis=0, return_counts=True)
            if len(counts) > self.capacity:
                raise ValueError("ALLO replay capacity is smaller than the number of occupied bins")
            quota = min(counts.min(), self.capacity // len(counts))
            keep = self._fair_order(incoming)[:quota * len(counts)]
        else:
            keep = np.arange(len(incoming))
        self.states, self.trajectory, self.time = incoming[keep], ids[keep], times[keep]
        self.next_trajectory = next_id
        self.context = {index: context[index] for index in set(self.trajectory.tolist())}
        self._index_trajectories()
        return {
            "incoming": count,
            "inserted": int(np.count_nonzero(keep >= previous)),
            "size": len(self),
        }

    def _index_trajectories(self) -> None:
        self.starts = np.empty(len(self), dtype=np.int64)
        self.ranges = np.empty(len(self), dtype=np.int64)
        pieces, offset = [], 0
        order = np.argsort(self.trajectory, kind="stable")
        for slots in np.split(order, np.flatnonzero(np.diff(self.trajectory[order])) + 1):
            path = self.context[int(self.trajectory[slots[0]])]
            self.starts[slots] = offset + self.time[slots]
            self.ranges[slots] = len(path) - 1 - self.time[slots]
            pieces.append(path)
            offset += len(path)
        self.positions = np.concatenate(pieces)

    def minibatch(
        self, anchors: np.ndarray, discount: float, device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ranges = torch.from_numpy(self.ranges[anchors])
        uniform = torch.rand(len(anchors))
        if discount == 0:
            distances = torch.ones_like(ranges)
        elif discount == 1:
            distances = (uniform * ranges).long() + 1
        else:
            distances = (torch.log1p(-(1 - discount**ranges) * uniform) / np.log(discount)).long() + 1
        starts = self.starts[anchors]
        ends = starts + np.minimum(distances.numpy(), ranges.numpy())
        independent = np.random.randint(len(self), size=(2, len(anchors)))
        first = torch.as_tensor(self.positions[starts], device=device)
        second = torch.as_tensor(self.positions[ends], device=device)
        first_independent, second_independent = torch.as_tensor(self.states[independent], device=device)
        return first, second, first_independent, second_independent

    def epochs(self, epochs: int, batch_size: int) -> Iterator[np.ndarray]:
        for _ in range(epochs):
            order = np.random.permutation(len(self))
            for start in range(0, len(self), batch_size):
                yield order[start:start + batch_size]

    def state_dict(self) -> dict:
        return {
            "states": torch.from_numpy(self.states),
            "trajectory": torch.from_numpy(self.trajectory),
            "time": torch.from_numpy(self.time),
            "next_trajectory": self.next_trajectory,
            "context": {index: torch.from_numpy(path) for index, path in self.context.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.states = state["states"].detach().cpu().numpy()
        self.trajectory = state["trajectory"].detach().cpu().numpy()
        self.time = state["time"].detach().cpu().numpy()
        self.next_trajectory = state["next_trajectory"]
        self.context = {index: path.detach().cpu().numpy() for index, path in state["context"].items()}
        if len(self):
            self._index_trajectories()
