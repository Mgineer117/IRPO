"""Maps of the ALLO potential that produces intrinsic rewards."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .envs.maps import ANTMAZE_MAPS, MAZES, POINTMAZE_MAPS


def plot_allo(encoder: nn.Module, num_options: int, task: str, path: Path) -> None:
    """Plot signed ALLO potentials; intrinsic reward follows their transition difference."""
    layout = MAZES.get(task) or POINTMAZE_MAPS.get(task) or ANTMAZE_MAPS[task]
    layout = np.asarray(layout, dtype=object)
    height, width = len(layout), len(layout[0])
    resolution = 80 if task not in MAZES else max(height, width)
    row, col = np.indices((resolution, resolution))
    map_row = np.minimum(row * height // resolution, height - 1)
    map_col = np.minimum(col * width // resolution, width - 1)
    walls = layout[map_row, map_col] == 1
    scale = 4.0 if task in ANTMAZE_MAPS else 1.0
    if task in MAZES:
        positions = np.stack((map_col, map_row), axis=-1)
    else:
        x = ((col + 0.5) * width / resolution - width / 2) * scale
        y = (height / 2 - (row + 0.5) * height / resolution) * scale
        positions = np.stack((x, y), axis=-1)
    device = next(encoder.parameters()).device
    with torch.no_grad():
        features = encoder(torch.as_tensor(positions.reshape(-1, 2), dtype=torch.float32, device=device))
    features = features.cpu().numpy().reshape(resolution, resolution, -1)
    figure, panels = plt.subplots(1, num_options, figsize=(4 * num_options, 4), squeeze=False)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#555555")
    for option, ax in enumerate(panels[0]):
        potential = features[:, :, option // 2 + 1] * (1 if option % 2 else -1)
        potential = np.ma.masked_where(walls, potential)
        limit = max(float(np.max(np.abs(potential))), 1e-8)
        image = ax.imshow(potential, cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest")
        for marker, color in (("r", "lime"), ("g", "gold")):
            cells = np.argwhere(layout == marker)
            for y, x in cells:
                ax.scatter((x + 0.5) * resolution / width - 0.5,
                           (y + 0.5) * resolution / height - 0.5,
                           c=color, edgecolors="black", s=80, marker="o" if marker == "r" else "*")
        ax.set_title(f"Option {option + 1}")
        ax.set_xticks([])
        ax.set_yticks([])
        figure.colorbar(image, ax=ax, shrink=0.75)
    figure.suptitle("ALLO potential (intrinsic reward follows its change)")
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
