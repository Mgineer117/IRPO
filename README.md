# Solving Sparse-Reward Environments using Meta-Gradients

**ICLR 2027** · [arXiv](https://arxiv.org/abs/2601.21391) · [OpenReview](https://openreview.net/forum?id=NZf75JAUME)

Prior methods have developed intrinsic rewards to guide exploration, but these rewards change the performance objective.
This change can be significant when intrinsic rewards overpower the environment's sparse success signals.
We tackle this issue by proposing intrinsic reward policy optimization (IRPO), which uses intrinsic rewards for exploration while preserving the performance objective.
Specifically, we update a shared meta-policy so that intrinsic-reward updates from the meta-policy lead toward the optimum of the original performance objective.

> [!NOTE]
> **TL;DR:** We propose an algorithm that uses intrinsic rewards for exploration without changing the performance objective.

We illustrate how IRPO and existing policy gradient (PG) methods differ in optimizing the same objective.
See how the **green diamonds** (evaluation policies) move across the landscape.

![IRPO reaches the highest peak, intrinsic reward-augmented PG stops on its slope, and policy gradient converges to a lower peak.](assets/irpo-comparison.gif)

## Install

Create a Python 3.12 Conda environment and install the requirements:

```sh
conda create -n irpo python=3.12 -y
conda activate irpo
python -m pip install -r requirements.txt
```

## Train

```sh
python main.py --env maze-v1 --allo-mode offline
python main.py --env pointmaze-v1 --allo-mode offline
python main.py --env antmaze-v1 --allo-mode online
python main.py --env fetchreach --allo-mode online
```

| CLI option | Meaning (default) |
| --- | --- |
| `--allo-mode` | `offline` pretrains and freezes ALLO; `online` trains it from policy rollouts (`offline`). |
| `--allo-pretrain-timesteps` | Random-walk samples for offline ALLO (200,000). |
| `--allo-pretrain-updates` | Offline ALLO optimizer steps (5,000). |
| `--allo-discount` | Temporal discount used to sample ALLO state pairs (0.99). |
| `--num-options` | Number of intrinsic-reward options (4). |
| `--num-subpolicy-updates` | Adaptation steps per option in each IRPO update (5). |
| `--subpolicy-learning-rate` | Step size for subpolicy adaptation (0.01). |
| `--target-kl` | KL limit for the TRPO meta-policy update (0.001). |
| `--temperature-anneal-timing` | Fraction of total timesteps when the temperature for weighting option losses reaches zero (0.1). |

## Citation

[Solving Sparse-Reward Environments using Meta-Gradients](https://openreview.net/forum?id=NZf75JAUME), Minjae Cho and Huy Trong Tran. Accepted at ICLR 2027.

```bibtex
@inproceedings{cho2027solving,
  title         = {Solving Sparse-Reward Environments using Meta-Gradients},
  author        = {Cho, Minjae and Tran, Huy Trong},
  booktitle     = {The Fifteenth International Conference on Learning Representations},
  year          = {2027},
  url           = {https://openreview.net/forum?id=NZf75JAUME}
}
```

