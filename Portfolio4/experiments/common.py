"""Shared helpers for the Portfolio 4 experiments (models, data, metrics)."""
import random

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

FASHION_MEAN, FASHION_STD = (0.2860,), (0.3530,)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch so a run can be reproduced exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_fashion_mnist(batch_size: int, root: str = "data", num_workers: int = 2):
    """Train and test loaders with the book's normalization (train stats)."""
    # ToTensor scales pixels to [0, 1]; Normalize then uses the train-set
    # mean/std so train and test go through the same transform
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(FASHION_MEAN, FASHION_STD),
        ]
    )
    train = datasets.FashionMNIST(root, train=True, download=True, transform=tfm)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tfm)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    # the test batch size only affects eval speed, not the results
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


class MLP(nn.Module):
    """Two hidden layers, like the book's Fashion-MNIST classifier (chapter 10)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 300),
            nn.ReLU(),
            nn.Linear(300, 100),
            nn.ReLU(),
            nn.Linear(100, 10),
        )

    def forward(self, x):
        return self.net(x)


def build_optimizer(name: str, params, lr: float, weight_decay: float, eps: float = 1e-8) -> Optimizer:
    """AdamW or one of the cautious variants, by name used in the run configs."""
    if name == "adamw":
        # the stock PyTorch AdamW is the baseline everywhere
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=eps, weight_decay=weight_decay)
    if name == "c-adamw":
        from coptim import CAdamW

        # foreach=False uses the classic per-parameter loop from c_adamw.py,
        # which is the paper's Algorithm 2 without the distributed machinery.
        return CAdamW(
            params,
            lr=lr,
            betas=(0.9, 0.999),
            eps=eps,
            weight_decay=weight_decay,
            foreach=False,
            no_deprecation_warning=True,
        )
    if name == "c-adamw-maskonly":
        # cautious mask with alpha = 1, no rescale
        from cautious_variants import CautiousAdamWVariant

        return CautiousAdamWVariant(
            params, lr=lr, betas=(0.9, 0.999), eps=eps,
            weight_decay=weight_decay, rescale="none",
        )
    if name == "c-adamw-alg2":
        # paper Algorithm 2 rescale: alpha = d / (nnz(mask) + 1)
        from cautious_variants import CautiousAdamWVariant

        return CautiousAdamWVariant(
            params, lr=lr, betas=(0.9, 0.999), eps=eps,
            weight_decay=weight_decay, rescale="alg2",
        )
    raise ValueError(f"unknown optimizer: {name}")


def active_fraction(optimizer) -> float:
    """Share of coordinates where momentum and current gradient agree in sign.

    For C-AdamW this is exactly the unmasked fraction of the last step; for
    AdamW it is the same statistic, logged as a would-be mask diagnostic.
    """
    agree, total = 0.0, 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state[p]
            # exp_avg is the momentum buffer; params without a state yet or
            # without a gradient cannot vote either way
            m = state.get("exp_avg")
            if m is None or p.grad is None:
                continue
            agree += ((m * p.grad) > 0).sum().item()
            total += p.numel()
    return agree / total


def steps_to_target(step_losses, targets, window: int = 500):
    """First step at which the `window`-step rolling mean of batch loss drops
    to or below each target. Returns None when a target is never reached."""
    arr = np.asarray(step_losses, dtype=np.float64)
    if len(arr) >= window:
        # "valid" mode skips the first window-1 partial means, so the first
        # smoothed point is step window-1 (0-indexed)
        smooth = np.convolve(arr, np.ones(window) / window, mode="valid")
        smooth_steps = np.arange(window - 1, len(arr))
    else:
        smooth, smooth_steps = arr, np.arange(len(arr))
    out = {}
    for t in targets:
        hit = np.nonzero(smooth <= t)[0]
        out[t] = int(smooth_steps[hit[0]]) if len(hit) else None
    return out
