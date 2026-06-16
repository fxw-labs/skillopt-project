"""Learning rate scheduling — constant, linear, cosine, autonomous."""

from __future__ import annotations

import math
from typing import Callable


def build_scheduler(optimizer_cfg: dict) -> Callable[[int], int]:
    """Build a learning rate scheduler.

    Args:
        optimizer_cfg: Optimizer configuration section.

    Returns:
        A function that maps epoch number to learning rate (edit budget).
    """
    lr = optimizer_cfg.get("learning_rate", 4)
    min_lr = optimizer_cfg.get("min_learning_rate", 2)
    num_epochs = 4  # Default, overridden by train config
    schedule_type = optimizer_cfg.get("lr_scheduler", "cosine")

    if schedule_type == "constant":
        return lambda epoch: lr
    elif schedule_type == "linear":
        return lambda epoch: max(min_lr, int(lr - (lr - min_lr) * epoch / max(num_epochs - 1, 1)))
    elif schedule_type == "cosine":
        return lambda epoch: max(
            min_lr,
            int(min_lr + (lr - min_lr) * (1 + math.cos(math.pi * epoch / max(num_epochs - 1, 1))) / 2),
        )
    elif schedule_type == "autonomous":
        return _build_autonomous_scheduler(optimizer_cfg)
    else:
        return lambda epoch: lr


def _build_autonomous_scheduler(optimizer_cfg: dict) -> Callable[[int], int]:
    """Build an autonomous scheduler that lets the optimizer decide the LR."""
    lr = optimizer_cfg.get("learning_rate", 4)

    def autonomous(epoch: int) -> int:
        # In autonomous mode, the optimizer model decides the LR.
        # For now, fall back to cosine as a default.
        return lr

    return autonomous
