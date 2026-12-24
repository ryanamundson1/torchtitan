# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.config import Configurable
from torchtitan.tools.logging import logger

__all__ = [
    "LRSchedulersContainer",
]


def linear_warmup_stable_decay(
    current_step: int,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    lr_decay_type: str,
    min_lr_factor: float,
    stage_start_step: int = 0,
    warmup_start_factor: float = 0.0,
) -> float:
    """
    Computes linear warmup followed by stable learning rate for a while,
    then some type of decay.

    Supports multi-stage continual pretraining when ``stage_start_step > 0``,
    measuring warmup, stable, and decay intervals relative to ``stage_start_step``
    and ramping warmup smoothly from ``warmup_start_factor`` to ``1.0``.
    """
    if stage_start_step > 0:
        current_step = max(0, current_step - stage_start_step)

    warmup_stable_steps = warmup_steps + stable_steps
    if current_step < warmup_steps:
        # linear warmup (from warmup_start_factor -> 1.0)
        # 0-indexed step, hence + 1 adjustments
        current_step += 1
        assert (
            warmup_steps != 0
        ), "warmup_steps must not be zero to reach this branch"
        frac = float(current_step / warmup_steps)
        curr_adjustment = warmup_start_factor + (1.0 - warmup_start_factor) * frac
    elif current_step < warmup_stable_steps:
        curr_adjustment = 1.0
    else:
        # 0-indexed step, hence + 1 adjustments
        current_step += 1
        assert (
            decay_steps != 0
        ), "decay_steps must not be zero to reach this branch"
        progress = min(1.0, max(0.0, float(current_step - warmup_stable_steps) / decay_steps))

        if lr_decay_type == "linear":
            curr_adjustment = 1 - progress
        elif lr_decay_type == "sqrt":
            curr_adjustment = 1 - math.sqrt(progress)
        elif lr_decay_type == "cosine":
            curr_adjustment = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unknown lr_decay_type: {lr_decay_type}")
        curr_adjustment = (
            min_lr_factor + (1 - min_lr_factor) * curr_adjustment
        )
    return curr_adjustment


class LRSchedulersContainer(Stateful, Configurable):
    """Container for multiple learning rate schedulers.

    This class is used to wrap multiple LRSchedulers into a single object that can be
    used to reduce the complexity of the training loop. This mimics the behavior of
    ``torch.optim.lr_scheduler.LRScheduler``. The design concept is the same as
    ``OptimizersContainer``. This class currently only supports ``LambdaLR``.

    **Note**
    Users who want to customize the lr_scheduler behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same
    signature as ``torch.optim.lr_scheduler.LRScheduler`` class: ``step()``, ``state_dict()``,
    ``load_state_dict()``.

    **Limitations**
    This class assumes all the lr schedulers are the same. There is no easy way to support
    resharding for multiple different LRSchedulers because LRScheduler.state_dict() is not
    resharding friendly. Therefore, the limitation is used to allow TorchTitan to support
    lr scheduler resharding.

    Args:
        optimizers (OptimizersContainer): The corresponding optimizers for the lr_schedulers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        warmup_steps: int = 200
        """
        Steps for lr scheduler warmup, normally 1/5 of --training.steps
        """

        total_steps: int | None = None
        """
        Total steps for LR schedule calculation. If None, defaults to training.steps.
        This allows decoupling the LR schedule from the actual training steps,
        which is useful for debugging with fewer steps while maintaining the same LR curve,
        or for early stopping scenarios.
        """

        decay_ratio: float | None = None
        """
        Controls the proportion of the training steps allocated to the learning rate decay phase.
        If `None`, the learning rate will begin decaying immediately after the warmup period.
        Otherwise, the learning rate will remain stable after the warmup period and
        only start decaying during the last `decay_ratio` portion of the total training steps.
        This is known as the Warmup-Stable-Decay (WSD) schedule, as described in https://arxiv.org/abs/2404.06395.
        """

        decay_type: Literal["linear", "sqrt", "cosine"] = "linear"
        """
        Learning rate decay type to use during training:
        - 'linear': linearly decays learning rate from initial to final value
        - 'sqrt': decays learning rate following a 1 minus square root curve
        - 'cosine': smoothly decays learning rate following a cosine curve
        """

        min_lr_factor: float = 0.0
        """
        Min lr ratio for lr scheduler.
        If provided, the range of decay factor is scaled from 1 to `min_lr_factor`
        to ensure the learning rate does not drop below `optimizer.lr * lr_scheduler.min_lr_factor`.
        """

        stage_start_step: int = 0
        """
        Optional starting step for multi-stage continual pretraining (e.g. 40000 for Stage 2).
        When > 0, warmup, stable, and decay durations are computed over
        `(total_steps - stage_start_step)` starting at `stage_start_step`.
        """

        warmup_start_factor: float = 0.0
        """
        Starting LR multiplier at the beginning of warmup (e.g. 0.10 to re-warm smoothly
        from a previous stage's annealed floor rather than dropping to 0).
        """

        # pyrefly: ignore [bad-override]
        def build(self, *, optimizers, training_steps):
            """Build a LRSchedulersContainer from this config.

            Args:
                optimizers: The corresponding OptimizersContainer.
                training_steps: The total number of training steps.

            Returns:
                A LRSchedulersContainer for the given optimizers.
            """
            # Use total_steps from config if set, otherwise fall back to training_steps
            raw_total_steps = (
                self.total_steps if self.total_steps is not None else training_steps
            )
            stage_start_step = max(0, int(self.stage_start_step))
            total_steps = (
                max(1, raw_total_steps - stage_start_step)
                if stage_start_step > 0
                else raw_total_steps
            )

            warmup_steps = int(self.warmup_steps)

            if warmup_steps > total_steps:
                logger.warning(
                    f"Warmup steps ({warmup_steps}) exceed total steps ({total_steps}). "
                    f"Adjusting warmup steps to {total_steps}."
                )
                warmup_steps = total_steps

            if self.decay_ratio is not None:
                decay_steps = round(total_steps * self.decay_ratio)
                if warmup_steps + decay_steps > total_steps:
                    logger.warning(
                        f"Warmup ({warmup_steps}) + decay ({decay_steps}) steps exceed "
                        f"total steps ({total_steps}). "
                        f"Adjusting decay steps to {total_steps - warmup_steps}."
                    )
                    decay_steps = total_steps - warmup_steps
            else:
                decay_steps = total_steps - warmup_steps
            # Add a virtual last step to prevent the learning rate from dropping to 0
            stable_steps = total_steps + 1 - warmup_steps - decay_steps
            lr_decay_type = self.decay_type
            min_lr_factor = self.min_lr_factor

            lr_lambda = functools.partial(
                linear_warmup_stable_decay,
                warmup_steps=warmup_steps,
                stable_steps=stable_steps,
                decay_steps=decay_steps,
                lr_decay_type=lr_decay_type,
                min_lr_factor=min_lr_factor,
                stage_start_step=stage_start_step,
                warmup_start_factor=float(self.warmup_start_factor),
            )
            return LRSchedulersContainer(optimizers, lr_lambda)

    schedulers: list[LRScheduler]

    def __init__(self, optimizers: OptimizersContainer, lr_lambda: Callable) -> None:
        assert (
            len(optimizers) > 0
        ), "Must have at least one optimizer to create LRScheduler"

        self.schedulers = [LambdaLR(optimizer, lr_lambda) for optimizer in optimizers]

    def __iter__(self) -> Iterator[LRScheduler]:
        return iter(self.schedulers)

    def __len__(self) -> int:
        return len(self.schedulers)

    def step(self) -> None:
        for scheduler in self.schedulers:
            scheduler.step()

    def state_dict(self) -> dict[str, Any]:
        # While there may be multiple schedulers, we only save the first one because
        # the state_dict is the same for all. See the limitations section in the
        # docstring.
        return self.schedulers[0].state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Restore only step progression (`last_epoch`) while keeping `base_lrs` and
        # `lr_lambdas` from the current config, then recompute current group LRs so
        # CLI/config changes to `--optimizer.lr`, `--training.steps`, `decay_ratio`,
        # or `param_groups` count immediately take effect upon resuming!
        last_epoch = state_dict.get("last_epoch", 0)
        for scheduler in self.schedulers:
            base_lrs = list(scheduler.base_lrs)
            lr_lambdas = list(scheduler.lr_lambdas)
            sd_copy = copy.deepcopy(state_dict)
            # Align saved list lengths with current param_groups count before super load
            sd_copy["lr_lambdas"] = [None] * len(lr_lambdas)
            sd_copy["base_lrs"] = base_lrs
            scheduler.load_state_dict(sd_copy)
            scheduler.base_lrs = base_lrs
            scheduler.lr_lambdas = lr_lambdas
            scheduler.last_epoch = last_epoch
            values = [
                base_lr * lmbda(scheduler.last_epoch)
                for lmbda, base_lr in zip(scheduler.lr_lambdas, scheduler.base_lrs)
            ]
            for param_group, lr in zip(scheduler.optimizer.param_groups, values):
                param_group["lr"] = lr
            scheduler._last_lr = [
                group["lr"] for group in scheduler.optimizer.param_groups
            ]
