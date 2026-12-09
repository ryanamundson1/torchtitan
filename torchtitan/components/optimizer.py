# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import torch
import torch.distributed.tensor
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim import Optimizer
from torchtitan.config import Configurable
from torchtitan.distributed import ParallelDims
from torchtitan.tools.logging import logger

__all__ = [
    "OptimizersContainer",
    "OptimizersInBackwardContainer",
    "ParamGroupConfig",
    "register_moe_load_balancing_hook",
]


@dataclass(kw_only=True, slots=True)
class ParamGroupConfig:
    """Configuration for a parameter group with custom optimizer settings.

    Parameters matching the regex pattern will use lr and weight_decay values
    derived by multiplying the global optimizer values with the specified multipliers.
    """

    pattern: str
    """Regex pattern matched against parameter fully qualified names (FQNs).
    E.g. '.*bias$', '.*norm.*', '.*\\.embed_tokens\\..*'"""

    lr_multiplier: float = 1.0
    """Multiplied with the global optimizer lr to get this group's lr."""

    weight_decay_multiplier: float = 1.0
    """Multiplied with the global optimizer weight_decay to get this group's weight_decay."""

    beta1: float | None = None
    beta2: float | None = None
    """Override betas for this group. None means use the global optimizer betas.
    Each can be overridden independently."""

    use_muon: bool | None = None
    """When using HybridMuonAdamW ('Muon'), set False to force AdamW on this group
    (e.g. token embeddings and vocabulary output head)."""


def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration to compute the orthogonal factor of G
    (Keller Jordan / Moonlight / Muon 2025-2026).

    Supports both 2D matrices ``(M, N)`` and 3D batched expert matrices ``(E, M, N)``.
    Runs in bfloat16 on CUDA/MPS (float32 fallback on CPU) for high Tensor Core throughput.
    """
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor for Muon, got {G.ndim}D"
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if G.device.type in ("cuda", "mps") else torch.float32
    X = G.to(compute_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # Spectral norm upper-bound normalization via Frobenius norm
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = X / norm

    for _ in range(steps):
        A = torch.matmul(X, X.transpose(-2, -1))
        B = b * A + c * torch.matmul(A, A)
        X = a * X + torch.matmul(B, X)

    if transposed:
        X = X.transpose(-2, -1)
    return X


class HybridMuonAdamW(Optimizer):
    """FSDP2/DTensor-aware Hybrid Muon + AdamW optimizer (Moonlight / Kimi style).

    - Applies **Muon** (Nesterov momentum + 5-step Newton-Schulz orthogonalization +
      Moonlight ``0.2 * sqrt(max(M, N))`` RMS-matched scaling) to internal 2D/3D
      hidden weight matrices with ``min(M, N) >= 16``, allowing it to share the exact
      same learning rate and weight decay schedule as AdamW!
    - Applies **AdamW** automatically to 1D norms/biases/scalars, small projection
      vectors (e.g. ``1 x H`` routing heads), and any parameter group marked with
      ``use_muon=False`` (such as token embeddings and vocabulary output projections).
    - Uses identical ``exp_avg`` / ``exp_avg_sq`` state keys so checkpoints can be
      hot-loaded seamlessly between pure AdamW and HybridMuonAdamW!
    """

    def __init__(
        self,
        params,
        lr: float = 4e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        use_muon: bool = True,
        fused: bool = False,
        foreach: bool = False,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            muon_momentum=muon_momentum,
            ns_steps=ns_steps,
            use_muon=use_muon,
            fused=fused,
            foreach=foreach,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _is_muon_eligible(p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not group.get("use_muon", True):
            return False
        if p.ndim not in (2, 3):
            return False
        # Exclude 1-row scalar gate outputs (e.g. gate_fc2: [1, H]) from orthogonalization
        if min(p.shape[-2], p.shape[-1]) < 16:
            return False
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            mom = group.get("muon_momentum", 0.95)
            ns_steps = group.get("ns_steps", 5)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )

                state["step"] += 1
                step_t = float(state["step"].item())
                exp_avg = state["exp_avg"]

                if self._is_muon_eligible(p, group):
                    # 1. Nesterov momentum update (works identically on Tensor and DTensor)
                    exp_avg.lerp_(grad.to(exp_avg.dtype), 1.0 - mom)
                    g_nesterov = grad.to(exp_avg.dtype).lerp(exp_avg, mom)

                    # 2. Gather full matrix if sharded by FSDP2 / TP DTensor
                    if isinstance(g_nesterov, DTensor):
                        mesh = g_nesterov.device_mesh
                        orig_placements = g_nesterov.placements
                        if all(isinstance(pl, Shard) and pl.dim == 0 for pl in orig_placements) and g_nesterov.ndim == 3 and g_nesterov.to_local().shape[0] >= 1:
                            # 3D GroupedExperts sharded on expert dim 0: each rank already owns full (M, N) expert slices!
                            u_local = _zeropower_via_newtonschulz5(
                                g_nesterov.to_local(), steps=ns_steps
                            ).to(p.dtype)
                            update = DTensor.from_local(
                                u_local, mesh, orig_placements, run_check=False
                            )
                        else:
                            full_g = g_nesterov.full_tensor()
                            full_u = _zeropower_via_newtonschulz5(
                                full_g, steps=ns_steps
                            ).to(p.dtype)
                            update = DTensor.from_local(
                                full_u,
                                mesh,
                                [Replicate()] * mesh.ndim,
                                run_check=False,
                            ).redistribute(mesh, orig_placements)
                    else:
                        update = _zeropower_via_newtonschulz5(
                            g_nesterov, steps=ns_steps
                        ).to(p.dtype)

                    # Moonlight RMS-matched scale: 0.2 * sqrt(max(M, N)) aligns Muon's
                    # update RMS with AdamW so a single shared LR & WD works out-of-the-box!
                    scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                else:
                    # Standard decoupled AdamW path (1D norms, biases, embeddings, output head)
                    exp_avg_sq = state["exp_avg_sq"]
                    g_fp = grad.to(exp_avg.dtype)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.lerp_(g_fp, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_fp, g_fp, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1 ** step_t
                    bias_correction2 = 1.0 - beta2 ** step_t
                    step_size = lr / bias_correction1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


T = TypeVar("T", bound=Optimizer)


# TODO: Right now this class is biased towards AdamW. We should refactor to
# support mixed optimizers, including Muon.
class OptimizersContainer(Optimizer, Stateful, Configurable, Generic[T]):
    """A container for multiple optimizers.

    This class is used to wrap multiple optimizers into a single object that can be
    used to reduce the complexity of the training loop. This mimics the behavior of
    ``torch.optim.Optimizer``. This class currently only supports ``Adam`` and ``AdamW``.

    **Note**
    Users who want to customize the optimizer behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same signature
    as ``torch.optim.Optimizer`` class: ``step()``, ``zero_grad()``, ``state_dict()``,
    ``load_state_dict()``.

    **Limitations**
    This class assumes that all the optimizers are the same type and have the same
    configurations. With this assumption, TorchTitan can support lr scheduler resharding
    (e.g., loading a checkpoint with a different number of GPUs and/or different
    parallelization strategy). Note that ``get_optimizer_state_dict`` already enables the
    resharding for the optimizer state but not for the lr scheduler state, hence the limitation.

    Args:
        model_parts (List[nn.Module]): List of model parts to be optimized.
        optimizer_kwargs (Dict[str, Any]): Keyword arguments for the optimizers.
        name (str): Name of the optimizers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        name: str = "AdamW"
        """Optimizer to use"""

        lr: float = 8e-4
        """Learning rate to use"""

        beta1: float = 0.9
        beta2: float = 0.95
        """Exponential moving average hyperparameters to use"""

        eps: float = 1e-8
        """Epsilon value to use"""

        weight_decay: float = 0.1
        """Weight decay to use"""

        implementation: Literal["for-loop", "foreach", "fused"] = "fused"
        """
        Specify which optimizer implementation to use:
        - 'fused': Use fused implementation (CUDA only) for best performance.
        - 'foreach': Use some horizontal fusion of tensors for better performance.
        - 'for-loop': Use the default implementation for the optimizer (slowest).
        - more info: https://pytorch.org/docs/stable/optim.html
        """

        param_groups: list[ParamGroupConfig] = field(default_factory=list)
        """Optional per-parameter-group overrides. Each entry specifies a regex
        pattern matching parameter FQNs and multipliers for lr and weight_decay.
        Parameters not matching any pattern use the global defaults.
        Patterns are checked in order; first match wins."""

    optimizers: list[T]
    model_parts: list[nn.Module]

    @staticmethod
    def _resolve_optimizer_cls(name: str) -> type:
        optimizer_classes = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "Muon": HybridMuonAdamW,
        }
        if name not in optimizer_classes:
            raise NotImplementedError(f"Optimizer {name} not added.")
        return optimizer_classes[name]

    @staticmethod
    def _build_optimizer_kwargs(config: Config) -> dict[str, Any]:
        assert config.implementation in ["fused", "foreach", "for-loop"]
        return {
            "lr": config.lr,
            "betas": (config.beta1, config.beta2),
            "eps": config.eps,
            "weight_decay": config.weight_decay,
            "fused": config.implementation == "fused",
            "foreach": config.implementation == "foreach",
        }

    @staticmethod
    def _build_param_groups(
        model: nn.Module,
        config: Config,
        default_kwargs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Build PyTorch param groups from model parameters and config.

        Each parameter is assigned to the first matching ParamGroupConfig pattern,
        or to the default group if no pattern matches. Returns a list of dicts
        with "params" key and optimizer kwargs, suitable for passing to an optimizer.
        """
        if not config.param_groups:
            params = [p for p in model.parameters() if p.requires_grad]
            return [{"params": params, **default_kwargs}]

        compiled_patterns = [re.compile(pg.pattern) for pg in config.param_groups]

        # group_index -> list of params; None means default group
        grouped_params: dict[int | None, list[nn.Parameter]] = defaultdict(list)

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            matched_index = None
            for i, pat in enumerate(compiled_patterns):
                if pat.search(name):
                    matched_index = i
                    break
            grouped_params[matched_index].append(param)

        # Warn for patterns that matched nothing
        for i, pg in enumerate(config.param_groups):
            if i not in grouped_params:
                logger.warning(
                    f"Optimizer param_groups pattern '{pg.pattern}' "
                    f"matched no parameters"
                )

        result = []
        # Default group first (unmatched params)
        if None in grouped_params:
            result.append({"params": grouped_params[None], **default_kwargs})

        # Then each matched group in pattern order
        for i, pg in enumerate(config.param_groups):
            if i not in grouped_params:
                continue
            group_kwargs = {**default_kwargs}
            group_kwargs["lr"] = default_kwargs["lr"] * pg.lr_multiplier
            group_kwargs["weight_decay"] = (
                default_kwargs["weight_decay"] * pg.weight_decay_multiplier
            )
            if pg.beta1 is not None or pg.beta2 is not None:
                default_beta1, default_beta2 = default_kwargs["betas"]
                group_kwargs["betas"] = (
                    pg.beta1 if pg.beta1 is not None else default_beta1,
                    pg.beta2 if pg.beta2 is not None else default_beta2,
                )
            if pg.use_muon is not None and config.name == "Muon":
                group_kwargs["use_muon"] = pg.use_muon
            result.append({"params": grouped_params[i], **group_kwargs})

        return result

    def __init__(self, config: Config, *, model_parts: list[nn.Module]) -> None:
        optimizer_cls = self._resolve_optimizer_cls(config.name)
        optimizer_kwargs = self._build_optimizer_kwargs(config)
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        for model in self.model_parts:
            param_groups = self._build_param_groups(model, config, optimizer_kwargs)
            self.optimizers.append(optimizer_cls(param_groups))
            for group in param_groups:
                all_params.extend(group["params"])
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)

    def __iter__(self) -> Iterator[T]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    # pyrefly: ignore [bad-override]
    def step(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.step(*args, **kwargs)

    def zero_grad(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(*args, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        return {
            k: v
            for sd in map(func, self.model_parts, self.optimizers)
            for k, v in sd.items()
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Ensure optimizer state tensors match current parameter dtypes when
        # hot-upgrading training precision (e.g. from pure bf16 to fp32 master
        # weights) and allow partial loading (strict=False) when new modules
        # (e.g. Active Inference heads) are hot-loaded onto an existing checkpoint.
        opt_state = state_dict.get("state", {})
        if isinstance(opt_state, dict) and opt_state:
            param_dtypes = {
                name: p.dtype
                for model in self.model_parts
                for name, p in model.named_parameters()
            }
            for fqn, p_state in opt_state.items():
                target_dtype = param_dtypes.get(fqn)
                if target_dtype is not None and isinstance(p_state, dict):
                    for k, v in p_state.items():
                        if (
                            isinstance(v, torch.Tensor)
                            and v.is_floating_point()
                            and k != "step"
                            and v.dtype != target_dtype
                        ):
                            p_state[k] = v.to(target_dtype)

        # Preserve current config hyperparameters (lr, weight_decay, betas, eps)
        # across checkpoint resume so CLI/config LR adjustments take effect instead
        # of being silently overwritten by old checkpoint param_groups.
        saved_group_hyperparams = [
            [
                {
                    k: group[k]
                    for k in (
                        "lr",
                        "initial_lr",
                        "weight_decay",
                        "betas",
                        "eps",
                        "use_muon",
                    )
                    if k in group
                }
                for group in opt.param_groups
            ]
            for opt in self.optimizers
        ]

        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(
                flatten_optimizer_state_dict=True,
                strict=False,
            ),
        )
        list(map(func, self.model_parts, self.optimizers))

        for opt, group_hps in zip(self.optimizers, saved_group_hyperparams):
            if len(opt.param_groups) == len(group_hps):
                for group, hps in zip(opt.param_groups, group_hps):
                    group.update(hps)

    def _validate_length(self, expected_length: int) -> None:
        assert expected_length == len(self.optimizers), (
            "Must pass one optimizer per model part or per param if "
            "using OptimizersInBackwardContainer."
        )

    def _post_init(
        self, all_params: list[nn.Parameter], optimizer_kwargs: dict[str, Any]
    ) -> None:
        # We need to call Optimizer.__init__() to initialize some necessary optimizer
        # functionality such as hooks.
        Optimizer.__init__(self, all_params, optimizer_kwargs)

    def init_cache_state_dict(self) -> None:
        """Initialize cached state dict for TorchFT. No-op for base class."""
        pass


class OptimizersInBackwardContainer(OptimizersContainer):
    """OptimizersContainer for executing ``optim.step()`` in backward pass.

    This class extend ``OptimizersContainer`` to support optimizer step in
    backward pass. ``step()`` and ``zero_grad()`` are no-op in this class.
    Instead, ``register_post_accumulate_grad_hook`` is used to register a hook to
    execute these methods when the gradient is accumulated.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        pass

    def __init__(self, config: Config, *, model_parts: list[nn.Module]) -> None:
        optimizer_cls = self._resolve_optimizer_cls(config.name)
        optimizer_kwargs = self._build_optimizer_kwargs(config)
        all_params = []
        self.model_parts = model_parts

        # Build a mapping from param -> effective kwargs using param group config
        param_to_kwargs: dict[nn.Parameter, dict[str, Any]] = {}
        for model in self.model_parts:
            param_groups = self._build_param_groups(model, config, optimizer_kwargs)
            for group in param_groups:
                group_kwargs = {k: v for k, v in group.items() if k != "params"}
                for p in group["params"]:
                    param_to_kwargs[p] = group_kwargs

        optim_dict = {}
        for model in self.model_parts:
            for p in model.parameters():
                if p.requires_grad:
                    optim_dict[p] = optimizer_cls([p], **param_to_kwargs[p])
                all_params.append(p)

        def optim_hook(param) -> None:
            optim_dict[param].step()
            optim_dict[param].zero_grad()

        for model in self.model_parts:
            for param in model.parameters():
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(optim_hook)

        self.optimizers = list(optim_dict.values())

        self._validate_length(
            sum(len(list(model.parameters())) for model in self.model_parts)
        )
        self._post_init(all_params, optimizer_kwargs)

    # pyrefly: ignore [bad-override]
    def step(self) -> None:
        pass

    # pyrefly: ignore [bad-override]
    def zero_grad(self) -> None:
        pass


def register_moe_load_balancing_hook(
    optimizers: OptimizersContainer,
    model_parts: list[nn.Module],
    parallel_dims: ParallelDims,
) -> None:
    """Register an optimizer step pre-hook for MoE auxiliary-loss-free load balancing.

    This function checks if MoE load balancing is enabled and, if so, registers
    a hook that updates expert biases before each optimizer step.

    Args:
        optimizers: The optimizers container to register the hook on.
        model_parts: List of model parts that may contain MoE layers.
        parallel_dims: Parallel dimensions for distributed communication.
    """

    def _should_register_moe_balancing_hook(model_parts: list[nn.Module]) -> bool:
        for model_part in model_parts:
            layers = model_part.get_submodule("layers")
            assert isinstance(layers, nn.ModuleDict)
            for transformer_block in layers.values():
                if transformer_block.moe_enabled:
                    # Assumption: load_balance_coeff is set universally on all moe blocks.
                    # pyrefly: ignore [missing-attribute]
                    return bool(transformer_block.moe.load_balance_coeff)
        return False

    # for MoE auxiliary-loss-free load balancing
    def _is_recomputation_enabled(module):
        return getattr(module, "checkpoint_impl", None) is CheckpointImpl.NO_REENTRANT

    def _update_expert_bias(
        model_parts: list[nn.Module],
        parallel_dims: ParallelDims,
    ):
        loss_mesh = parallel_dims.get_optional_mesh("loss")
        # TODO: Currently this sync is blocking (thus exposed) and happens on the
        # default compute stream. Need to assess if this is OK performance-wise.
        tokens_per_expert_list = []
        for model_part in model_parts:
            layers = model_part.get_submodule("layers")
            assert isinstance(layers, nn.ModuleDict)
            for transformer_block in layers.values():
                if not transformer_block.moe_enabled:
                    continue
                # pyrefly: ignore [missing-attribute]
                if transformer_block.moe.load_balance_coeff is None:
                    return
                # pyrefly: ignore [missing-attribute]
                tokens_per_expert = transformer_block.moe.tokens_per_expert
                if _is_recomputation_enabled(transformer_block):
                    # TODO: This is a hack, we assume with full AC, the tokens_per_expert is counted twice.
                    # This does not affect to expert choice, but affects the experts usage metrics.
                    # We divide by 2 to correct for this double-counting due to recomputation
                    # TODO: new API to help determine if AC is enabled https://github.com/pytorch/pytorch/pull/160888
                    tokens_per_expert = tokens_per_expert // 2
                tokens_per_expert_list.append(tokens_per_expert)

        tokens_per_expert_by_layer = torch.vstack(tokens_per_expert_list)

        if loss_mesh is not None:
            if isinstance(tokens_per_expert_by_layer, torch.distributed.tensor.DTensor):
                tokens_per_expert_by_layer = tokens_per_expert_by_layer.redistribute(
                    placements=[Replicate()]
                    * tokens_per_expert_by_layer.device_mesh.ndim
                )
            else:
                # Perform single all-reduce to get global statistics across all processes
                pg = loss_mesh.get_group()
                torch.distributed.all_reduce(
                    tokens_per_expert_by_layer,
                    group=pg,
                    op=torch.distributed.ReduceOp.SUM,
                )

        moe_layer_idx = 0
        with torch.no_grad():
            for model_part in model_parts:
                layers = model_part.get_submodule("layers")
                assert isinstance(layers, nn.ModuleDict)
                for transformer_block in layers.values():
                    if not transformer_block.moe_enabled:
                        continue
                    moe = transformer_block.moe

                    tokens_per_expert = tokens_per_expert_by_layer[
                        moe_layer_idx
                    ].float()
                    moe_layer_idx += 1

                    # update the expert bias
                    # this is not exactly the same as https://arxiv.org/pdf/2408.15664 proposed
                    # pyrefly: ignore [missing-attribute]
                    expert_bias_delta = moe.load_balance_coeff * torch.sign(
                        tokens_per_expert.mean() - tokens_per_expert
                    )
                    expert_bias_delta = expert_bias_delta - expert_bias_delta.mean()
                    # pyrefly: ignore [missing-attribute]
                    moe.expert_bias.add_(expert_bias_delta)
                    # pyrefly: ignore [missing-attribute]
                    moe.tokens_per_expert.zero_()

    if _should_register_moe_balancing_hook(model_parts):
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _update_expert_bias(
                model_parts, parallel_dims=parallel_dims
            )
        )
