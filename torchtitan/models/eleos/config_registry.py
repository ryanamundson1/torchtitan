# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Eleos Trainer configs — wires Trainer.Config for each named model size.

These are consumed by the torchtitan training script via the --config flag,
e.g.:

    MODEL=eleos CONFIG=eleos_debugmodel ./run_train.sh
"""

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.components.quantization.float8 import (
    Float8GroupedMMConverter,
    Float8LinearConverter,
)
from torchtitan.config import (
    ActivationCheckpointConfig,
    CompileConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.protocols.model_converter import ModelConvertersContainer
from torchtitan.trainer import Trainer

from . import model_registry


def eleos_debugmodel() -> Trainer.Config:
    """Small smoke-test config — runs in minutes on a single GPU."""
    return Trainer.Config(
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_registry("debugmodel"),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        optimizer=OptimizersContainer.Config(lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=2,
            seq_len=1024,
            steps=10,
        ),
        parallelism=ParallelismConfig(
            expert_parallel_degree=1,
            expert_tensor_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=ActivationCheckpointConfig(
            mode="selective",
        ),
    )


def eleos_debugmodel_flex_attn() -> Trainer.Config:
    """Debug config using FlexAttention (block-causal masking)."""
    config = eleos_debugmodel()
    config.model_spec = model_registry("debugmodel_flex_attn")
    return config


_ELEOS_PARAM_GROUPS = [
    # 1. Scalar architectural & routing gates (Value Residual, Per-Head QK-Norm,
    #    x0 Embedding Skip, attention sharpness, EFE surprise gain): zero-initialized
    #    for hot-loading, so give them an 8x AdamW LR multiplier (ResFormer /
    #    modded-nanogpt convention) so they open promptly without weight decay.
    ParamGroupConfig(
        pattern=r"(attn_log_scale|v_resid_lambda|qk_norm_lambda|x0_skip_lambda|efe_surprise_gain|mtp_tok_lambda)",
        lr_multiplier=8.0,
        weight_decay_multiplier=0.0,
        use_muon=False,
    ),
    # 2. Token embeddings & vocabulary output head (tied on eleos_small, untied on
    #    16B+): keep on AdamW with 1.5x LR multiplier and zero weight decay (Z-loss
    #    already regularizes logit norm) so the 102.4k vocabulary distribution
    #    sharpens in lockstep with Muon's orthogonalized hidden matrices.
    ParamGroupConfig(
        pattern=r"(tok_embeddings|^output\.|\.output\.)",
        lr_multiplier=1.5,
        weight_decay_multiplier=0.0,
        use_muon=False,
    ),
    # 3. Exclude 1D RMSNorms, biases, and Active Inference homeostatic priors from
    #    weight decay and from Muon orthogonalization.
    ParamGroupConfig(
        pattern=r"(\.bias$|\bnorm\.|_norm\.|_norm_|moral_prior_)",
        weight_decay_multiplier=0.0,
        use_muon=False,
    ),
]


def eleos_small() -> Trainer.Config:
    """Small scale training config (~420M params, 24 layers, tied embeddings).

    Uses 2025/2026 SLM training & WSD cooldown best practices (Qwen3, SmolLM3, Moonlight Muon):
    - Balanced Dual-Hemisphere Eleos curriculum (`eleos_standard_mix`: 35% Cosmopedia-v2,
      30% FineWeb-Edu score>=3.5, 18% Science/Analytical [Darwin, Einstein, Cosmology, SciQ,
      OpenBookQA, MMLU-aux], 7% FineMath-4plus, 10% Moral wisdom & ethical narratives)
    - Hybrid Muon + AdamW optimizer (`name="Muon"`) with dedicated gate & vocab LR multipliers
    - 64-sequence global batch (`65,536` tokens/step) + extended smooth cosine schedule
      (`lr=2.3e-4`, `decay_ratio=0.50`, `min_lr_factor=0.10`, `steps=34000`) so resuming
      from `step-23550` continues smoothly at ~1.66e-4 without premature LR starvation.
    """
    return Trainer.Config(
        hf_assets_path="./assets/hf/eleos-tokenizer",
        model_spec=model_registry("small"),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="eleos_standard_mix"),
        optimizer=OptimizersContainer.Config(
            name="Muon",
            lr=1.8e-4,
            weight_decay=0.1,
            param_groups=_ELEOS_PARAM_GROUPS,
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=500,
            decay_ratio=0.50,
            decay_type="cosine",
            min_lr_factor=0.10,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            global_batch_size=64,
            seq_len=1024,
            max_norm=0.5,
            steps=34000,
        ),
        parallelism=ParallelismConfig(
            expert_parallel_degree=1,
            expert_tensor_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(interval=150),
        activation_checkpoint=ActivationCheckpointConfig(
            mode="full",
        ),
        compile=CompileConfig(enable=True, components=["loss"]),
    )


def eleos_small_runpod() -> Trainer.Config:
    """One-shot high-throughput RunPod config (1x H100-80GB or A100-80GB) designed
    to scale `eleos_small` from `step-25050` (~0.9B tokens) by +3.9B clean tokens
    to `step-40000` (~4.8B total tokens) and anneal loss into the ~2.0–2.2 target zone.

    Key upgrades over the 2x T4 Kaggle config:
    - Full FP32 master weights + native BF16 Tensor Core AMP (`mixed_precision_param="bfloat16"`)
    - 2048 context length & 128 global batch (`262,144` tokens/step, 4x smoother gradients)
    - `local_batch_size=16` + `selective` activation checkpointing for ~40% higher MFU on 80GB VRAM
    - WSD cruise (`lr=2.4e-4` through step 28,000) + deep 12,000-step cosine cooldown to `1.2e-5`
    """
    cfg = eleos_small()
    cfg.optimizer = OptimizersContainer.Config(
        name="Muon",
        lr=2.4e-4,
        weight_decay=0.1,
        param_groups=_ELEOS_PARAM_GROUPS,
    )
    cfg.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=500,
        decay_ratio=0.30,
        decay_type="cosine",
        min_lr_factor=0.05,
    )
    cfg.training = TrainingConfig(
        local_batch_size=16,
        global_batch_size=128,
        seq_len=2048,
        max_norm=0.5,
        steps=40000,
    )
    cfg.checkpoint = CheckpointManager.Config(
        interval=500,
        keep_latest_k=3,
    )
    cfg.activation_checkpoint = ActivationCheckpointConfig(
        mode="selective",
    )
    return cfg


def eleos_small_runpod_stage2() -> Trainer.Config:
    """Stage-2 Grounded World & Physical Commonsense Continual Pretraining Config
    (`step-40000` -> `step-48000`, +2.10B tokens -> ~6.9B total tokens, sized to fit
    inside ~$30-$40 on 1x H100-80GB [~11-13h via native SM90 `_grouped_mm`]).

    Targets HellaSwag & PIQA via `eleos_grounded_stage2_mix` (32% general FineWeb +
    20% DCLM-Edu + 15% Wikipedia + 13% FineWeb-Edu>=2.5 + 20% Stage-1 STEM/Moral replay)
    using a gentle Stage-2 WSD cycle (`stage_start_step=40000`, 300-step re-warmup
    from `1.2e-5` -> `1.2e-4`, stable cruise to `44,400`, cosine cooldown to `6e-6`).
    """
    cfg = eleos_small_runpod()
    cfg.dataloader = HuggingFaceTextDataLoader.Config(
        dataset="eleos_grounded_stage2_mix"
    )
    cfg.optimizer = OptimizersContainer.Config(
        name="Muon",
        lr=1.2e-4,
        weight_decay=0.1,
        param_groups=_ELEOS_PARAM_GROUPS,
    )
    cfg.lr_scheduler = LRSchedulersContainer.Config(
        stage_start_step=40000,
        warmup_steps=300,
        warmup_start_factor=0.10,
        decay_ratio=0.45,
        decay_type="cosine",
        min_lr_factor=0.05,
    )
    cfg.training = TrainingConfig(
        local_batch_size=16,
        global_batch_size=128,
        seq_len=2048,
        max_norm=0.5,
        steps=48000,
        gc_freq=500,
    )
    return cfg


def eleos_small_moral() -> Trainer.Config:
    """Moral fine-tuning phase for the small model.

    Run this AFTER eleos_small has been pretrained on c4 to specialize
    the model's moral reasoning on the curated moral dataset.

    Generate the dataset first:
        python scripts/generate_moral_dataset.py
    """
    cfg = eleos_small()
    cfg.dataloader = HuggingFaceTextDataLoader.Config(
        dataset="moral_pretrain",
        infinite=True,
    )
    cfg.training = TrainingConfig(
        local_batch_size=2,
        seq_len=2048,
        steps=500,   # shorter moral fine-tune phase
    )
    cfg.optimizer = OptimizersContainer.Config(
        lr=1e-4,
        weight_decay=0.05,
        param_groups=_ELEOS_PARAM_GROUPS,
    )  # lower LR for fine-tune
    cfg.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=50,
        decay_ratio=1.0,
        decay_type="cosine",
        min_lr_factor=0.1,
    )
    cfg.checkpoint = CheckpointManager.Config(interval=100)
    return cfg


def eleos_debugmodel_moral() -> Trainer.Config:
    """Moral fine-tuning phase for the debug model (fast iteration / CI).

    Generate the dataset first:
        python scripts/generate_moral_dataset.py
    """
    cfg = eleos_debugmodel()
    cfg.dataloader = HuggingFaceTextDataLoader.Config(
        dataset="moral_pretrain",
        infinite=True,
    )
    cfg.training = TrainingConfig(
        local_batch_size=2,
        seq_len=1024,
        steps=20,
    )
    cfg.optimizer = OptimizersContainer.Config(lr=8e-4)
    return cfg


def eleos_16b() -> Trainer.Config:
    """16B parameter Eleos training config."""
    return Trainer.Config(
        # Reuse the DeepSeek-compatible 16B tokenizer; swap for a custom one
        # once you have Eleos-specific training data prepared.
        hf_assets_path="./assets/hf/deepseek-moe-16b-base",
        model_spec=model_registry("16B"),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=OptimizersContainer.Config(lr=2.2e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            decay_ratio=0.8,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
        training=TrainingConfig(
            local_batch_size=4,
            seq_len=4096,
            steps=1000,
        ),
        parallelism=ParallelismConfig(
            pipeline_parallel_schedule="Interleaved1F1B",
            expert_parallel_degree=8,
            expert_tensor_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(interval=100),
        activation_checkpoint=ActivationCheckpointConfig(
            mode="selective",
        ),
        compile=CompileConfig(enable=True, components=["loss"]),
    )


def eleos_236b() -> Trainer.Config:
    """236B parameter Eleos training config (multi-node)."""
    return Trainer.Config(
        hf_assets_path="./assets/hf/eleos-tokenizer",
        model_spec=model_registry("236B"),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=OptimizersContainer.Config(lr=1.5e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=1000,
            decay_ratio=0.8,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
        training=TrainingConfig(
            local_batch_size=2,
            seq_len=4096,
            steps=10000,
        ),
        parallelism=ParallelismConfig(
            pipeline_parallel_schedule="Interleaved1F1B",
            expert_parallel_degree=8,
            expert_tensor_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(interval=500),
        activation_checkpoint=ActivationCheckpointConfig(
            mode="selective",
        ),
        compile=CompileConfig(enable=True, components=["loss"]),
        model_converters=ModelConvertersContainer.Config(
            converters=[
                Float8LinearConverter.Config(filter_fqns=["output", "router.gate"]),
                Float8GroupedMMConverter.Config(fqns=["experts"]),
            ],
        ),
    )


def eleos_671b() -> Trainer.Config:
    """671B parameter Eleos training config (large cluster)."""
    return Trainer.Config(
        hf_assets_path="./assets/hf/eleos-tokenizer",
        model_spec=model_registry("671B"),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=OptimizersContainer.Config(lr=1.0e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.8,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
        training=TrainingConfig(
            local_batch_size=2,
            seq_len=4096,
            steps=50000,
        ),
        parallelism=ParallelismConfig(
            pipeline_parallel_schedule="Interleaved1F1B",
            expert_parallel_degree=8,
            expert_tensor_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(interval=500),
        activation_checkpoint=ActivationCheckpointConfig(
            mode="selective",
        ),
        compile=CompileConfig(enable=True, components=["loss"]),
        model_converters=ModelConvertersContainer.Config(
            converters=[
                Float8LinearConverter.Config(filter_fqns=["output", "router.gate"]),
                Float8GroupedMMConverter.Config(fqns=["experts"]),
            ],
        ),
    )
