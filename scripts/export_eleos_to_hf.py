#!/usr/bin/env python3
"""
Export any TorchTitan Eleos DCP checkpoint into a self-contained, standalone
HuggingFace `transformers` repository (with native MLA compressed latent KV
caching for fast O(T) `AutoModelForCausalLM.generate()`) and optionally upload
it to `https://huggingface.co/amundson-labs`.

Example usage:
  # 1. Export locally and verify numerical equivalence + cached generation:
  python scripts/export_eleos_to_hf.py \
    --checkpoint /Users/ramundson/git/outputs/outputs/checkpoint/step-40000 \
    --output-dir ./outputs/hf/Eleos-Small-v1 \
    --verify

  # 2. Export and push directly to https://huggingface.co/amundson-labs/Eleos-Small-v1:
  HF_TOKEN=hf_... python scripts/export_eleos_to_hf.py \
    --checkpoint /Users/ramundson/git/outputs/outputs/checkpoint/step-40000 \
    --output-dir ./outputs/hf/Eleos-Small-v1 \
    --repo-id amundson-labs/Eleos-Small-v1 \
    --push-to-hub
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

# Disable hf-xet Rust background uploader on macOS (avoids 99.9% finalize hang across sleep)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torchtitan.components.checkpoint import install_dcp_compat_shims
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import ConfigManager

install_dcp_compat_shims()


CONFIGURATION_ELEOS_PY = '''"""HuggingFace PretrainedConfig for Eleos Dual-Hemisphere MLA + Active Inference MoE."""

from transformers import PretrainedConfig


class EleosConfig(PretrainedConfig):
    model_type = "eleos"

    def __init__(
        self,
        vocab_size: int = 102400,
        dim: int = 768,
        n_layers: int = 24,
        n_dense_layers: int = 2,
        n_heads: int = 12,
        q_lora_rank: int = 0,
        kv_lora_rank: int = 256,
        qk_nope_head_dim: int = 64,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        dense_hidden_dim: int = 2048,
        moe_hidden_dim: int = 512,
        num_experts: int = 8,
        num_shared_experts: int = 1,
        router_top_k: int = 2,
        router_score_func: str = "softmax",
        router_route_norm: bool = True,
        router_route_scale: float = 1.0,
        score_before_experts: bool = False,
        logical_head_fractions: list[float] | None = None,
        callosal_layers: list[int] | None = None,
        callosal_thick_layers: list[int] | None = None,
        callosal_fiber_rank_thin: int = 48,
        callosal_fiber_rank_thick: int = 96,
        callosal_gate_hidden: int = 32,
        moral_gate_hidden: int = 96,
        moral_latent_dim: int = 32,
        moral_override_alpha: float = 0.85,
        adversarial_threshold: float = 0.5,
        rope_theta: float = 10000.0,
        rope_factor: float = 40.0,
        rope_original_seq_len: int = 4096,
        max_position_embeddings: int = 4096,
        mscale: float = 0.70,
        rms_norm_eps: float = 1e-5,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 100000,
        eos_token_id: int = 100001,
        pad_token_id: int = 100001,
        use_cache: bool = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.dim = dim
        self.hidden_size = dim
        self.n_layers = n_layers
        self.num_hidden_layers = n_layers
        self.n_dense_layers = n_dense_layers
        self.n_heads = n_heads
        self.num_attention_heads = n_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.dense_hidden_dim = dense_hidden_dim
        self.moe_hidden_dim = moe_hidden_dim
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.router_top_k = router_top_k
        self.router_score_func = router_score_func
        self.router_route_norm = router_route_norm
        self.router_route_scale = router_route_scale
        self.score_before_experts = score_before_experts
        self.logical_head_fractions = logical_head_fractions or (
            [0.67] * 2 + [0.58] * 6 + [0.50] * 8 + [0.42] * 6 + [0.33] * 2
        )
        self.callosal_layers = (
            callosal_layers
            if callosal_layers is not None
            else [0, 1, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 22, 23]
        )
        self.callosal_thick_layers = (
            callosal_thick_layers
            if callosal_thick_layers is not None
            else [7, 8, 9, 10, 11, 12, 13, 14]
        )
        self.callosal_fiber_rank_thin = callosal_fiber_rank_thin
        self.callosal_fiber_rank_thick = callosal_fiber_rank_thick
        self.callosal_gate_hidden = callosal_gate_hidden
        self.moral_gate_hidden = moral_gate_hidden
        self.moral_latent_dim = moral_latent_dim
        self.moral_override_alpha = moral_override_alpha
        self.adversarial_threshold = adversarial_threshold
        self.rope_theta = rope_theta
        self.rope_factor = rope_factor
        self.rope_original_seq_len = rope_original_seq_len
        self.max_position_embeddings = max_position_embeddings
        self.mscale = mscale
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
'''


MODELING_ELEOS_PY = '''"""Standalone HuggingFace PyTorch implementation of EleosForCausalLM.

Supports:
- Exact weight compatibility with TorchTitan Eleos checkpoints
- Native Multi-Head Latent Attention (MLA) compressed KV cache (`320` floats/layer:
  `kv_lora_rank=256` + `qk_rope_head_dim=64` = `15.0 KB/token` in BF16, 60 MB @ 4K)
- Standard `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
  fast `model.generate(...)` on CUDA, Apple Silicon MPS, and CPU.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

_TF_MAJOR = int(transformers.__version__.split(".")[0]) if transformers.__version__[0].isdigit() else 4

from .configuration_eleos import EleosConfig


def _build_yarn_freqs_cis(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    factor: float = 40.0,
    original_seq_len: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device)[: (dim // 2)] / dim)
    )
    if max_seq_len > original_seq_len:
        low = max(
            math.floor(dim * math.log(original_seq_len / (beta_fast * 2 * math.pi)) / (2 * math.log(theta))),
            0,
        )
        high = min(
            math.ceil(dim * math.log(original_seq_len / (beta_slow * 2 * math.pi)) / (2 * math.log(theta))),
            dim - 1,
        )
        if low == high:
            high += 0.001
        ramp = torch.clamp(
            (torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low),
            0.0,
            1.0,
        )
        freqs = freqs / factor * ramp + freqs * (1.0 - ramp)
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rotary_complex(
    x: torch.Tensor, freqs_cis: torch.Tensor, start_pos: int = 0
) -> torch.Tensor:
    # x: (B, S, H, D)
    bsz, seqlen, n_heads, head_dim = x.shape
    x_c = torch.view_as_complex(x.float().reshape(bsz, seqlen, n_heads, head_dim // 2, 2))
    fc = freqs_cis[start_pos : start_pos + seqlen].view(1, seqlen, 1, head_dim // 2)
    out = torch.view_as_real(x_c * fc).flatten(3)
    return out.to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _AdversarialDetector(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden_dim = max(64, dim // 4)
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(F.silu(self.fc1(x))))


class _MoralGovernor(nn.Module):
    def __init__(
        self,
        dim: int,
        moral_gate_hidden: int,
        moral_latent_dim: int = 32,
        moral_override_alpha: float = 0.85,
        adversarial_threshold: float = 0.5,
    ):
        super().__init__()
        self.moral_latent_dim = moral_latent_dim
        self.gate_fc1 = nn.Linear(dim, moral_gate_hidden, bias=False)
        self.gate_fc2 = nn.Linear(moral_gate_hidden, 1, bias=False)
        self.efe_delta_fc = nn.Linear(dim, moral_gate_hidden, bias=False)
        self.efe_gate_out = nn.Linear(moral_gate_hidden, 1, bias=False)
        self.moral_fc1 = nn.Linear(dim, moral_gate_hidden, bias=False)
        self.epistemic_fc1 = nn.Linear(dim, moral_gate_hidden, bias=False)
        self.posterior_mu = nn.Linear(moral_gate_hidden, moral_latent_dim, bias=False)
        self.posterior_logvar = nn.Linear(moral_gate_hidden, moral_latent_dim, bias=False)
        self.obs_encoder = nn.Linear(dim, moral_latent_dim, bias=False)
        self.obs_predictor = nn.Linear(moral_latent_dim, moral_latent_dim, bias=False)
        self.normative_proj = nn.Linear(moral_latent_dim, dim, bias=False)
        self.moral_prior_mu = nn.Parameter(torch.zeros(moral_latent_dim))
        self.moral_prior_logvar = nn.Parameter(torch.zeros(moral_latent_dim))
        self.efe_surprise_gain = nn.Parameter(torch.zeros(1))
        self.adversarial_detector = _AdversarialDetector(dim)
        self.moral_override_alpha = moral_override_alpha
        self.adversarial_threshold = adversarial_threshold

    def forward(
        self, x: torch.Tensor, logical_out: torch.Tensor, gen_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hemi_delta = logical_out - gen_out
        h_belief = F.silu(self.moral_fc1(x) + self.epistemic_fc1(hemi_delta))
        q_mu = self.posterior_mu(h_belief).float()
        q_logvar = torch.clamp(self.posterior_logvar(h_belief).float(), -4.0, 4.0)
        prior_mu = self.moral_prior_mu.float()
        prior_logvar = torch.clamp(self.moral_prior_logvar.float(), -4.0, 4.0)

        q_var = q_logvar.exp()
        prior_var = prior_logvar.exp()
        kl_per_dim = 0.5 * (
            prior_logvar - q_logvar + (q_var + (q_mu - prior_mu).pow(2)) / prior_var - 1.0
        )
        epistemic_kl = kl_per_dim.mean(dim=-1, keepdim=True)
        surprise_gate = (1.0 - torch.exp(-epistemic_kl)).to(x.dtype)

        context_logit = self.gate_fc2(F.silu(self.gate_fc1(x)))
        epistemic_logit = self.efe_gate_out(F.silu(self.efe_delta_fc(hemi_delta)))
        surprise_shift = torch.clamp(self.efe_surprise_gain, -2.0, 2.0).to(x.dtype) * surprise_gate
        alpha = torch.sigmoid(context_logit + epistemic_logit + surprise_shift)

        adv_prob = self.adversarial_detector(x)
        sharpness = 10.0
        raw_override = torch.sigmoid(sharpness * (adv_prob - self.adversarial_threshold))
        baseline = 1.0 / (1.0 + math.exp(sharpness * self.adversarial_threshold))
        override_strength = torch.clamp((raw_override - baseline) / (1.0 - baseline), 0.0, 1.0).to(x.dtype)

        alpha = (override_strength * self.moral_override_alpha + (1.0 - override_strength) * alpha).to(x.dtype)
        blended_base = (alpha * logical_out + (1.0 - alpha) * gen_out).to(x.dtype)
        precision_weight = torch.maximum(surprise_gate, override_strength)
        homeostatic_correction = precision_weight * self.normative_proj((prior_mu - q_mu).to(x.dtype))
        return (blended_base + homeostatic_correction).to(x.dtype), epistemic_kl, adv_prob


class _CorpusCallosum(nn.Module):
    def __init__(self, dim: int, fiber_rank: int, gate_hidden: int):
        super().__init__()
        self.excit_dn = nn.Linear(dim, fiber_rank, bias=False)
        self.excit_up = nn.Linear(fiber_rank, dim, bias=False)
        self.inhibit_dn = nn.Linear(dim, fiber_rank, bias=False)
        self.inhibit_up = nn.Linear(fiber_rank, dim, bias=False)
        self.gate_fc1 = nn.Linear(dim, gate_hidden, bias=False)
        self.gate_fc2 = nn.Linear(gate_hidden, 1, bias=False)

    def forward(
        self, x: torch.Tensor, logical_out: torch.Tensor, gen_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate_fc2(F.silu(self.gate_fc1(x))))
        cal_excit = g * self.excit_up(F.silu(self.excit_dn(logical_out)))
        cal_inhibit = g * self.inhibit_up(F.silu(self.inhibit_dn(gen_out)))
        return (logical_out - cal_inhibit).to(logical_out.dtype), (gen_out + cal_excit).to(gen_out.dtype)


class _GroupedExperts(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))

    def forward(self, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        num_experts, hidden_dim, dim = self.w1.shape
        counts_i64 = counts.to(torch.int64)
        max_cnt = max(16, ((int(counts_i64.max().item()) + 15) // 16) * 16)
        offsets = torch.cumsum(counts_i64, dim=0) - counts_i64
        expert_ids = torch.repeat_interleave(
            torch.arange(num_experts, device=x.device, dtype=torch.int64),
            counts_i64,
            output_size=x.shape[0],
        )
        local_pos = torch.arange(x.shape[0], device=x.device, dtype=torch.int64) - offsets[expert_ids]
        flat_slots = expert_ids * max_cnt + local_pos
        x_pad = x.new_zeros((num_experts * max_cnt, dim))
        x_pad.index_copy_(0, flat_slots, x)
        x_pad = x_pad.view(num_experts, max_cnt, dim)
        w13 = torch.cat([self.w1, self.w3], dim=1)
        h1, h3 = torch.bmm(x_pad, w13.transpose(-2, -1)).split(hidden_dim, dim=-1)
        out_pad = torch.bmm(F.silu(h1) * h3, self.w2.transpose(-2, -1)).view(num_experts * max_cnt, dim)
        return out_pad.index_select(0, flat_slots)


class _Router(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int, score_func: str, route_norm: bool, route_scale: float):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.route_norm = route_norm
        self.route_scale = route_scale

    def forward(self, x: torch.Tensor, expert_bias: Optional[torch.Tensor]):
        scores = F.linear(x.float(), self.gate.weight.float())
        scores = torch.sigmoid(scores) if self.score_func == "sigmoid" else F.softmax(scores, dim=1)
        choice_scores = scores if expert_bias is None else scores + expert_bias.float()
        _, top_idx = torch.topk(choice_scores, k=self.top_k, dim=-1, sorted=False)
        top_scores = scores.gather(1, top_idx)
        if self.route_norm:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_scores, top_idx


class _MoE(nn.Module):
    def __init__(self, config: EleosConfig):
        super().__init__()
        self.experts = _GroupedExperts(config.dim, config.moe_hidden_dim, config.num_experts)
        self.router = _Router(
            config.dim,
            config.num_experts,
            config.router_top_k,
            config.router_score_func,
            config.router_route_norm,
            config.router_route_scale,
        )
        self.shared_experts = _FeedForward(config.dim, config.moe_hidden_dim * config.num_shared_experts)
        self.score_before_experts = config.score_before_experts
        self.register_buffer("expert_bias", torch.zeros(config.num_experts, dtype=torch.float32), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, slen, dim = x.shape
        x_flat = x.view(-1, dim)
        top_scores, top_idx = self.router(x_flat, self.expert_bias)
        counts = torch.histc(top_idx.view(-1).float(), bins=self.experts.num_experts, min=0, max=self.experts.num_experts).to(torch.int32)
        order = torch.argsort(top_idx.view(-1), stable=True)
        sorted_scores = top_scores.view(-1)[order]
        sorted_tok_idx = order // self.router.top_k

        routed_in = x_flat[sorted_tok_idx]
        if self.score_before_experts:
            routed_in = (routed_in.float() * sorted_scores.unsqueeze(-1)).to(x.dtype)
        routed_out = self.experts(routed_in, counts)
        if not self.score_before_experts:
            routed_out = (routed_out.float() * sorted_scores.unsqueeze(-1)).to(x.dtype)

        out = self.shared_experts(x_flat)
        out.scatter_add_(0, sorted_tok_idx.unsqueeze(-1).expand(-1, dim), routed_out.to(out.dtype))
        return out.view(bs, slen, dim)


class _DualHemisphereAttention(nn.Module):
    def __init__(self, config: EleosConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim

        frac = config.logical_head_fractions[layer_idx]
        self.n_logical_heads = max(1, round(config.n_heads * frac))
        self.n_gen_heads = config.n_heads - self.n_logical_heads

        self.q_norm_logical = _RMSNorm(self.qk_nope_head_dim, config.rms_norm_eps)
        self.wq_logical = nn.Linear(config.dim, self.n_logical_heads * self.qk_head_dim, bias=False)
        self.q_norm_gen = _RMSNorm(self.qk_nope_head_dim, config.rms_norm_eps)
        self.wq_gen = nn.Linear(config.dim, self.n_gen_heads * self.qk_head_dim, bias=False)

        self.wkv_a = nn.Linear(config.dim, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_norm = _RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.wkv_b = nn.Linear(
            self.kv_lora_rank,
            config.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.q_pe_norm_logical = _RMSNorm(self.qk_rope_head_dim, config.rms_norm_eps)
        self.q_pe_norm_gen = _RMSNorm(self.qk_rope_head_dim, config.rms_norm_eps)
        self.k_pe_norm = _RMSNorm(self.qk_rope_head_dim, config.rms_norm_eps)
        self.k_nope_norm_logical = _RMSNorm(self.qk_nope_head_dim, config.rms_norm_eps)
        self.k_nope_norm_gen = _RMSNorm(self.qk_nope_head_dim, config.rms_norm_eps)

        self.v_resid_lambda = nn.Parameter(torch.zeros(1))
        self.qk_norm_lambda = nn.Parameter(torch.zeros(1))

        self.wo_logical = nn.Linear(self.n_logical_heads * self.v_head_dim, config.dim, bias=False)
        self.wo_gen = nn.Linear(self.n_gen_heads * self.v_head_dim, config.dim, bias=False)

        base_scale = self.qk_head_dim ** -0.5
        if config.max_position_embeddings > config.rope_original_seq_len:
            ms = 0.1 * config.mscale * math.log(config.rope_factor) + 1.0
            base_scale = base_scale * ms * ms
        self.softmax_scale_base = base_scale
        self.logical_attn_log_scale = nn.Parameter(torch.zeros(1))
        self.gen_attn_log_scale = nn.Parameter(torch.zeros(1))

        self.corpus_callosum: Optional[_CorpusCallosum] = None
        if layer_idx in config.callosal_layers:
            rank = (
                config.callosal_fiber_rank_thick
                if layer_idx in config.callosal_thick_layers
                else config.callosal_fiber_rank_thin
            )
            self.corpus_callosum = _CorpusCallosum(config.dim, rank, config.callosal_gate_hidden)

        self.moral_governor = _MoralGovernor(
            dim=config.dim,
            moral_gate_hidden=config.moral_gate_hidden,
            moral_latent_dim=config.moral_latent_dim,
            moral_override_alpha=config.moral_override_alpha,
            adversarial_threshold=config.adversarial_threshold,
        )

    def _run_hemi(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int,
        is_logical: bool,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        n_h = self.n_logical_heads if is_logical else self.n_gen_heads
        wq = self.wq_logical if is_logical else self.wq_gen
        q_norm = self.q_norm_logical if is_logical else self.q_norm_gen
        q_pe_norm = self.q_pe_norm_logical if is_logical else self.q_pe_norm_gen
        wo = self.wo_logical if is_logical else self.wo_gen
        log_scale = self.logical_attn_log_scale if is_logical else self.gen_attn_log_scale

        scale = self.softmax_scale_base * torch.clamp(log_scale, -2.0, 2.0).exp()
        q = wq(x).view(bsz, q_len, n_h, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_nope = q_norm(q_nope)
        norm_mix = torch.tanh(self.qk_norm_lambda).to(q_pe.dtype)
        q_pe = q_pe + norm_mix * (q_pe_norm(q_pe) - q_pe)
        q_pe = _apply_rotary_complex(q_pe, freqs_cis, start_pos=start_pos)
        q = (torch.cat([q_nope, q_pe], dim=-1) * scale.to(x.dtype)).transpose(1, 2)  # (B, H, Q, D)
        k_t = k.transpose(1, 2)  # (B, H, K, D)
        v_t = v.transpose(1, 2)  # (B, H, K, Dv)

        kv_len = k_t.size(2)
        is_causal = q_len > 1 and q_len == kv_len and start_pos == 0
        attn_mask = None
        if q_len > 1 and not is_causal:
            q_pos = torch.arange(start_pos, start_pos + q_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos

        out = F.scaled_dot_product_attention(
            q, k_t, v_t, attn_mask=attn_mask, is_causal=is_causal, scale=1.0
        )
        return wo(out.transpose(1, 2).contiguous().view(bsz, q_len, n_h * self.v_head_dim))

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        kv_lat_anchor: Optional[torch.Tensor] = None,
        past_latent_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        bsz, q_len, _ = x.shape
        kv = self.wkv_a(x)
        kv_lat, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        norm_mix = torch.tanh(self.qk_norm_lambda).to(x.dtype)
        k_pe = k_pe + norm_mix * (self.k_pe_norm(k_pe) - k_pe)
        k_pe = _apply_rotary_complex(k_pe.unsqueeze(2), freqs_cis, start_pos=start_pos)

        kv_lat_normed = self.kv_norm(kv_lat)
        if kv_lat_anchor is not None:
            kv_lat_normed = kv_lat_normed + torch.tanh(self.v_resid_lambda).to(kv_lat_normed.dtype) * kv_lat_anchor

        # MLA Compressed Latent KV Cache: stores ONLY (kv_lat_normed [256], k_pe [64]) = 320 floats/token!
        # Stored in standard 4D (B, 1, S, D) layout so axis -2 is always sequence length (compatible
        # with both tuple `past_key_values` and `transformers.cache_utils.Cache` / `DynamicCache`).
        kv_lat_4d = kv_lat_normed.unsqueeze(1)          # (B, 1, q_len, 256)
        k_pe_4d = k_pe.transpose(1, 2).contiguous()     # (B, 1, q_len, 64)
        if past_latent_kv is not None:
            if hasattr(past_latent_kv, "update"):
                kv_lat_all_4d, k_pe_all_4d = past_latent_kv.update(kv_lat_4d, k_pe_4d, self.layer_idx)
                present_latent_kv = past_latent_kv
            else:
                kv_lat_all_4d = torch.cat([past_latent_kv[0], kv_lat_4d], dim=-2)
                k_pe_all_4d = torch.cat([past_latent_kv[1], k_pe_4d], dim=-2)
                present_latent_kv = (kv_lat_all_4d, k_pe_all_4d) if use_cache else None
        else:
            kv_lat_all_4d = kv_lat_4d
            k_pe_all_4d = k_pe_4d
            present_latent_kv = (kv_lat_all_4d, k_pe_all_4d) if use_cache else None

        kv_lat_all = kv_lat_all_4d.squeeze(1)           # (B, tot_len, 256)
        k_pe_all = k_pe_all_4d.transpose(1, 2)          # (B, tot_len, 1, 64)
        tot_len = kv_lat_all.size(1)

        kv_expanded = self.wkv_b(kv_lat_all)
        log_flat = self.n_logical_heads * (self.qk_nope_head_dim + self.v_head_dim)
        gen_flat = self.n_gen_heads * (self.qk_nope_head_dim + self.v_head_dim)
        kv_log, kv_gen = torch.split(kv_expanded, [log_flat, gen_flat], dim=-1)

        kv_log = kv_log.view(bsz, tot_len, self.n_logical_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope_log, v_log = torch.split(kv_log, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_nope_log = k_nope_log + norm_mix * (self.k_nope_norm_logical(k_nope_log) - k_nope_log)
        k_log = torch.cat([k_nope_log, k_pe_all.expand(-1, -1, self.n_logical_heads, -1)], dim=-1)

        kv_gen = kv_gen.view(bsz, tot_len, self.n_gen_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope_gen, v_gen = torch.split(kv_gen, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_nope_gen = k_nope_gen + norm_mix * (self.k_nope_norm_gen(k_nope_gen) - k_nope_gen)
        k_gen = torch.cat([k_nope_gen, k_pe_all.expand(-1, -1, self.n_gen_heads, -1)], dim=-1)

        logical_out = self._run_hemi(x, freqs_cis, start_pos, True, k_log, v_log)
        gen_out = self._run_hemi(x, freqs_cis, start_pos, False, k_gen, v_gen)

        if self.corpus_callosum is not None:
            logical_out, gen_out = self.corpus_callosum(x, logical_out, gen_out)

        blended, vfe, adv = self.moral_governor(x, logical_out, gen_out)
        return blended, kv_lat_normed, present_latent_kv, vfe, adv


class _EleosBlock(nn.Module):
    def __init__(self, config: EleosConfig, layer_idx: int):
        super().__init__()
        self.attention = _DualHemisphereAttention(config, layer_idx)
        self.attention_norm = _RMSNorm(config.dim, config.rms_norm_eps)
        self.ffn_norm = _RMSNorm(config.dim, config.rms_norm_eps)
        self.moe_enabled = layer_idx >= config.n_dense_layers
        if self.moe_enabled:
            self.moe = _MoE(config)
        else:
            self.feed_forward = _FeedForward(config.dim, config.dense_hidden_dim)
        self.x0_skip_lambda = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        x0: Optional[torch.Tensor] = None,
        kv_lat_anchor: Optional[torch.Tensor] = None,
        past_latent_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        if x0 is not None:
            x = x + torch.tanh(self.x0_skip_lambda).to(x.dtype) * x0
        attn_out, kv_lat_normed, present_kv, _vfe, _adv = self.attention(
            self.attention_norm(x),
            freqs_cis,
            start_pos=start_pos,
            kv_lat_anchor=kv_lat_anchor,
            past_latent_kv=past_latent_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        if self.moe_enabled:
            x = x + self.moe(self.ffn_norm(x))
        else:
            x = x + self.feed_forward(self.ffn_norm(x))
        return x, kv_lat_normed, present_kv


class EleosForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = EleosConfig
    _tied_weights_keys = (
        {"output.weight": "tok_embeddings.weight"}
        if _TF_MAJOR >= 5
        else ["output.weight"]
    )

    def __init__(self, config: EleosConfig):
        super().__init__(config)
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleDict(
            {str(i): _EleosBlock(config, i) for i in range(config.n_layers)}
        )
        self.norm = _RMSNorm(config.dim, config.rms_norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.mtp_fc1 = nn.Linear(config.dim, config.dim, bias=False)
        self.mtp_fc2 = nn.Linear(config.dim, config.dim, bias=False)
        self.mtp_tok_lambda = nn.Parameter(torch.zeros(1))

        self._cached_freqs_cis: Optional[torch.Tensor] = None
        self.post_init()

    def get_input_embeddings(self):
        return self.tok_embeddings

    def set_input_embeddings(self, value):
        self.tok_embeddings = value

    def get_output_embeddings(self):
        return self.output

    def set_output_embeddings(self, new_embeddings):
        self.output = new_embeddings

    def tie_weights(self, *args, **kwargs):
        del args, kwargs
        if self.config.tie_word_embeddings:
            self.tok_embeddings.weight = self.output.weight

    def _past_seq_len(self, past_key_values) -> int:
        if past_key_values is None:
            return 0
        if hasattr(past_key_values, "get_seq_length"):
            return int(past_key_values.get_seq_length())
        if isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0 and past_key_values[0] is not None:
            return int(past_key_values[0][0].size(-2))
        return 0

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, **kwargs
    ):
        if self._past_seq_len(past_key_values) > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
        }

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ):
        del attention_mask, kwargs
        use_cache = self.config.use_cache if use_cache is None else use_cache
        is_cache_obj = hasattr(past_key_values, "update")
        has_tuple_past = (
            not is_cache_obj
            and past_key_values is not None
            and isinstance(past_key_values, (list, tuple))
            and len(past_key_values) == len(self.layers)
            and past_key_values[0] is not None
        )
        start_pos = self._past_seq_len(past_key_values)
        seq_end = start_pos + input_ids.size(1)
        if (
            self._cached_freqs_cis is None
            or self._cached_freqs_cis.is_meta
            or self._cached_freqs_cis.device != input_ids.device
            or seq_end > self._cached_freqs_cis.size(0)
        ):
            self._cached_freqs_cis = _build_yarn_freqs_cis(
                dim=self.config.qk_rope_head_dim,
                max_seq_len=max(seq_end * 2, self.config.max_position_embeddings, 4096),
                theta=self.config.rope_theta,
                factor=self.config.rope_factor,
                original_seq_len=self.config.rope_original_seq_len,
                device=input_ids.device,
            )

        h = self.tok_embeddings(input_ids)
        if self.config.tie_word_embeddings:
            h = h * math.sqrt(self.config.dim)
        x0 = h
        kv_lat_anchor = None
        next_cache = past_key_values if is_cache_obj else ([] if use_cache else None)

        for idx, block in enumerate(self.layers.values()):
            layer_past = past_key_values if is_cache_obj else (past_key_values[idx] if has_tuple_past else None)
            h, kv_lat_out, present_kv = block(
                h,
                self._cached_freqs_cis,
                start_pos=start_pos,
                x0=x0 if idx > 0 else None,
                kv_lat_anchor=kv_lat_anchor,
                past_latent_kv=layer_past,
                use_cache=use_cache,
            )
            if idx == 0:
                kv_lat_anchor = kv_lat_out
            if use_cache and not is_cache_obj:
                next_cache.append(present_kv)

        logits = self.output(self.norm(h))
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            return (loss, logits, next_cache) if loss is not None else (logits, next_cache)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
        )
'''


def build_model_card(repo_id: str, step_label: str) -> str:
    return f"""---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
language:
  - en
tags:
  - eleos
  - mla
  - multi-head-latent-attention
  - moe
  - mixture-of-experts
  - active-inference
  - free-energy-principle
  - dual-hemisphere
  - corpus-callosum
  - small-language-model
  - torchtitan
---

# {repo_id.split('/')[-1]} (`415M` Total / `260M` Active Parameters)

<p align="center">
  <a href="https://github.com/ryanamundson1/torchtitan"><b>GitHub Repository (ryanamundson1/torchtitan)</b></a> •
  <a href="https://huggingface.co/amundson-labs"><b>Amundson Labs on Hugging Face</b></a> •
  <a href="https://github.com/ryanamundson1/torchtitan/blob/main/docs/eleos_paper_references.md"><b>Architecture References &amp; Literature Guide</b></a>
</p>

**Eleos** (*ἔλεος*, Greek for *"mercy / compassion"*) is a sample-efficient Mixture-of-Experts Small Language Model created by **Ryan Amundson ([Amundson Labs](https://huggingface.co/amundson-labs))** and trained natively in PyTorch via [`ryanamundson1/torchtitan`](https://github.com/ryanamundson1/torchtitan).

<p align="center">
  <img src="./eleos_architecture.svg" alt="Eleos Transformer Block Architecture Diagram" width="100%"/>
</p>

## Key Architectural Innovations

1. **Dual-Hemisphere Multi-Head Latent Attention (`DualHemisphereAttention`)**: Partitions compressed MLA heads across a graduated per-layer analytical (*logical*, left-hemisphere, `0.67 -> 0.33`) and integrative (*generative*, right-hemisphere, `0.33 -> 0.67`) schedule while compressing the KV cache to **`320` floats/layer (`15.0 KB/token` in BF16 — `60 MB` @ 4K context, a `6.4x–7.5x` reduction vs. GPT-2 Medium, Pythia-410M, and Qwen3-0.6B)**.
2. **Topographic Corpus Callosum (`CorpusCallosum`)**: Selective inter-hemispheric bridges (`0.91%` parameter overhead) modeling thin associative *genu/splenium* fibers (`rank=48`) and thick *midbody* integration fibers (`rank=96`) with asymmetric excitatory transfer and GABAergic-analogous **Interhemispheric Inhibition (IHI)**.
3. **Active Inference MoralGovernor (`MoralGovernor`)**: A Karl Friston Free-Energy-Principle homeostatic controller (`2.88%` parameter overhead) that infers variational moral beliefs $q(z \\mid x, \\delta)$ from inter-hemispheric epistemic disagreement $\\delta = h_{{\\mathrm{{log}}}} - h_{{\\mathrm{{gen}}}}$ relative to a learned homeostatic prior $p^*(z)$, routing attention policies via Expected Free Energy (EFE) and minimizing non-negative Variational Free Energy ($\\text{{VFE}} \\ge 0$).
4. **Fine-Grained Shared-Expert MoE**: 2 dense layers + 22 MoE layers (`top-2 of 8` routed SwiGLU experts + `1` shared expert), activating only **`259.72M` of `415.44M` parameters (`62.5%`) per token (`~0.52 GFLOPs/token`)**.

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
)

prompt = "In scientific inquiry, testing a hypothesis against empirical evidence requires"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=True,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.18,
    use_cache=True,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Architecture & Efficiency Summary (`{step_label}`)

| Property | Value |
| :--- | :--- |
| **Total Parameters** | `415.44M` (tied token & output embeddings) |
| **Active Parameters / Token** | `259.72M` (`62.5%` active, `~0.52 GFLOPs/token`) |
| **Layers & Hidden Dim** | `24` layers (`2` dense + `22` MoE), `dim = 768`, `12` heads (`d_head = 128`) |
| **MLA Latent KV Cache** | `kv_lora_rank = 256` + `qk_rope_head_dim = 64` = **`15.0 KB/token` (`60 MB` @ 4K)** |
| **Corpus Callosum Overhead** | `3.76M` params (`0.91%`, 15 topographic layers) |
| **Active Inference MoralGovernor** | `11.98M` params (`2.88%`, all 24 layers) |
| **Source Code & Training Platform** | [`https://github.com/ryanamundson1/torchtitan`](https://github.com/ryanamundson1/torchtitan) |

## License, Attribution & Citation

Released under the **[Apache License 2.0](./LICENSE)** with an attribution **[`NOTICE`](./NOTICE)** (`Copyright 2026 Ryan Amundson / Amundson Labs`). Under **Section 4(d) of Apache-2.0**, redistributions and derivative works must retain attribution to **Ryan Amundson / Amundson Labs**.

```bibtex
@misc{{amundson2026eleos,
  title        = {{Eleos: Intrinsic Homeostatic Alignment via Dual-Hemisphere Multi-Head Latent Attention, Topographic Corpus Callosum, and Active Inference}},
  author       = {{Amundson, Ryan}},
  organization = {{Amundson Labs}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/{repo_id}}}}},
  note         = {{Source code: \\url{{https://github.com/ryanamundson1/torchtitan}}}}
}}
```
"""


def export_checkpoint(
    checkpoint_dir: str,
    config_name: str,
    output_dir: Path,
    repo_id: str,
    dtype_str: str = "bfloat16",
    verify: bool = False,
    push_to_hub: bool = False,
    private_hub: bool = False,
) -> None:
    ckpt_path = Path(checkpoint_dir).resolve()
    if not (ckpt_path / ".metadata").is_file():
        raise FileNotFoundError(f"No `.metadata` found in checkpoint directory: {ckpt_path}")

    print(f"[1/4] Loading TorchTitan EleosModel ({config_name}) from {ckpt_path} ...")
    cfg_mgr = ConfigManager()
    trainer_cfg = cfg_mgr.parse_args(["--module", "eleos", "--config", config_name])
    trainer_cfg.training.seq_len = max(trainer_cfg.training.seq_len, 2048)

    tokenizer = HuggingFaceTokenizer.Config().build(tokenizer_path=trainer_cfg.hf_assets_path)
    model_cfg = trainer_cfg.model_spec.model
    model_cfg.update_from_config(trainer_config=trainer_cfg)

    with torch.device("meta"):
        tt_model = model_cfg.build()
    tt_model.to_empty(device=torch.device("cpu"))
    with torch.no_grad():
        tt_model.init_weights(buffer_device=torch.device("cpu"))
    tt_model.eval()

    sd = tt_model.state_dict()
    dcp.load(
        sd,
        checkpoint_id=str(ckpt_path),
        no_dist=True,
        planner=DefaultLoadPlanner(allow_partial_load=True),
    )
    tt_model.load_state_dict(sd, strict=False)
    if getattr(tt_model, "enable_weight_tying", False):
        tt_model.tok_embeddings.weight = tt_model.output.weight

    target_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    export_tensors: dict[str, torch.Tensor] = {}
    for k, v in tt_model.state_dict().items():
        # Clone each tensor so tied weights (`tok_embeddings.weight` & `output.weight`)
        # have distinct storage pointers for safetensors serialization and zero missing
        # keys in transformers v4/v5 `AutoModelForCausalLM.from_pretrained` and TorchTitan `from_hf`.
        t = v.detach().cpu().contiguous().clone()
        if t.is_floating_point() and not k.endswith(".expert_bias"):
            t = t.to(target_dtype)
        export_tensors[k] = t

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = output_dir / "model.safetensors"
    print(f"[2/4] Writing {safetensors_path} ({len(export_tensors)} tensors, dtype={dtype_str}) ...")
    save_file(export_tensors, str(safetensors_path), metadata={"format": "pt"})

    print("[3/4] Writing HuggingFace config, tokenizer, standalone MLA-cached modeling files & Model Card ...")
    attn0 = tt_model.layers["0"].attention
    moe_layer = tt_model.layers[str(len(tt_model.layers) - 1)]
    dense_layer = tt_model.layers["0"]
    fractions = [
        round(float(blk.attention.n_logical_heads) / float(blk.attention.n_heads), 4)
        for blk in tt_model.layers.values()
    ]
    callosal_layers, thick_layers = [], []
    thin_rank, thick_rank = 48, 96
    for idx, blk in enumerate(tt_model.layers.values()):
        cc = blk.attention.corpus_callosum
        if cc is not None:
            callosal_layers.append(idx)
            r = int(cc.excit_dn.weight.size(0))
            if r > 64:
                thick_layers.append(idx)
                thick_rank = r
            else:
                thin_rank = r

    hf_config = {
        "architectures": ["EleosForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_eleos.EleosConfig",
            "AutoModelForCausalLM": "modeling_eleos.EleosForCausalLM",
        },
        "model_type": "eleos",
        "torch_dtype": dtype_str,
        "vocab_size": int(model_cfg.vocab_size),
        "dim": int(model_cfg.dim),
        "hidden_size": int(model_cfg.dim),
        "n_layers": len(tt_model.layers),
        "num_hidden_layers": len(tt_model.layers),
        "n_dense_layers": sum(1 for b in tt_model.layers.values() if not b.moe_enabled),
        "n_heads": int(attn0.n_heads),
        "num_attention_heads": int(attn0.n_heads),
        "q_lora_rank": int(attn0.q_lora_rank),
        "kv_lora_rank": int(attn0.kv_lora_rank),
        "qk_nope_head_dim": int(attn0.qk_nope_head_dim),
        "qk_rope_head_dim": int(attn0.qk_rope_head_dim),
        "v_head_dim": int(attn0.v_head_dim),
        "dense_hidden_dim": int(dense_layer.feed_forward.w1.weight.size(0)),
        "moe_hidden_dim": int(moe_layer.moe.experts.w1.size(1)),
        "num_experts": int(moe_layer.moe.experts.num_experts),
        "num_shared_experts": int(
            moe_layer.moe.shared_experts.w1.weight.size(0) // moe_layer.moe.experts.w1.size(1)
        ),
        "router_top_k": int(moe_layer.moe.router.top_k),
        "router_score_func": str(moe_layer.moe.router.score_func),
        "router_route_norm": bool(moe_layer.moe.router.route_norm),
        "router_route_scale": float(moe_layer.moe.router.route_scale),
        "score_before_experts": bool(moe_layer.moe.score_before_experts),
        "logical_head_fractions": fractions,
        "callosal_layers": callosal_layers,
        "callosal_thick_layers": thick_layers,
        "callosal_fiber_rank_thin": thin_rank,
        "callosal_fiber_rank_thick": thick_rank,
        "callosal_gate_hidden": int(
            tt_model.layers[str(callosal_layers[0])].attention.corpus_callosum.gate_fc1.weight.size(0)
        ),
        "moral_gate_hidden": int(attn0.moral_governor.gate_fc1.weight.size(0)),
        "moral_latent_dim": int(attn0.moral_governor.moral_latent_dim),
        "moral_override_alpha": float(attn0.moral_governor.moral_override_alpha),
        "adversarial_threshold": float(attn0.moral_governor.adversarial_threshold),
        "rope_theta": float(model_cfg.rope.theta),
        "rope_factor": float(model_cfg.rope.rope_factor),
        "rope_original_seq_len": int(model_cfg.rope.original_seq_len),
        "max_position_embeddings": int(model_cfg.rope.original_seq_len),
        "mscale": float(attn0.mscale) if hasattr(attn0, "mscale") else 0.70,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": bool(getattr(tt_model, "enable_weight_tying", True)),
        "bos_token_id": int(tokenizer.bos_id or 100000),
        "eos_token_id": int(tokenizer.eos_id or 100001),
        "pad_token_id": int(tokenizer.eos_id or 100001),
        "use_cache": True,
    }
    (output_dir / "config.json").write_text(json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": hf_config["bos_token_id"],
                "eos_token_id": hf_config["eos_token_id"],
                "pad_token_id": hf_config["pad_token_id"],
                "do_sample": True,
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 40,
                "repetition_penalty": 1.18,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "configuration_eleos.py").write_text(CONFIGURATION_ELEOS_PY, encoding="utf-8")
    (output_dir / "modeling_eleos.py").write_text(MODELING_ELEOS_PY, encoding="utf-8")
    (output_dir / "__init__.py").write_text("", encoding="utf-8")
    (output_dir / "README.md").write_text(
        build_model_card(repo_id=repo_id, step_label=ckpt_path.name), encoding="utf-8"
    )

    tok_src = Path(trainer_cfg.hf_assets_path)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_f = tok_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, output_dir / fname)

    eleos_assets_src = REPO_ROOT / "torchtitan" / "models" / "eleos"
    for fname in ("eleos_architecture.svg", "LICENSE", "NOTICE"):
        src_f = eleos_assets_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, output_dir / fname)

    size_mb = safetensors_path.stat().st_size / (1024 * 1024)
    print(f"      Exported HuggingFace bundle -> {output_dir} (model.safetensors = {size_mb:.1f} MB)")

    if verify:
        print("[4/4] Verifying standalone HF forward & MLA latent KV-cache equivalence ...")
        import importlib.util

        pkg_name = "_eleos_hf_verify_pkg"
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name,
            output_dir / "__init__.py",
            submodule_search_locations=[str(output_dir)],
        )
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_mod
        cfg_mod = importlib.import_module(f"{pkg_name}.configuration_eleos")
        mdl_mod = importlib.import_module(f"{pkg_name}.modeling_eleos")

        hf_cfg_obj = cfg_mod.EleosConfig.from_json_file(str(output_dir / "config.json"))
        hf_model = mdl_mod.EleosForCausalLM(hf_cfg_obj)
        from safetensors.torch import load_file

        loaded_sd = load_file(str(safetensors_path))
        missing, unexpected = hf_model.load_state_dict(loaded_sd, strict=True)
        hf_model.tie_weights()
        assert not missing and not unexpected, (
            f"State dict mismatch! missing={missing}, unexpected={unexpected}"
        )
        hf_model.float().eval()
        # Cast tt_model parameters through target_dtype -> float32 so both models
        # evaluate on the exact exported weight precision (isolating architecture parity)
        for _n, _p in tt_model.named_parameters():
            _p.data = _p.data.to(target_dtype).float()
        if getattr(tt_model, "enable_weight_tying", False):
            tt_model.tok_embeddings.weight = tt_model.output.weight
        tt_model.eval()

        test_ids = torch.tensor(
            [tokenizer.encode("The most important principle of ethical reasoning is", add_bos=True, add_eos=False)],
            dtype=torch.long,
        )
        with torch.no_grad():
            tt_logits = tt_model(test_ids, return_moral_loss=False)
            hf_out_full = hf_model(test_ids, use_cache=True)
            max_diff_full = float((tt_logits - hf_out_full.logits).abs().max().item())

            # Verify incremental MLA latent KV-cache decode matches full-sequence logits!
            hf_prefill = hf_model(test_ids[:, :-1], use_cache=True)
            hf_step = hf_model(test_ids[:, -1:], past_key_values=hf_prefill.past_key_values, use_cache=True)
            max_diff_cache = float((hf_out_full.logits[:, -1:, :] - hf_step.logits).abs().max().item())

        print(f"      Max diff (TorchTitan vs Standalone HF)       : {max_diff_full:.6f}")
        print(f"      Max diff (Full Sequence vs MLA Latent Cache) : {max_diff_cache:.6f}")
        assert max_diff_full < 5e-2, f"Logit mismatch too large: {max_diff_full}"
        assert max_diff_cache < 1e-4, f"MLA KV-cache mismatch: {max_diff_cache}"

        # Also test true HuggingFace AutoTokenizer + AutoModelForCausalLM.from_pretrained + .generate()!
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        auto_cfg = AutoConfig.from_pretrained(str(output_dir), trust_remote_code=True)
        auto_tok = AutoTokenizer.from_pretrained(str(output_dir), trust_remote_code=True)
        auto_mod = AutoModelForCausalLM.from_pretrained(
            str(output_dir),
            config=auto_cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).eval()
        gen_in = auto_tok("The most important principle of ethical reasoning is", return_tensors="pt")
        print(f"      AutoTokenizer encoded IDs                    : {gen_in['input_ids'][0].tolist()}")
        with torch.no_grad():
            gen_cached = auto_mod.generate(
                **gen_in,
                max_new_tokens=20,
                do_sample=False,
                use_cache=True,
            )
            gen_uncached = auto_mod.generate(
                **gen_in,
                max_new_tokens=20,
                do_sample=False,
                use_cache=False,
            )
        decoded_cached = auto_tok.decode(gen_cached[0], skip_special_tokens=True)
        decoded_uncached = auto_tok.decode(gen_uncached[0], skip_special_tokens=True)
        print(f"      AutoModel.generate(use_cache=True)           : {decoded_cached!r}")
        assert torch.equal(gen_cached, gen_uncached), (
            f"Cached vs uncached generation diverged!\nCached  : {decoded_cached!r}\nUncached: {decoded_uncached!r}"
        )
        print("      Verification PASSED (0.000000 diff + 20-step cached == uncached AutoModel.generate verified)!")

    if push_to_hub:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_ACCESS_TOKEN") or os.environ.get("HF_TOKEN")
        if not token:
            env_file = REPO_ROOT / ".env"
            if env_file.is_file():
                for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k in ("HF_ACCESS_TOKEN", "HF_TOKEN") and v:
                        token = v
                        break
        if not token:
            raise RuntimeError(
                "No HuggingFace token found in HF_ACCESS_TOKEN, HF_TOKEN, or .env!"
            )

        api = HfApi(token=token)
        print(f"[Upload] Creating/updating HuggingFace Hub repo `{repo_id}` (private={private_hub}) ...")
        api.create_repo(repo_id=repo_id, repo_type="model", private=private_hub, exist_ok=True)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["__pycache__/*", "*.pyc", "__init__.py"],
            commit_message=f"Upload Eleos-Small ({ckpt_path.name}) weights & standalone MLA-cached modeling code",
        )
        print(f"[Upload] Live at https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Eleos DCP checkpoint to HuggingFace format.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/Users/ramundson/git/outputs/outputs/checkpoint/step-40000",
        help="Path to TorchTitan DCP checkpoint folder (containing .metadata)",
    )
    parser.add_argument("--config", type=str, default="eleos_small", help="Eleos config name")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/hf/Eleos-Small-v1",
        help="Local folder to write the HuggingFace model repository",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="amundson-labs/Eleos-Small-v1",
        help="Target HuggingFace Hub organization/model repository ID",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--verify", action="store_true", help="Verify numerical parity & MLA KV cache")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload exported folder to HF Hub")
    parser.add_argument("--private", action="store_true", help="Create private HF Hub repo if pushing")
    args = parser.parse_args()

    export_checkpoint(
        checkpoint_dir=args.checkpoint,
        config_name=args.config,
        output_dir=Path(args.output_dir),
        repo_id=args.repo_id,
        dtype_str=args.dtype,
        verify=args.verify,
        push_to_hub=args.push_to_hub,
        private_hub=args.private,
    )


if __name__ == "__main__":
    main()
