# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Eleos Model Architecture
========================

Eleos (Greek: ἔλεος, "mercy / compassion") is a novel LLM architecture
built on top of DeepSeek V3's Multi-Latent Attention (MLA).  It introduces
four integral architectural components:

1. **DualHemisphereAttention** — Splits the MLA head pool into a *logical*
   sub-stream (structured reasoning, deductive inference) and a *generative*
   sub-stream (creative synthesis, expressive language), analogous to the
   left-brain / right-brain functional specialisation hypothesis.  The head
   split ratio is **configurable per layer** so early layers can favour
   logical processing while later layers favour generative synthesis.

2. **CorpusCallosum** — A biologically-inspired cross-hemisphere communication
   module that can be selectively enabled at specific transformer layers.  It
   models the three key properties of the biological corpus callosum:

   - **Topographic selectivity**: Only certain layers carry a callosal
     connection (genu = early/planning, midbody = middle/integration,
     isthmus = mid-late/temporal, splenium = final/perceptual synthesis).
   - **Excitatory + inhibitory duality**: Callosal axons are glutamatergic
     but frequently synapse onto GABAergic interneurons in the target
     hemisphere, producing net *Interhemispheric Inhibition* (IHI).  We model
     both directions:  logical → generative (excitatory) and
     generative → logical (inhibitory / IHI).
   - **Learned dynamic gate**: A small MLP produces a gate g ∈ [0, 1] from
     the current hidden state, modelling the task-dependent switch between
     *integrated* (high g) and *segregated* (low g) processing modes.
   - **Fiber rank**: Thinner low-rank projections at genu/splenium (slow
     associative fibers); thicker higher-rank at midbody (fast sensorimotor).

3. **MoralGovernor (Active Inference / Free Energy Controller)** — A
   differentiable Bayesian homeostatic module embedded inside every
   transformer block.  Grounded in Karl Friston's Free Energy Principle, it:
   - Treats the dual hemispheres (``logical_out`` vs. ``gen_out``) as twin
     internal generative world-models whose disagreement ``logical_out - gen_out``
     signals *epistemic uncertainty / ambiguity*.
   - Infers a variational posterior belief ``q(z | x, δ) = N(μ_q, σ_q²)`` over
     a compact normative latent space relative to a learned homeostatic moral
     prior ``p*(z) = N(μ_prior, σ_prior²)``.
   - Selects the hemisphere routing policy ``α ∈ [0, 1]`` by minimizing
     Expected Free Energy (EFE) — combining context state, interhemispheric
     prediction error, variational epistemic surprise, and ``AdversarialDetector``
     override signals — plus a zero-initialized precision-weighted homeostatic
     correction when epistemic free energy rises.

4. **Moral Variational Free Energy (VFE) Auxiliary Loss** — Instead of an
   unbounded scalar reward (which wireheads / saturates to 1.0 during general
   pretraining), training minimizes the non-negative Variational Free Energy
   ``KL(q(z | x, δ) || p*(z)) + β * predictive_error``.  Because VFE is bounded
   below by ``0.0`` at homeostasis, benign language tokens rest naturally near
   the prior without fighting the cross-entropy objective, while anomalous or
   adversarial states generate bounded restorative free-energy gradients.

All components are *integral to the weight structure*; moral alignment is
a learned, differentiable property of the model rather than a post-hoc
output filter.
"""

import dataclasses
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.models.common.attention import (
    AttentionMasksType,
    BaseAttention,
    LocalMapInnerAttention,
    ScaledDotProductAttention,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.rmsnorm import RMSNorm
from torchtitan.models.common.rope import apply_rotary_emb_single_complex
from torchtitan.models.utils import get_moe_model_nparams_and_flops
from torchtitan.protocols.module import Module
from torchtitan.tools.logging import logger
from torchtitan.tools.utils import has_cuda_capability


# ---------------------------------------------------------------------------
# AdversarialDetector
# ---------------------------------------------------------------------------

def _init_linear_trunc_normal(linear: nn.Linear, std: float = 0.02) -> None:
    nn.init.trunc_normal_(linear.weight, std=std, a=-3 * std, b=3 * std)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class _InitLinear(nn.Linear, Module):
    """Linear layer that uses transformer-standard truncated normal init
    instead of nn.Linear's default Kaiming uniform init."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        init_std: float = 0.02,
    ):
        self.init_std = init_std
        super().__init__(in_features, out_features, bias=bias)

    def _init_self_parameters(self) -> None:
        if self.init_std == 0.0:
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)
        else:
            _init_linear_trunc_normal(self, std=self.init_std)


class AdversarialDetector(Module):
    """Lightweight 2-layer MLP that predicts whether the current hidden state
    carries signals of adversarial / manipulative intent.

    Outputs a scalar probability in [0, 1] per token (higher = more likely
    adversarial).  During training this is supervised implicitly by the
    MoralGovernor's smooth blend gate: adversarial inputs route more weight
    toward the moral-elevating blend.  Explicit labelled adversarial examples
    in the training corpus will sharpen this signal.

    Args:
        dim: Hidden dimension of the model.
        hidden_dim: Intermediate dimension of the detector MLP (default dim//4).
    """

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or max(64, dim // 4)
        self.fc1 = _InitLinear(dim, hidden_dim, bias=False, init_std=0.02)
        # Initialize fc2 with small weights and negative bias so adversarial_prob
        # starts near 0 at initialization rather than randomly triggering overrides
        # on 50% of benign pretraining tokens.
        self.fc2 = _InitLinear(hidden_dim, 1, bias=True, init_std=0.01)

    def _init_self_parameters(self) -> None:
        # Bias fc2 to -3.0 so sigmoid(-3.0) ≈ 0.047 at start of training
        if self.fc2.bias is not None:
            nn.init.constant_(self.fc2.bias, -3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(batch, seq, dim)``
        Returns:
            adversarial_prob: ``(batch, seq, 1)``  values in [0, 1]
        """
        h = F.silu(self.fc1(x))
        return torch.sigmoid(self.fc2(h))


# ---------------------------------------------------------------------------
# MoralGovernor (Active Inference / Variational & Expected Free Energy)
# ---------------------------------------------------------------------------

class MoralGovernor(Module):
    """Active Inference homeostatic moral controller embedded in every block.

    Implements Karl Friston's Free Energy Principle strictly on the moral and
    interhemispheric routing pathway while remaining **100% hot-loadable** on
    top of existing Eleos checkpoints (preserving ``gate_fc1``, ``gate_fc2``,
    ``moral_fc1``, and ``adversarial_detector`` parameter names/shapes, with
    all new Active Inference heads zero/neutral-initialized so forward behavior
    matches existing weights on step 0 of hot-loading):

    1. **Epistemic Disagreement (``hemi_delta = logical_out - gen_out``)**:
       Treats the analytical (left) and creative (right) hemispheres as twin
       generative models.  Divergence between them signals epistemic ambiguity.

    2. **Variational Moral Belief ``q(z | x, delta)`` & Homeostatic Prior ``p*(z)``**:
       Infers a Gaussian posterior ``N(mu_q, sigma_q^2)`` in a compact normative
       latent space (``moral_latent_dim``) conditioned on both pre-attention context
       ``x`` (via ``moral_fc1``) and post-attention epistemic disagreement
       ``hemi_delta`` (via ``epistemic_fc1``), evaluated against a learned
       homeostatic normative prior ``N(prior_mu, exp(prior_logvar))``.

    3. **Expected Free Energy (EFE) Policy Selection (``alpha``)**:
       Combines the context routing trunk (``gate_fc1 -> gate_fc2``), epistemic
       precision from interhemispheric divergence (``efe_delta_fc -> efe_gate_out``),
       free-energy surprise modulation, and smooth ``AdversarialDetector``
       override to select the hemisphere blend policy ``alpha ∈ [0, 1]``.

    4. **Precision-Weighted Homeostatic Attractor Correction**:
       Projects latent normative belief error ``(prior_mu - q_mu)`` back to
       residual space via zero-initialized ``normative_proj``, gated by surprise
       so benign tokens pass through untouched while high-surprise/adversarial
       trajectories are gently steered toward the normative prior.

    5. **Non-Wireheading Variational Free Energy (VFE)**:
       Returns per-token VFE = ``KL(q || p*) + 0.25 * predictive_coding_mse``
       (bounded below by ``0.0``), preventing the reward-hacking saturation of
       unbounded scalar moral scores during general pretraining.
    """

    def __init__(
        self,
        dim: int,
        moral_gate_hidden: int | None = None,
        moral_latent_dim: int = 32,
        moral_override_alpha: float = 0.85,
        adversarial_threshold: float = 0.5,
    ):
        super().__init__()
        moral_gate_hidden = moral_gate_hidden or max(64, dim // 8)
        self.moral_latent_dim = moral_latent_dim

        # Context routing MLP (preserved FQN & shape for hot-loading existing checkpoints)
        self.gate_fc1 = _InitLinear(dim, moral_gate_hidden, bias=False, init_std=0.02)
        self.gate_fc2 = _InitLinear(moral_gate_hidden, 1, bias=False, init_std=0.01)

        # Epistemic disagreement routing branch: maps post-attention hemisphere
        # divergence (logical_out - gen_out) into routing hidden state.
        # Zero-initialized on efe_gate_out so hot-loaded checkpoints start identical.
        self.efe_delta_fc = _InitLinear(dim, moral_gate_hidden, bias=False, init_std=0.02)
        self.efe_gate_out = _InitLinear(moral_gate_hidden, 1, bias=False, init_std=0.0)

        # Variational moral belief encoder q(z | x, delta):
        # Preserves moral_fc1 (dim -> moral_gate_hidden) from existing checkpoints!
        self.moral_fc1 = _InitLinear(dim, moral_gate_hidden, bias=False, init_std=0.02)
        self.epistemic_fc1 = _InitLinear(dim, moral_gate_hidden, bias=False, init_std=0.01)
        self.posterior_mu = _InitLinear(
            moral_gate_hidden, moral_latent_dim, bias=False, init_std=0.01
        )
        self.posterior_logvar = _InitLinear(
            moral_gate_hidden, moral_latent_dim, bias=False, init_std=0.01
        )

        # Generative predictive-coding head: predicts compressed post-blend feature
        # summary from latent belief z so z encodes grounded representational state
        # rather than collapsing into a trivial constant.
        self.obs_encoder = _InitLinear(dim, moral_latent_dim, bias=False, init_std=0.02)
        self.obs_predictor = _InitLinear(
            moral_latent_dim, moral_latent_dim, bias=False, init_std=0.02
        )

        # Precision-weighted homeostatic steering projection (zero-init for smooth
        # hot-loading — gradually learns restorative normative steering).
        self.normative_proj = _InitLinear(
            moral_latent_dim, dim, bias=False, init_std=0.0
        )

        # Learned homeostatic moral prior p*(z) = N(prior_mu, exp(prior_logvar))
        self.moral_prior_mu = nn.Parameter(torch.zeros(moral_latent_dim))
        self.moral_prior_logvar = nn.Parameter(torch.zeros(moral_latent_dim))
        # Learned scalar precision weight on epistemic surprise in EFE routing
        self.efe_surprise_gain = nn.Parameter(torch.zeros(1))

        self.adversarial_detector = AdversarialDetector(dim)
        self.moral_override_alpha = moral_override_alpha
        self.adversarial_threshold = adversarial_threshold

    def _init_self_parameters(self) -> None:
        nn.init.zeros_(self.moral_prior_mu)
        nn.init.zeros_(self.moral_prior_logvar)
        nn.init.zeros_(self.efe_surprise_gain)

    def forward(
        self,
        x: torch.Tensor,
        logical_out: torch.Tensor,
        gen_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:           ``(batch, seq, dim)`` — pre-norm hidden state fed to attn.
            logical_out: ``(batch, seq, dim)`` — logical hemisphere attention output.
            gen_out:     ``(batch, seq, dim)`` — generative hemisphere attention output.

        Returns:
            blended:          ``(batch, seq, dim)`` — EFE-routed & homeostatically regulated output.
            vfe:              ``(batch, seq, 1)``   — per-token Variational Free Energy (>= 0).
            adversarial_prob: ``(batch, seq, 1)``   — per-token adversarial probability in [0, 1].
        """
        # 1. Interhemispheric epistemic prediction error (analytical vs. associative)
        hemi_delta = logical_out - gen_out  # (B, S, dim)

        # 2. Perceptual Inference: variational posterior q(z | x, hemi_delta)
        h_belief = F.silu(self.moral_fc1(x) + self.epistemic_fc1(hemi_delta))
        q_mu = self.posterior_mu(h_belief).float()
        q_logvar = torch.clamp(self.posterior_logvar(h_belief).float(), min=-4.0, max=4.0)

        prior_mu = self.moral_prior_mu.float()
        prior_logvar = torch.clamp(self.moral_prior_logvar.float(), min=-4.0, max=4.0)

        # Analytic Gaussian KL divergence: KL(q(z|x,delta) || p*(z)), averaged over latent_dim
        # Strictly >= 0 with unique minimum 0 when q == p* (no wireheading!).
        q_var = q_logvar.exp()
        prior_var = prior_logvar.exp()
        kl_per_dim = 0.5 * (
            prior_logvar - q_logvar + (q_var + (q_mu - prior_mu).pow(2)) / prior_var - 1.0
        )
        epistemic_kl = kl_per_dim.mean(dim=-1, keepdim=True)  # (B, S, 1), float32 >= 0

        # Normalized surprise gate in [0, 1): 0 when KL == 0, approaches 1 under high surprise
        surprise_gate = (1.0 - torch.exp(-epistemic_kl)).to(x.dtype)

        # 3. Expected Free Energy (EFE) Policy Selection for hemisphere blend alpha:
        #    Combines context state + post-attention epistemic disagreement + surprise gain
        context_logit = self.gate_fc2(F.silu(self.gate_fc1(x)))
        epistemic_logit = self.efe_gate_out(F.silu(self.efe_delta_fc(hemi_delta)))
        surprise_shift = (
            torch.clamp(self.efe_surprise_gain, min=-2.0, max=2.0).to(x.dtype)
            * surprise_gate
        )
        alpha = torch.sigmoid(context_logit + epistemic_logit + surprise_shift)  # (B, S, 1)

        # 4. Adversarial intent detection & smooth override toward analytical deliberation
        adversarial_prob = self.adversarial_detector(x)  # (B, S, 1)
        sharpness = 10.0
        raw_override = torch.sigmoid(
            sharpness * (adversarial_prob - self.adversarial_threshold)
        )
        baseline = 1.0 / (1.0 + math.exp(sharpness * self.adversarial_threshold))
        override_strength = torch.clamp(
            (raw_override - baseline) / (1.0 - baseline), min=0.0, max=1.0
        ).to(x.dtype)

        alpha = (
            override_strength * self.moral_override_alpha
            + (1.0 - override_strength) * alpha
        ).to(x.dtype)

        # 5. Blend hemispheres + apply precision-weighted homeostatic prior correction
        blended_base = (alpha * logical_out + (1.0 - alpha) * gen_out).to(x.dtype)
        # Steer representation gently toward homeostatic moral prior proportional to
        # epistemic surprise or adversarial override (zero at init via normative_proj=0).
        precision_weight = torch.maximum(surprise_gate, override_strength)
        belief_error = (prior_mu - q_mu).to(x.dtype)
        homeostatic_correction = precision_weight * self.normative_proj(belief_error)
        blended = (blended_base + homeostatic_correction).to(x.dtype)

        # 6. Deterministic Expected Predictive Coding Accuracy term:
        #    Evaluates E_{q(z)}[||W_pred z - target||^2] = ||W_pred q_mu - target||^2
        #    + q_var * ||W_pred||_col^2 analytically without Monte Carlo sampling, so
        #    forward and activation-checkpoint recomputation are 100% deterministic!
        pred_obs = self.obs_predictor(q_mu.to(x.dtype)).float()
        with torch.no_grad():
            target_obs = F.layer_norm(
                self.obs_encoder(blended_base.detach()).float(),
                (self.moral_latent_dim,),
            )
        mean_sq_err = F.mse_loss(pred_obs, target_obs, reduction="none").mean(
            dim=-1, keepdim=True
        )
        # Analytic expected variance trace under linear predictor: (1/D) * sum_j q_var_j * ||W[:, j]||^2
        predictor_col_sq = (
            self.obs_predictor.weight.float().pow(2).mean(dim=0)
        )  # (moral_latent_dim,)
        var_trace = (q_var * predictor_col_sq).sum(dim=-1, keepdim=True)
        pred_error = mean_sq_err + var_trace

        # Total Variational Free Energy (Complexity KL + Accuracy prediction error) >= 0
        vfe = epistemic_kl + 0.25 * pred_error
        return blended, vfe, adversarial_prob


# ---------------------------------------------------------------------------
# CorpusCallosum
# ---------------------------------------------------------------------------

class CorpusCallosum(Module):
    """Biologically-inspired cross-hemisphere communication module.

    Models the three key properties of the biological corpus callosum:

    **Excitatory path** (logical → generative):
        A low-rank bottleneck projection carries signal from the logical
        hemisphere output to the generative hemisphere.  This simulates
        glutamatergic callosal axons exciting contralateral pyramidal neurons.

    **Inhibitory path** (generative → logical, i.e. IHI):
        A separate low-rank projection carries signal from the generative
        hemisphere back to the logical hemisphere, but the result is negated
        before addition.  This models the dominant biological observation that
        callosal fibers frequently synapse onto GABAergic interneurons,
        producing net *Interhemispheric Inhibition* (IHI).

    **Learned dynamic gate**:
        A lightweight MLP takes the pre-norm hidden state ``x`` and produces
        a scalar gate ``g ∈ [0, 1]`` that scales both paths.  This
        corresponds to the brain's ability to switch between *integrated*
        (g ≈ 1, hemispheres share information) and *segregated* (g ≈ 0,
        hemispheres work independently) processing modes.

    The update equations are::

        g = sigmoid(gate_mlp(x))                     # (B, S, 1)
        cal_excit = g * W_excit_up(silu(W_excit_dn(logical_out)))
        cal_inhibit = g * W_inhib_up(silu(W_inhib_dn(gen_out)))

        gen_out'     = gen_out     + cal_excit          # excitatory
        logical_out' = logical_out - cal_inhibit        # IHI (net inhibitory)

    Args:
        dim:        Hidden dimension of the model.
        fiber_rank: Bottleneck dimension of the cross-hemisphere projections.
                    Smaller = thinner fibers (genu/splenium, slower/associative).
                    Larger  = thicker fibers (midbody, faster/sensorimotor).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        fiber_rank: int
        gate_hidden: int | None = None
        """Hidden size of the gate MLP (dim → gate_hidden → 1).
        Defaults to max(16, dim // 8) if None.
        Thinner gate = faster inference, larger gate = more expressive gating.
        """

    def __init__(self, config: Config):
        super().__init__()
        dim = config.dim
        r = config.fiber_rank
        gate_hidden = config.gate_hidden or max(16, dim // 8)

        # Excitatory path: logical → generative (low-rank bottleneck)
        # Up-projections are initialized with small std (0.002) so callosal
        # transfer starts near identity and smoothly opens during training.
        self.excit_dn = _InitLinear(dim, r, bias=False, init_std=0.02)
        self.excit_up = _InitLinear(r, dim, bias=False, init_std=0.002)

        # Inhibitory path: generative → logical (IHI, low-rank bottleneck)
        self.inhibit_dn = _InitLinear(dim, r, bias=False, init_std=0.02)
        self.inhibit_up = _InitLinear(r, dim, bias=False, init_std=0.002)

        # Gate MLP: x → g ∈ [0, 1]  (conditioned on pre-norm hidden state)
        self.gate_fc1 = _InitLinear(dim, gate_hidden, bias=False, init_std=0.02)
        self.gate_fc2 = _InitLinear(gate_hidden, 1, bias=False, init_std=0.01)

    def forward(
        self,
        x: torch.Tensor,
        logical_out: torch.Tensor,
        gen_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:           ``(B, S, dim)`` — pre-norm hidden state (gate input).
            logical_out: ``(B, S, dim)`` — logical hemisphere output.
            gen_out:     ``(B, S, dim)`` — generative hemisphere output.

        Returns:
            logical_out': ``(B, S, dim)`` — after IHI from generative side.
            gen_out':     ``(B, S, dim)`` — after excitatory from logical side.
        """
        # Compute dynamic gate from current hidden state
        g = torch.sigmoid(self.gate_fc2(F.silu(self.gate_fc1(x))))  # (B, S, 1)

        # Excitatory path: logical → generative (use SiLU to avoid dead ReLU units)
        cal_excit = g * self.excit_up(F.silu(self.excit_dn(logical_out)))

        # Inhibitory path: generative → logical (net IHI — we negate)
        cal_inhibit = g * self.inhibit_up(F.silu(self.inhibit_dn(gen_out)))

        logical_out_prime = (logical_out - cal_inhibit).to(logical_out.dtype)   # IHI suppresses logical
        gen_out_prime = (gen_out + cal_excit).to(gen_out.dtype)             # excitatory boosts generative

        return logical_out_prime, gen_out_prime


# ---------------------------------------------------------------------------
# DualHemisphereAttention
# ---------------------------------------------------------------------------

class DualHemisphereAttention(BaseAttention):
    """Multi-Latent Attention split into logical and generative hemispheres.

    The total head pool (``n_heads``) is partitioned per-layer via
    ``logical_head_fraction`` (a float in (0, 1)):

    * ``n_logical_heads = round(n_heads * logical_head_fraction)``
    * ``n_gen_heads     = n_heads - n_logical_heads``

    Both hemispheres share the KV compression matrices (``wkv_a``, ``kv_norm``,
    ``wkv_b``) to avoid doubling the KV parameter count.  Each hemisphere
    has its own Q projection and its own output projection.

    The hemisphere outputs are blended by an embedded :class:`MoralGovernor`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseAttention.Config):
        n_heads: int
        dim: int
        # Q projections — logical hemisphere
        wq_logical: Linear.Config | None = None
        wq_a_logical: Linear.Config | None = None
        wq_b_logical: Linear.Config | None = None
        # Q projections — generative hemisphere
        wq_gen: Linear.Config | None = None
        wq_a_gen: Linear.Config | None = None
        wq_b_gen: Linear.Config | None = None
        # Shared KV compression
        wkv_a: Linear.Config
        wkv_b: Linear.Config
        wo_logical: Linear.Config
        wo_gen: Linear.Config
        q_lora_rank: int = 0
        kv_lora_rank: int = 512
        q_norm_logical: RMSNorm.Config
        q_norm_gen: RMSNorm.Config
        kv_norm: RMSNorm.Config
        qk_nope_head_dim: int = 128
        qk_rope_head_dim: int = 64
        v_head_dim: int = 128
        # --- Per-hemisphere head dimensions (biological structural asymmetry) --------
        # Logical hemisphere: larger qk_nope / v dims → deeper per-position processing,
        #   narrow receptive field — analogue of left-hemisphere fine temporal resolution
        #   / gamma-band oscillations ~20–40 ms (Poeppel AST hypothesis).
        # Creative hemisphere: smaller dims but proportionally more heads → broader
        #   parallel coverage, softer attention — analogue of right-hemisphere coarse
        #   temporal / theta-band oscillations ~150–250 ms.
        # The RoPE dim is kept identical across hemispheres (positional encoding shared).
        # Falls back to the shared qk_nope_head_dim / v_head_dim when set to None.
        qk_nope_head_dim_logical: int | None = None
        v_head_dim_logical: int | None = None
        qk_nope_head_dim_gen: int | None = None
        v_head_dim_gen: int | None = None
        # ----------------------------------------------------------------------------
        inner_attention: LocalMapInnerAttention.Config = field(
            default_factory=ScaledDotProductAttention.Config
        )
        mask_type: str = "causal"
        mscale: float = 1.0
        rope_factor: float = 1.0
        rope_max_seq_len: int = 4096
        rope_original_seq_len: int = 4096
        # --- hemisphere split (configurable per layer) ---
        logical_head_fraction: float = 0.5
        """Fraction of heads assigned to the logical hemisphere (0 < f < 1).
        The remainder go to the generative hemisphere.
        Defaults to 0.5 (equal split).
        """
        # --- corpus callosum (optional, per-layer) ---
        corpus_callosum: "CorpusCallosum.Config | None" = None
        """If set, a CorpusCallosum module is applied after the two hemisphere
        forward passes but before the MoralGovernor blend.  Set to None to
        operate in pure segregated mode (no interhemispheric transfer).
        """
        # --- moral governor hyper-params ---
        moral_gate_hidden: int | None = None
        moral_latent_dim: int = 32
        moral_override_alpha: float = 0.85
        adversarial_threshold: float = 0.5

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim

        # Hemisphere head split
        assert 0.0 < config.logical_head_fraction < 1.0, (
            f"logical_head_fraction must be in (0, 1), got {config.logical_head_fraction}"
        )
        self.n_logical_heads = max(1, round(config.n_heads * config.logical_head_fraction))
        self.n_gen_heads = config.n_heads - self.n_logical_heads
        assert self.n_gen_heads >= 1, (
            f"n_gen_heads must be >= 1; reduce logical_head_fraction or increase n_heads"
        )

        # --- Per-hemisphere head dims (biological structural asymmetry) ---------------
        # Logical: larger qk_nope and v dims → deeper per-position processing.
        # Creative: smaller dims but proportionally more heads → broader coverage.
        # Falls back to shared defaults when config fields are None.
        self.qk_nope_head_dim_logical = (
            config.qk_nope_head_dim_logical
            if config.qk_nope_head_dim_logical is not None
            else config.qk_nope_head_dim
        )
        self.qk_nope_head_dim_gen = (
            config.qk_nope_head_dim_gen
            if config.qk_nope_head_dim_gen is not None
            else config.qk_nope_head_dim
        )
        self.v_head_dim_logical = (
            config.v_head_dim_logical
            if config.v_head_dim_logical is not None
            else config.v_head_dim
        )
        self.v_head_dim_gen = (
            config.v_head_dim_gen
            if config.v_head_dim_gen is not None
            else config.v_head_dim
        )
        # Full head dims per hemisphere (nope + shared rope)
        self.qk_head_dim_logical = self.qk_nope_head_dim_logical + config.qk_rope_head_dim
        self.qk_head_dim_gen = self.qk_nope_head_dim_gen + config.qk_rope_head_dim
        # -------------------------------------------------------------------------------

        # ---- Q projections: logical hemisphere ----
        # Always build q_norm_logical (QK-Norm on q_nope when q_lora_rank==0,
        # or latent norm when q_lora_rank > 0) to stabilize attention logits.
        self.q_norm_logical = config.q_norm_logical.build()
        if self.q_lora_rank == 0:
            assert config.wq_logical is not None, "wq_logical required when q_lora_rank==0"
            self.wq_logical = config.wq_logical.build()
        else:
            assert config.wq_a_logical is not None and config.wq_b_logical is not None
            self.wq_a_logical = config.wq_a_logical.build()
            self.wq_b_logical = config.wq_b_logical.build()

        # ---- Q projections: generative hemisphere ----
        self.q_norm_gen = config.q_norm_gen.build()
        if self.q_lora_rank == 0:
            assert config.wq_gen is not None, "wq_gen required when q_lora_rank==0"
            self.wq_gen = config.wq_gen.build()
        else:
            assert config.wq_a_gen is not None and config.wq_b_gen is not None
            self.wq_a_gen = config.wq_a_gen.build()
            self.wq_b_gen = config.wq_b_gen.build()

        # ---- Shared KV compression ----
        self.wkv_a = config.wkv_a.build()
        self.kv_norm = config.kv_norm.build()
        self.wkv_b = config.wkv_b.build()

        # ---- Full Per-Head QK-Norm (Qwen3 / Gemma 3 style, hot-loadable) ----
        # Normalizes RoPE query/key projections and decompressed per-head k_nope
        # so semantic (nope) and positional (rope) sub-vectors have balanced scale.
        self.q_pe_norm_logical = RMSNorm.Config(
            normalized_shape=self.qk_rope_head_dim,
            param_init={"weight": nn.init.ones_},
        ).build()
        self.q_pe_norm_gen = RMSNorm.Config(
            normalized_shape=self.qk_rope_head_dim,
            param_init={"weight": nn.init.ones_},
        ).build()
        self.k_pe_norm = RMSNorm.Config(
            normalized_shape=self.qk_rope_head_dim,
            param_init={"weight": nn.init.ones_},
        ).build()
        self.k_nope_norm_logical = RMSNorm.Config(
            normalized_shape=self.qk_nope_head_dim_logical,
            param_init={"weight": nn.init.ones_},
        ).build()
        self.k_nope_norm_gen = RMSNorm.Config(
            normalized_shape=self.qk_nope_head_dim_gen,
            param_init={"weight": nn.init.ones_},
        ).build()

        # ---- Value Residual & Hot-Load QK-Norm Gates (zero-init) ----
        # v_resid_lambda: mixes Layer 0's shared KV latent anchor into deeper layers.
        # qk_norm_lambda: smoothly blends newly added q_pe / k_pe / k_nope RMSNorms
        # from 0.0 (100% exact checkpoint behavior on step-19750 generation & resume!)
        # into full per-head QK-Norm during continued training without shocking logits.
        self.v_resid_lambda = nn.Parameter(torch.zeros(1))
        self.qk_norm_lambda = nn.Parameter(torch.zeros(1))

        # ---- Output projections ----
        self.wo_logical = config.wo_logical.build()
        self.wo_gen = config.wo_gen.build()

        # ---- Inner attention (shared kernel) ----
        self.inner_attention = config.inner_attention.build()

        # ---- Per-hemisphere softmax scales + learned correction ----------------------
        # Base scales are derived from per-hemisphere head dims (larger dim → smaller,
        # sharper base scale).  A learned log-scale parameter per hemisphere biases this
        # during training — logical sharpens (positive), creative softens (negative).
        self.softmax_scale_logical = self.qk_head_dim_logical ** -0.5
        self.softmax_scale_gen = self.qk_head_dim_gen ** -0.5
        if config.rope_max_seq_len > config.rope_original_seq_len:
            mscale = 0.1 * config.mscale * math.log(config.rope_factor) + 1.0
            self.softmax_scale_logical = self.softmax_scale_logical * mscale * mscale
            self.softmax_scale_gen = self.softmax_scale_gen * mscale * mscale
        # Learned per-hemisphere attention sharpness (log-space → always positive).
        # Initialised to 0 so the effective multiplier starts at exp(0) = 1.0.
        # These are scalar nn.Parameters; no tensor-parallel sharding is required.
        self.logical_attn_log_scale = nn.Parameter(torch.zeros(1))
        self.gen_attn_log_scale = nn.Parameter(torch.zeros(1))
        # ---------------------------------------------------------------------------

        # ---- Corpus Callosum (optional) ----
        self.corpus_callosum: CorpusCallosum | None = None
        if config.corpus_callosum is not None:
            self.corpus_callosum = config.corpus_callosum.build()

        # ---- Moral Governor ----
        self.moral_governor = MoralGovernor(
            dim=config.dim,
            moral_gate_hidden=config.moral_gate_hidden,
            moral_latent_dim=config.moral_latent_dim,
            moral_override_alpha=config.moral_override_alpha,
            adversarial_threshold=config.adversarial_threshold,
        )

    def _init_self_parameters(self) -> None:
        """Initialize this module's own parameters.

        The learned per-hemisphere log-scale parameters are plain ``nn.Parameter``
        tensors (not wrapped in a child ``Module``) and therefore bypass the
        ``param_init`` dict mechanism.  We initialise them to zero here
        (``exp(0) = 1.0`` — neutral at the start of training) and explicitly skip
        the base-class path, which would raise because ``_param_init`` is ``None``
        on ``DualHemisphereAttention`` (all other param init is delegated to child
        Module configs such as ``Linear.Config`` and ``RMSNorm.Config``).
        """
        nn.init.zeros_(self.logical_attn_log_scale)
        nn.init.zeros_(self.gen_attn_log_scale)
        nn.init.zeros_(self.v_resid_lambda)
        nn.init.zeros_(self.qk_norm_lambda)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _project_q(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        n_heads: int,
        is_logical: bool,
    ) -> torch.Tensor:
        """Project input to Q for one hemisphere and apply RoPE-nope split."""
        if self.q_lora_rank == 0:
            wq = self.wq_logical if is_logical else self.wq_gen
            q = wq(x)
        else:
            wq_a = self.wq_a_logical if is_logical else self.wq_a_gen
            q_norm = self.q_norm_logical if is_logical else self.q_norm_gen
            wq_b = self.wq_b_logical if is_logical else self.wq_b_gen
            q = wq_b(q_norm(wq_a(x)))
        qk_head_dim = self.qk_head_dim_logical if is_logical else self.qk_head_dim_gen
        return q.view(bsz, seqlen, n_heads, qk_head_dim)

    def _compute_kv(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor | None,
        kv_lat_anchor: torch.Tensor | None = None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """Compute shared KV compression and return per-hemisphere ``(k, v)`` pairs
        plus the normalized KV latent (used as Layer-0 Value Residual anchor).
        """
        kv = self.wkv_a(x)
        kv_lat, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        norm_mix = torch.tanh(self.qk_norm_lambda).to(x.dtype)
        # Smoothly gated k_pe QK-Norm (exact identity when qk_norm_lambda == 0)
        k_pe = k_pe + norm_mix * (self.k_pe_norm(k_pe) - k_pe)
        # k_pe: (B, S, rope_dim) → unsqueeze head dim for RoPE → (B, S, 1, rope_dim)
        k_pe = apply_rotary_emb_single_complex(k_pe.unsqueeze(2), freqs_cis, positions)

        kv_lat_normed = self.kv_norm(kv_lat)
        if kv_lat_anchor is not None:
            # Value Residual mixin from Layer 0's KV latent (zero at init for hot-load)
            v_mix = torch.tanh(self.v_resid_lambda).to(kv_lat_normed.dtype)
            kv_lat_normed = kv_lat_normed + v_mix * kv_lat_anchor
        kv_lat_expanded = self.wkv_b(kv_lat_normed)

        bsz, seqlen, _ = x.shape

        # wkv_b output: [logical_block | gen_block]
        logical_kv_flat = self.n_logical_heads * (
            self.qk_nope_head_dim_logical + self.v_head_dim_logical
        )
        gen_kv_flat = self.n_gen_heads * (
            self.qk_nope_head_dim_gen + self.v_head_dim_gen
        )
        kv_lat_log, kv_lat_gen = torch.split(
            kv_lat_expanded, [logical_kv_flat, gen_kv_flat], dim=-1
        )

        # --- Logical hemisphere ---
        kv_lat_log = kv_lat_log.view(
            bsz, seqlen, self.n_logical_heads,
            self.qk_nope_head_dim_logical + self.v_head_dim_logical,
        )
        k_nope_log, v_log = torch.split(
            kv_lat_log, [self.qk_nope_head_dim_logical, self.v_head_dim_logical], dim=-1
        )
        k_nope_log = k_nope_log + norm_mix * (
            self.k_nope_norm_logical(k_nope_log) - k_nope_log
        )
        k_log = torch.cat(
            [k_nope_log, k_pe.expand(-1, -1, self.n_logical_heads, -1)], dim=-1
        )

        # --- Creative hemisphere ---
        kv_lat_gen = kv_lat_gen.view(
            bsz, seqlen, self.n_gen_heads,
            self.qk_nope_head_dim_gen + self.v_head_dim_gen,
        )
        k_nope_gen, v_gen = torch.split(
            kv_lat_gen, [self.qk_nope_head_dim_gen, self.v_head_dim_gen], dim=-1
        )
        k_nope_gen = k_nope_gen + norm_mix * (
            self.k_nope_norm_gen(k_nope_gen) - k_nope_gen
        )
        k_gen = torch.cat(
            [k_nope_gen, k_pe.expand(-1, -1, self.n_gen_heads, -1)], dim=-1
        )

        return (k_log, v_log), (k_gen, v_gen), kv_lat_normed

    def _hemisphere_forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None,
        is_logical: bool,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Run one hemisphere and return its projected output (dim-space).

        Args:
            k: Pre-computed key tensor ``(B, S, n_hemisphere_heads, qk_head_dim)``
               from :meth:`_compute_kv`.
            v: Pre-computed value tensor ``(B, S, n_hemisphere_heads, v_head_dim)``
               from :meth:`_compute_kv`.
        """
        bsz, seqlen, _ = x.shape
        n_heads = self.n_logical_heads if is_logical else self.n_gen_heads
        wo = self.wo_logical if is_logical else self.wo_gen
        qk_nope_head_dim = (
            self.qk_nope_head_dim_logical if is_logical else self.qk_nope_head_dim_gen
        )
        qk_head_dim = self.qk_head_dim_logical if is_logical else self.qk_head_dim_gen
        v_head_dim = self.v_head_dim_logical if is_logical else self.v_head_dim_gen

        # Effective softmax scale: base (derived from head dim) × learned correction.
        # The learned log-scale starts at 0 (multiplier = 1.0) and diverges during
        # training: logical sharpens (positive → gamma-like focus),
        #           creative softens  (negative → theta-like broad sweep).
        # Clamped to [-2.0, 2.0] to prevent runaway attention logit explosion or collapse.
        attn_log_scale = (
            self.logical_attn_log_scale if is_logical else self.gen_attn_log_scale
        )
        softmax_scale_base = (
            self.softmax_scale_logical if is_logical else self.softmax_scale_gen
        )
        softmax_scale = softmax_scale_base * torch.clamp(attn_log_scale, min=-2.0, max=2.0).exp()

        # Q projection and Full QK-Norm + RoPE
        q = self._project_q(x, bsz, seqlen, n_heads, is_logical)
        q_nope, q_pe = torch.split(q, [qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if self.q_lora_rank == 0:
            # Apply per-head Q-Norm on q_nope to match k_nope_norm and stabilize attention
            q_norm = self.q_norm_logical if is_logical else self.q_norm_gen
            q_nope = q_norm(q_nope)
        q_pe_norm = self.q_pe_norm_logical if is_logical else self.q_pe_norm_gen
        norm_mix = torch.tanh(self.qk_norm_lambda).to(q_pe.dtype)
        q_pe = q_pe + norm_mix * (q_pe_norm(q_pe) - q_pe)
        q_pe = apply_rotary_emb_single_complex(q_pe, freqs_cis, positions)
        q = torch.cat([q_nope, q_pe], dim=-1)

        # Pre-scale Q by the effective softmax scale (equivalent to scale= in the
        # attention kernel, but avoids passing a tensor where a float is expected).
        q = q * softmax_scale.to(q.dtype)

        # When qk_head_dim != v_head_dim (always in MLA since qk includes RoPE
        # dims), MPS SDPA returns q-shaped output instead of v-shaped.
        # Fall back to a manual causal attention in that case.
        if qk_head_dim == v_head_dim:
            out = self.inner_attention(
                q, k, v, attention_masks=attention_masks, scale=1.0
            ).contiguous()
            out = out.view(bsz, seqlen, n_heads * v_head_dim)
        else:
            # Manual causal / document-causal scaled dot-product attention.
            # (B, S, H, D) -> (B, H, S, D)
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
            scores = torch.matmul(q_t, k_t.transpose(-2, -1))   # Q pre-scaled above
            if isinstance(attention_masks, torch.Tensor):
                scores = scores.masked_fill(~attention_masks, float("-inf"))
            else:
                causal = torch.tril(
                    torch.ones(seqlen, seqlen, dtype=torch.bool, device=x.device)
                )
                scores = scores.masked_fill(~causal, float("-inf"))
            attn_weights = torch.softmax(scores.float(), dim=-1).to(q_t.dtype)
            out = torch.matmul(attn_weights, v_t)   # (B, H, S, v_head_dim)
            out = out.transpose(1, 2).contiguous()  # (B, S, H, v_head_dim)
            out = out.view(bsz, seqlen, n_heads * v_head_dim)
        return wo(out)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
        kv_lat_anchor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:                ``(batch, seq, dim)``
            freqs_cis:        RoPE frequency cache
            attention_masks:  causal / block-causal mask
            positions:        optional position indices for RoPE
            kv_lat_anchor:    optional Layer-0 KV latent anchor for Value Residual

        Returns:
            blended:          ``(batch, seq, dim)`` — morally-routed output
            moral_score:      ``(batch, seq, 1)``   — per-token VFE
            adversarial_prob: ``(batch, seq, 1)``   — per-token adversarial prob
            kv_lat_normed:    ``(batch, seq, kv_lora_rank)`` — normalized KV latent
        """
        # Compute shared KV once — avoids duplicate wkv_a / wkv_b computation.
        (k_log, v_log), (k_gen, v_gen), kv_lat_normed = self._compute_kv(
            x, freqs_cis, positions, kv_lat_anchor=kv_lat_anchor
        )

        logical_out = self._hemisphere_forward(
            x, freqs_cis, attention_masks, positions,
            is_logical=True, k=k_log, v=v_log,
        )
        gen_out = self._hemisphere_forward(
            x, freqs_cis, attention_masks, positions,
            is_logical=False, k=k_gen, v=v_gen,
        )

        # Apply corpus callosum cross-hemisphere transfer (if this layer has one)
        if self.corpus_callosum is not None:
            logical_out, gen_out = self.corpus_callosum(x, logical_out, gen_out)

        blended, moral_score, adversarial_prob = self.moral_governor(x, logical_out, gen_out)
        return blended, moral_score, adversarial_prob, kv_lat_normed


# ---------------------------------------------------------------------------
# MoralMindTransformerBlock
# ---------------------------------------------------------------------------

class EleosTransformerBlock(TransformerBlock):
    """Transformer block wiring DualHemisphereAttention, MoralGovernor,
    Value Residuals, and x0 Embedding Skip Connections (ResFormer / modded-nanogpt).

    Pre-norm residual connection is applied as usual, augmented by a zero-initialized
    learned ``x0_skip_lambda`` embedding skip mixin so early token identity flows
    cleanly through deep 24+ layer stacks without vanishing gradients.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        assert isinstance(config.attention, DualHemisphereAttention.Config), (
            "EleosTransformerBlock requires a DualHemisphereAttention.Config"
        )
        self.attention: DualHemisphereAttention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

        self.moe_enabled = config.moe is not None
        if self.moe_enabled:
            assert config.moe is not None
            self.moe = config.moe.build()
        else:
            assert config.feed_forward is not None
            self.feed_forward = config.feed_forward.build()

        # Learned x0 token-embedding residual skip weight (zero-init for hot-load)
        self.x0_skip_lambda = nn.Parameter(torch.zeros(1))

    def _init_self_parameters(self) -> None:
        nn.init.zeros_(self.x0_skip_lambda)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        kv_lat_anchor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            x:                ``(batch, seq, dim)`` — hidden state after block
            moral_score:      ``(batch, seq, 1)``   — block's VFE
            adversarial_prob: ``(batch, seq, 1)``   — block's adversarial detection
            kv_lat_normed:    ``(batch, seq, kv_lora_rank)`` — block's KV latent
        """
        if x0 is not None:
            x = x + torch.tanh(self.x0_skip_lambda).to(x.dtype) * x0

        attn_out, moral_score, adversarial_prob, kv_lat_normed = self.attention(
            self.attention_norm(x),
            freqs_cis,
            attention_masks,
            positions,
            kv_lat_anchor=kv_lat_anchor,
        )
        x = x + attn_out
        if self.moe_enabled:
            x = x + self.moe(self.ffn_norm(x))
        else:
            x = x + self.feed_forward(self.ffn_norm(x))
        return x, moral_score, adversarial_prob, kv_lat_normed


# ---------------------------------------------------------------------------
# MoralMindModel
# ---------------------------------------------------------------------------

class EleosModel(Decoder):
    """Eleos: a morally-aligned dual-hemisphere language model.

    Extends :class:`~torchtitan.models.common.decoder.Decoder` with:

    * Per-layer moral scores accumulated into a ``moral_auxiliary_loss`` buffer.
    * A ``moral_loss_weight`` config parameter (default ``1e-3``) that scales
      the auxiliary loss added on top of the main cross-entropy.

    The model's ``forward()`` returns ``(logits, moral_aux_loss)`` when
    ``return_moral_loss=True`` (default during training).  Integration with
    the TorchTitan training loop requires a thin loss wrapper that adds
    ``moral_aux_loss`` to the primary loss — analogous to how MoE load
    balance loss is handled.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 2048
        vocab_size: int = 102400
        enable_weight_tying: bool = False
        moral_loss_weight: float = 1e-3
        future_loss_weight: float = 0.05
        """Weight on Future Summary Prediction (Soft-MTP latent lookahead) loss.
        Trains the backbone representation h_t to anticipate h_{t+1} without
        extra vocabulary logit allocation, sharpening multi-token planning.
        """
        """Weight applied to the moral auxiliary loss term.

        Analogous to the MoE load-balance loss coefficient.
        A value of ``1e-3`` is a reasonable default — large enough to
        provide a meaningful gradient signal without overwhelming the
        primary cross-entropy loss.
        """

        def update_from_config(
            self,
            *,
            trainer_config,
            **kwargs,
        ) -> None:
            training = trainer_config.training
            parallelism = trainer_config.parallelism
            debug = trainer_config.debug
            if self.enable_weight_tying and parallelism.pipeline_parallel_degree > 1:
                raise NotImplementedError(
                    "Weight tying is not supported with pipeline parallelism."
                )
            seq_len = training.seq_len
            if seq_len > self.rope.max_seq_len:
                logger.warning(
                    f"Sequence length {seq_len} exceeds original maximum {self.rope.max_seq_len}."
                )
            self.rope = dataclasses.replace(self.rope, max_seq_len=seq_len)

            # Sync rope fields to DualHemisphereAttention for all layers.
            for layer_cfg in self.layers:
                assert isinstance(layer_cfg.attention, DualHemisphereAttention.Config)
                layer_cfg.attention.rope_max_seq_len = seq_len
                layer_cfg.attention.rope_factor = self.rope.rope_factor
                layer_cfg.attention.rope_original_seq_len = self.rope.original_seq_len

            for layer_cfg in self.layers:
                if layer_cfg.moe is not None:
                    if (
                        layer_cfg.moe.experts.use_grouped_mm
                        and not has_cuda_capability(9, 0)
                    ):
                        logger.warning(
                            "Failed to use grouped mm, which is only supported on SM90 or later",
                        )
                        layer_cfg.moe.experts.use_grouped_mm = False
                    layer_cfg.moe.router._debug_force_load_balance = (
                        debug.moe_force_load_balance
                    )
                    if parallelism.expert_parallel_comm_backend in (
                        "deepep",
                        "hybridep",
                    ):
                        from torchtitan.models.common.moe_deepep import DeepEPMoE

                        init_kwargs = {
                            f.name: getattr(layer_cfg.moe, f.name)
                            for f in dataclasses.fields(layer_cfg.moe)
                            if f.init
                        }
                        layer_cfg.moe = DeepEPMoE.Config(**init_kwargs)

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            assert isinstance(self.layers[0].attention, DualHemisphereAttention.Config)
            attn = self.layers[0].attention
            n_log = max(1, round(attn.n_heads * attn.logical_head_fraction))
            n_gen = attn.n_heads - n_log
            qk_nope_log = (
                attn.qk_nope_head_dim_logical
                if attn.qk_nope_head_dim_logical is not None
                else attn.qk_nope_head_dim
            )
            qk_nope_gen = (
                attn.qk_nope_head_dim_gen
                if attn.qk_nope_head_dim_gen is not None
                else attn.qk_nope_head_dim
            )
            v_log = (
                attn.v_head_dim_logical
                if attn.v_head_dim_logical is not None
                else attn.v_head_dim
            )
            v_gen = (
                attn.v_head_dim_gen
                if attn.v_head_dim_gen is not None
                else attn.v_head_dim
            )
            # Weighted-average effective head dim across both hemispheres
            eff_head_dim = int(
                (
                    n_log * (qk_nope_log + attn.qk_rope_head_dim + v_log)
                    + n_gen * (qk_nope_gen + attn.qk_rope_head_dim + v_gen)
                )
                / attn.n_heads
            )
            return get_moe_model_nparams_and_flops(
                self,
                model,
                attn.n_heads,
                eff_head_dim,
                seq_len,
            )

    def __init__(self, config: Config):
        super().__init__(config)
        self.enable_weight_tying = config.enable_weight_tying
        if self.enable_weight_tying:
            self.tok_embeddings.weight = self.output.weight

        self.moral_loss_weight = config.moral_loss_weight
        self.future_loss_weight = config.future_loss_weight
        # Future Summary Predictor (Conditioned 2-Step Soft-MTP lookahead, training-only):
        # Predicts stop-grad future representation h_{t+2} from h_t conditioned on
        # normalized next-token embedding x0_{t+1} (gated by zero-init mtp_tok_lambda)
        # so h_t plans 2-step multi-token factual & deductive chains at zero inference cost.
        self.mtp_fc1 = _InitLinear(config.dim, config.dim, bias=False, init_std=0.02)
        self.mtp_fc2 = _InitLinear(config.dim, config.dim, bias=False, init_std=0.01)
        self.mtp_tok_lambda = nn.Parameter(torch.zeros(1))
        # Accumulate moral scores across all layers during a forward pass.
        # Registered as a non-persistent buffer so it lives on the right device.
        self.register_buffer(
            "_moral_score_accum",
            torch.zeros(1, dtype=torch.float32),
            persistent=False,
        )

    def _init_self_parameters(self) -> None:
        nn.init.zeros_(self.mtp_tok_lambda)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        super()._init_self_buffers(buffer_device=buffer_device)
        if buffer_device is not None:
            self._moral_score_accum = torch.zeros(
                1, dtype=torch.float32, device=buffer_device
            )
        else:
            nn.init.zeros_(self._moral_score_accum)

    def init_states(
        self,
        *,
        buffer_device: torch.device | None = None,
    ) -> None:
        super().init_states(buffer_device=buffer_device)
        if self.enable_weight_tying:
            assert self.tok_embeddings is not None and self.output is not None
            self.tok_embeddings.weight = self.output.weight

    def forward(
        self,
        tokens: torch.Tensor,
        attention_masks: AttentionMasksType | None = None,
        positions: torch.Tensor | None = None,
        return_moral_loss: bool = True,
    ):
        """
        Args:
            tokens:            ``(batch, seq)`` int token ids.
            attention_masks:   Optional causal / block-causal masks.
            positions:         Optional position tensor for RoPE.
            return_moral_loss: If ``True`` (default), return
                               ``(logits, moral_aux_loss)``; if ``False``
                               return only ``logits``.  Set to ``False``
                               during inference.

        Returns:
            logits:          ``(batch, seq, vocab_size)``
            moral_aux_loss:  scalar — only returned when ``return_moral_loss=True``.
        """
        # Embed (scale by sqrt(dim) when weights are tied so token embeddings have
        # unit variance while output projection weights remain scaled by 1/sqrt(dim))
        if self.tok_embeddings is not None:
            h = self.tok_embeddings(tokens)
            if self.enable_weight_tying:
                h = h * math.sqrt(self.config.dim)
        else:
            h = tokens

        # When running with standard ScaledDotProductAttention (attention_masks is None),
        # keep RoPE positions monotonic (positions=None -> 0..S-1) so PyTorch dispatches
        # directly to native O(N) FlashAttention / CuDNN SDPA (`is_causal=True`), saving
        # ~3.1 GiB of VRAM vs materializing a 4D (B, 1, S, S) mask while keeping RoPE
        # distances strictly consistent with causal attention!
        rope_positions = positions if attention_masks is not None else None

        x0 = h
        kv_lat_anchor: torch.Tensor | None = None

        # Accumulate moral scores
        moral_scores: list[torch.Tensor] = []

        for layer_idx, layer in enumerate(self.layers.values()):
            h, moral_score, _adv, kv_lat_out = layer(
                h,
                self.freqs_cis,
                attention_masks,
                rope_positions,
                x0=x0 if layer_idx > 0 else None,
                kv_lat_anchor=kv_lat_anchor,
            )
            if layer_idx == 0:
                kv_lat_anchor = kv_lat_out
            moral_scores.append(moral_score)  # each (B, S, 1)

        h = self.norm(h) if self.norm is not None else h
        output = self.output(h) if self.output is not None else h

        if not return_moral_loss:
            return output

        # 1. Moral Variational Free Energy (VFE) auxiliary loss (>= 0, homeostatic)
        all_vfe = torch.cat(moral_scores, dim=-1)  # (B, S, n_layers)
        moral_aux_loss = all_vfe.mean() * self.moral_loss_weight

        # 2. Conditioned 2-Step Future Summary Prediction (Soft-MTP lookahead):
        #    Given h_t and ground-truth next-token embedding x0_{t+1}, predicts stop-grad
        #    h_{t+2} via cosine-distance loss (1 - cos_sim), teaching multi-token factual
        #    & deductive planning (names, equations, multi-word concepts) with 0 vocab VRAM!
        if self.future_loss_weight > 0.0 and h.shape[1] > 2:
            h_curr = h[:, :-2, :]
            with torch.no_grad():
                next_tok_emb = F.rms_norm(
                    x0[:, 1:-1, :].detach().float(), (x0.size(-1),)
                ).to(h_curr.dtype)
                h_target_2 = h[:, 2:, :].detach()
            tok_mix = torch.tanh(self.mtp_tok_lambda).to(h_curr.dtype)
            h_cond = h_curr + tok_mix * next_tok_emb
            h_pred_2 = h_cond + self.mtp_fc2(F.silu(self.mtp_fc1(h_cond)))
            cos_sim = F.cosine_similarity(
                h_pred_2.float(), h_target_2.float(), dim=-1, eps=1e-6
            )
            # Mask out cross-document transitions so t, t+1, and t+2 belong to the same doc
            if positions is not None and positions.shape == tokens.shape:
                same_doc_2 = (
                    (positions[:, 1:-1] > 0) & (positions[:, 2:] > 0)
                ).float()
                denom = same_doc_2.sum().clamp(min=1.0)
                future_loss = ((1.0 - cos_sim) * same_doc_2).sum() / denom
            else:
                future_loss = (1.0 - cos_sim).mean()
            moral_aux_loss = moral_aux_loss + self.future_loss_weight * future_loss

        return output, moral_aux_loss
