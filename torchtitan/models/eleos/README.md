# Eleos (*ἔλεος*): Dual-Hemisphere MLA + Topographic Corpus Callosum + Active Inference MoE

<p align="center">
  <a href="https://huggingface.co/amundson-labs/Eleos-Small-v1"><b>Hugging Face Model Weights (amundson-labs/Eleos-Small-v1)</b></a> •
  <a href="../../../docs/eleos_paper_references.md"><b>Verified Architecture Bibliography</b></a> •
  <a href="../../../notebooks/eleos_kaggle_benchmark.ipynb"><b>SLM &amp; Efficiency Benchmark Suite</b></a>
</p>

**Eleos** is a biologically and variationally grounded Large/Small Language Model architecture authored by **Ryan Amundson ([Amundson Labs](https://huggingface.co/amundson-labs))** inside PyTorch TorchTitan.

<p align="center">
  <img src="./eleos_architecture.svg" alt="Eleos Architecture Diagram" width="100%"/>
</p>

---

## Core Architectural Modules (`torchtitan/models/eleos/`)

1. **`DualHemisphereAttention` ([`model.py`](./model.py)):**
   - Compresses joint Key-Value states via **Multi-Head Latent Attention (MLA)** (`kv_lora_rank=256`, decoupled YaRN-RoPE key `qk_rope_head_dim=64` on `eleos_small` $\rightarrow$ `320` floats/layer = **`15.0 KB/token` in BF16**, **`9.6×` KV compression** over equivalent MHA).
   - Partitions heads per layer across a **Logical ("Left") Hemisphere** (`67% → 33%` head schedule, sharp analytical focus) and a **Generative ("Right") Hemisphere** (`33% → 67%` head schedule, broad integrative focus), stabilized by gated per-head QK-RMSNorm and Layer-0 KV-latent value residuals.

2. **`CorpusCallosum` ([`model.py`](./model.py)):**
   - Models histological callosal topography (Aboitiz et al., 1992) across selective transformer layers: thin associative bottlenecks (`rank=48`) at *genu* (`0–1`) and *isthmus/splenium* (`15–17`, `22–23`), and thick integration bottlenecks (`rank=96`) at *midbody* (`7–14`), adding only **`0.91%`** total parameters.
   - Implements asymmetric **excitatory transfer** ($\text{Logical} \to \text{Generative}$) and **Interhemispheric Inhibition (IHI)** ($\text{Generative} \to \text{Logical}$), modulated by a dynamic integration/segregation gate $g \in [0, 1]$.

3. **`MoralGovernor` — Active Inference Homeostatic Controller ([`model.py`](./model.py)):**
   - Treats inter-hemispheric prediction discrepancy $\delta = h'_{\text{log}} - h'_{\text{gen}}$ as epistemic ambiguity under Karl Friston's **Free Energy Principle**.
   - Infers a variational posterior $q(z \mid x, \delta)$ against a learned homeostatic moral prior $p^*(z)$, selects the hemisphere blend policy $\alpha \in [0, 1]$ via **Expected Free Energy (EFE)** + `AdversarialDetector` override, and minimizes a non-negative **Variational Free Energy (VFE)** bound $\mathcal{F} \ge 0$ (`2.88%` parameter overhead, zero reward wireheading).

4. **Fine-Grained Shared-Expert MoE + Conditioned 2-Step Soft-MTP ([`__init__.py`](./__init__.py), [`config_registry.py`](./config_registry.py)):**
   - `eleos_small`: `415.44M` total / **`259.72M` active parameters (`62.5%`)** across `2` dense + `22` MoE layers (`1` shared SwiGLU expert + `top-2 of 8` routed experts), scaled up to `16B`, `236B`, and `671B` flavors in [`__init__.py`](./__init__.py).

### Mermaid Dataflow Overview

```mermaid
flowchart TD
    X["Input Hidden State x + RMSNorm"] --> MLA["Shared MLA KV Compression: c_KV (256) + k_RoPE (64)"]
    X --> Q_L["Logical Q Proj + Per-Head QK-Norm"]
    X --> Q_R["Generative Q Proj + Per-Head QK-Norm"]
    MLA --> H_L["Logical Hemisphere SDPA (67% -> 33% Heads)"]
    MLA --> H_R["Generative Hemisphere SDPA (33% -> 67% Heads)"]
    Q_L --> H_L
    Q_R --> H_R
    H_L -- "Excitatory (+g * W_exc)" --> CC["Topographic Corpus Callosum (Thin r=48 / Thick r=96)"]
    H_R -- "Inhibitory IHI (-g * W_inh)" --> CC
    CC --> GOV["Active Inference MoralGovernor: q(z | x, delta) vs. Prior p*(z), EFE Policy alpha & VFE >= 0"]
    GOV --> MOE["Residual + RMSNorm + Shared-Expert MoE (Top-2 of 8 Routed + 1 Shared SwiGLU)"]
    MOE --> OUT["Final RMSNorm + Tied Vocab Projection (102.4k)"]
```

---

## Named Configurations ([`config_registry.py`](./config_registry.py))

| Config Name | Scale | Purpose |
| :--- | :--- | :--- |
| `eleos_debugmodel` | Tiny (`dim=256`, `6L`) | Fast local CPU/GPU smoke testing & CI |
| `eleos_small` | `415M` (`260M` active) | Multi-GPU T4 / consumer GPU pretraining (`seq_len=1024`) |
| `eleos_small_runpod` | `415M` (`260M` active) | Stage-1 80GB A100/H100 WSD pretraining (`seq_len=2048`, `262k` tok/step) |
| `eleos_small_runpod_stage2` | `415M` (`260M` active) | Stage-2 Grounded World & Commonsense boost (`FineWeb + DCLM-Edu + Wikipedia`) |
| `eleos_16b` / `236b` / `671b` | `16B` – `671B` MoE | Large-scale distributed FSDP2 + EP/TP configurations |

---

## License & Attribution

The Eleos model architecture, extensions, and released weights ([`amundson-labs/Eleos-Small-v1`](https://huggingface.co/amundson-labs/Eleos-Small-v1)) are licensed under **[Apache License 2.0](./LICENSE)** with an attribution **[`NOTICE`](./NOTICE)** (`Copyright 2026 Ryan Amundson / Amundson Labs`). Upstream TorchTitan components remain under their original [BSD 3-Clause License](../../../LICENSE).
