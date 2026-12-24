# Eleos Architecture Paper — Literature Guide & Verified References

This document organizes verified academic references for an architectural paper on **Eleos** (*ἔλεος*, "mercy / compassion"), mapping each citation directly to the corresponding mathematical or structural component implemented in [`torchtitan/models/eleos/model.py`](../torchtitan/models/eleos/model.py), [`torchtitan/models/eleos/__init__.py`](../torchtitan/models/eleos/__init__.py), and [`torchtitan/models/eleos/config_registry.py`](../torchtitan/models/eleos/config_registry.py).

A companion LaTeX-ready BibTeX database is provided in [`docs/eleos_references.bib`](./eleos_references.bib).

---

## 1. Foundational Transformer, Positional, Normalization & Residual Primitives

1. **Vaswani et al. (2017)** — *Attention Is All You Need*. NeurIPS 2017 (`arXiv:1706.03762`).  
   - **Role in Eleos:** Foundational scaled dot-product multi-head attention and residual decoder backbone upon which `DualHemisphereAttention` and `EleosTransformerBlock` build (`\cite{vaswani2017attention}`).
2. **Zhang & Sennrich (2019)** — *Root Mean Square Layer Normalization*. NeurIPS 2019 (`arXiv:1910.07467`).  
   - **Role in Eleos:** Pre-attention, pre-FFN/MoE, and MLA latent compression RMSNorm layers (`\cite{zhang2019rmsnorm}`).
3. **Shazeer (2020)** — *GLU Variants Improve Transformer*. (`arXiv:2002.05202`).  
   - **Role in Eleos:** SwiGLU gated feed-forward networks used in both dense early layers and routed/shared MoE experts (`\cite{shazeer2020glu}`).
4. **Su et al. (2024)** — *RoFormer: Enhanced Transformer with Rotary Position Embedding*. *Neurocomputing*, 568, 127063 (`arXiv:2104.09864`, `doi:10.1016/j.neucom.2023.127063`).  
   - **Role in Eleos:** Complex-plane Rotary Position Embeddings (RoPE) applied to Eleos's decoupled positional query/key sub-vectors (`qk_rope_head_dim=64`) (`\cite{su2024roformer}`).
5. **Peng et al. (2024)** — *YaRN: Efficient Context Window Extension of Large Language Models*. ICLR 2024 (`arXiv:2309.00071`).  
   - **Role in Eleos:** YaRN frequency interpolation and attention temperature `mscale` configuration in `_rope_config` (`\cite{peng2024yarn}`).
6. **Dehghani et al. (2023)** — *Scaling Vision Transformers to 22 Billion Parameters*. ICML 2023 (`arXiv:2302.05442`); and **Henry et al. (2020)** — *Query-Key Normalization for Transformers*. EMNLP Findings 2020 (`arXiv:2010.04245`).  
   - **Role in Eleos:** Motivates Eleos's gated per-head QK-RMSNorm (`qk_norm_lambda`) and learnable per-hemisphere attention logit scaling (`logical_attn_log_scale`, `gen_attn_log_scale`) to prevent attention entropy collapse (`\cite{dehghani2023scaling,henry2020query}`).
7. **Zhou et al. (2024)** — *Value Residual Learning For Alleviating Attention Concentration In Transformers* (**ResFormer**). (`arXiv:2410.17897`).  
   - **Role in Eleos:** Theoretical and empirical basis for Eleos's Layer-0 KV-latent anchor residual (`v_resid_lambda`) and token-embedding skip connection (`x0_skip_lambda`), mitigating deep-layer representation over-smoothing while preserving MLA's compact latent cache (`\cite{zhou2024valueresidual}`).

---

## 2. Multi-Head Latent Attention (MLA), Fine-Grained MoE & Multi-Token Prediction

8. **DeepSeek-AI (2024a)** — *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. (`arXiv:2405.04434`).  
   - **Role in Eleos:** Introduces **Multi-Head Latent Attention (MLA)**—joint low-rank KV compression ($c_t^{KV} \in \mathbb{R}^{d_c}$) paired with decoupled RoPE keys ($k_t^R$). In `Eleos-Small`, MLA compresses the KV cache to `320` floats/layer (`15.0 KB/token` in BF16, a **6.4x–9.6x reduction** over standard MHA/GQA baselines) (`\cite{deepseek2024v2}`).
9. **Dai et al. (2024)** — *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. ACL 2024 (`arXiv:2401.06066`).  
   - **Role in Eleos:** Motivates Eleos's fine-grained routed SwiGLU experts paired with an always-active shared expert (`top-2 of 8` routed + `1` shared expert across layers `2..23`, yielding `259.72M` active out of `415.44M` total parameters) (`\cite{dai2024deepseekmoe}`).
10. **DeepSeek-AI (2024b)** — *DeepSeek-V3 Technical Report*. (`arXiv:2412.19437`).  
    - **Role in Eleos:** Auxiliary-loss-free expert load balancing and multi-token prediction design patterns (`\cite{deepseek2024v3}`).
11. **Gloeckle et al. (2024)** — *Better & Faster Large Language Models via Multi-token Prediction*. ICML 2024 (`arXiv:2404.19737`).  
    - **Role in Eleos:** Motivates Eleos's zero-VRAM-overhead **Conditioned 2-Step Latent Multi-Token Prediction (`mtp_head` + `mtp_tok_lambda`)** auxiliary lookahead objective, encouraging multi-step discourse planning without duplicating the 102.4k vocabulary projection (`\cite{gloeckle2024mtp}`).

---

## 3. Neuroscience Foundations — Hemispheric Specialization & Corpus Callosum

12. **Gazzaniga (2000)** — *Cerebral specialization and interhemispheric communication: Does the corpus callosum enable the human condition?* *Brain*, 123(7), 1293–1326 (`doi:10.1093/brain/123.7.1293`).  
    - **Role in Eleos:** Cognitive neuroscience foundation for functional lateralization—pairing an analytical/interpreter left-hemisphere stream (`logical` heads, higher fraction in early layers `0.67 -> 0.33`) with a holistic/generative right-hemisphere stream (`generative` heads, higher fraction in late layers) mediated by selective callosal transfer (`\cite{gazzaniga2000cerebral}`).
13. **Aboitiz, Scheibel, Fisher, & Zaidel (1992)** — *Fiber composition of the human corpus callosum*. *Brain Research*, 598(1–2), 143–153 (`doi:10.1016/0006-8993(92)90178-C`).  
    - **Role in Eleos:** Histological basis for Eleos's **topographic rank allocation** in `CorpusCallosum`: thin, slow associative fibers in the anterior *genu* (layers `0–1`, `rank=48`) and posterior *isthmus/splenium* (layers `15–17`, `22–23`, `rank=48`) versus thick, fast-conducting sensorimotor integration fibers in the *midbody* (layers `7–14`, `rank=96`), with non-callosal layers left unbridged (`\cite{aboitiz1992fiber}`).
14. **Bloom & Hynd (2005)** — *The Role of the Corpus Callosum in Interhemispheric Transfer of Information: Excitation or Inhibition?* *Neuropsychology Review*, 15(2), 59–71 (`doi:10.1007/s11065-005-6252-y`).  
    - **Role in Eleos:** Direct basis for `CorpusCallosum`'s **asymmetric excitatory + inhibitory duality**: excitatory cross-projection from logical $\rightarrow$ generative (`+g * W_L2G`) paired with GABAergic-analogous **Interhemispheric Inhibition (IHI)** from generative $\rightarrow$ logical (`-g * softplus(ihi_strength) * W_G2L`), modulated by a context-dependent integration/segregation gate $g \in [0, 1]$ (`\cite{bloom2005role}`).
15. **van der Knaap & van der Ham (2011)** — *How does the corpus callosum mediate interhemispheric transfer? A review*. *Behavioural Brain Research*, 223(1), 211–221 (`doi:10.1016/j.bbr.2011.04.018`).  
    - **Role in Eleos:** Supports dynamic task-dependent switching between segregated intra-hemispheric processing (low $g$) and integrated bilateral synthesis (high $g$) (`\cite{vanderknaap2011corpus}`).

---

## 4. Active Inference, Free Energy Principle & Intrinsic Moral Alignment

16. **Friston (2010)** — *The free-energy principle: a unified brain theory?* *Nature Reviews Neuroscience*, 11(2), 127–138 (`doi:10.1038/nrn2787`).  
    - **Role in Eleos:** Primary theoretical foundation for `MoralGovernor`: framing internal regulation as minimizing a non-negative **Variational Free Energy (VFE)** bound $\mathcal{F} = D_{\mathrm{KL}}[q(z \mid x, \delta) \,\|\, p^*(z)] + \beta \|\hat{\delta} - \delta\|^2 \ge 0$ rather than maximizing an unbounded scalar reward (which suffers from reward wireheading/saturation during pretraining) (`\cite{friston2010free}`).
17. **Friston, FitzGerald, Rigoli, Schwartenbeck, & Pezzulo (2017)** — *Active Inference: A Process Theory*. *Neural Computation*, 29(1), 1–49 (`doi:10.1162/NECO_a_00912`).  
    - **Role in Eleos:** Formalizes **Expected Free Energy (EFE)** policy selection and precision-weighted prediction errors. In Eleos, inter-hemispheric disagreement $\delta = h_{\mathrm{log}} - h_{\mathrm{gen}}$ acts as epistemic ambiguity, and `efe_surprise_gain` shifts the routing policy $\alpha \in [0, 1]$ toward analytical deliberation whenever epistemic free energy or adversarial probability rises (`\cite{friston2017process}`).
18. **Seth & Friston (2016)** — *Active interoceptive inference and the emotional brain*. *Philosophical Transactions of the Royal Society B*, 371(1708), 20160007 (`doi:10.1098/rstb.2016.0007`).  
    - **Role in Eleos:** Motivates **homeostatic prior beliefs** $p^*(z) = \mathcal{N}(\mu_{\mathrm{prior}}, \sigma_{\mathrm{prior}}^2)$ and precision-weighted allostatic correction (`homeostatic_proj` gated by `tanh(correction_gain)`), keeping benign language generation unconstrained near equilibrium ($\mathcal{F} \approx 0$) while exerting restorative counterfactual force on harmful/manipulative trajectories (`\cite{seth2016interoceptive}`).
19. **Parr, Pezzulo, & Friston (2022)** — *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior*. MIT Press (`doi:10.7551/mitpress/12441.001.0001`).  
    - **Role in Eleos:** Comprehensive textbook reference for continuous-state variational belief updating and epistemic vs. pragmatic value decomposition (`\cite{parr2022active}`).
20. **Hendrycks et al. (2021)** — *Aligning AI With Shared Human Values* (**ETHICS**). ICLR 2021 (`arXiv:2008.02275`).  
    - **Role in Eleos:** Source of commonsense/deontological/justice ethical grounding data (`train` split) and held-out VFE epistemic-surprise probing (`test` split) (`\cite{hendrycks2021ethics}`).
21. **Emelin, Le Bras, Hwang, Forbes, & Choi (2021)** — *Moral Stories: Situated Reasoning about Norms, Intents, Actions, and their Consequences*. EMNLP 2021 (`arXiv:2012.15738`).  
    - **Role in Eleos:** Grounded social-norm and counterfactual consequence narratives used in pretraining (`train` split) and held-out pairwise moral preference evaluation (`test` split) (`\cite{emelin2021moralstories}`).
22. **Bai et al. (2022)** — *Constitutional AI: Harmlessness from AI Feedback*. (`arXiv:2212.08073`).  
    - **Role in Eleos:** Contrasts standard *extrinsic post-hoc alignment* (RLHF / RLAIF applied only after pretraining) against Eleos's *intrinsic weight-level homeostatic alignment* embedded inside every attention layer from pretraining onward (`\cite{bai2022constitutional}`).

---

## 5. Optimization, Scaling Laws, Modern SLM Baselines & Training Systems

23. **Liu et al. (2025)** — *Muon is Scalable for LLM Training* (**Moonlight**). (`arXiv:2502.16982`).  
    - **Role in Eleos:** Demonstrates ~2x compute efficiency from Newton-Schulz matrix-orthogonalized momentum (`Muon`) with decoupled weight decay on MoE hidden matrices, while keeping embeddings, output heads, norms, and scalar gates on AdamW—matching `_ELEOS_PARAM_GROUPS` (`\cite{liu2025muon}`).
24. **Hu et al. (2024)** — *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*. COLM 2024 (`arXiv:2404.06395`).  
    - **Role in Eleos:** Introduces the **Warmup-Stable-Decay (WSD)** schedule used in `eleos_small_runpod` (`lr=2.4e-4` stable cruise followed by a 30% cosine cooldown annealing phase) (`\cite{hu2024minicpm}`).
25. **Chowdhery et al. (2023)** — *PaLM: Scaling Language Modeling with Pathways*. *JMLR*, 24(240), 1–113 (`arXiv:2204.02311`).  
    - **Role in Eleos:** Logit $Z$-loss (`1e-4 * logsumexp(logits)^2`) used in `eleos_loss_fn` to stabilize large-vocabulary (`102.4k`) mixed-precision training (`\cite{chowdhery2023palm}`).
26. **Hoffmann et al. (2022)** — *Training Compute-Optimal Large Language Models* (**Chinchilla**). NeurIPS 2022 (`arXiv:2203.15556`).  
    - **Role in Eleos:** Compute-optimal token-to-parameter scaling laws (`~20 tokens/param`, `~5.2B` tokens for `260M` active parameters), contextualizing Eleos's rapid early sample efficiency (`44.55%` Core-5 Avg at `<2B` tokens) (`\cite{hoffmann2022chinchilla}`).
27. **Penedo et al. (2024)** — *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* (**FineWeb & FineWeb-Edu**). NeurIPS 2024 Datasets & Benchmarks (`arXiv:2406.17557`).  
    - **Role in Eleos:** Primary educational web corpus (`FineWeb-Edu`) and empirical analysis of educational-filter trade-offs between STEM/ARC/MMLU gains and everyday HellaSwag/PIQA collocations (`\cite{penedo2024fineweb}`).
28. **Allal et al. (2025)** — *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. (`arXiv:2502.02737`).  
    - **Role in Eleos:** Sub-1B SLM benchmark baseline (`SmolLM2-135M`, `SmolLM2-360M`) and source of `FineMath` & `Cosmopedia-v2` synthetic educational data methodology (`\cite{allal2025smollm2}`).
29. **Qwen Team (2025)** — *Qwen3 Technical Report*. (`arXiv:2505.09388`).  
    - **Role in Eleos:** Modern sub-1B frontier baseline (`Qwen3-0.6B-Base`, trained on 36T tokens) and hybrid thinking/non-thinking small-model design reference (`\cite{qwen2025qwen3}`).
30. **Biderman et al. (2023)** — *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*. ICML 2023 (`arXiv:2304.01373`).  
    - **Role in Eleos:** Open pretraining dynamics baseline (`Pythia-160M`, `Pythia-410M` trained on 300B Pile tokens) (`\cite{biderman2023pythia}`).
31. **Liang et al. (2024)** — *TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training*. (`arXiv:2410.06511`).  
    - **Role in Eleos:** Distributed PyTorch-native training, FSDP2, and DCP checkpointing substrate upon which Eleos is built (`\cite{liang2024torchtitan}`).

---

## Suggested Paper Structure Using These References

1. **Introduction:** Motivation for sample-efficient, intrinsically aligned Small Language Models (`\cite{hoffmann2022chinchilla,allal2025smollm2,qwen2025qwen3}`); limitations of purely post-hoc alignment filters (`\cite{bai2022constitutional}`) vs. biologically grounded cognitive architectures (`\cite{gazzaniga2000cerebral,friston2010free}`).
2. **Eleos Architecture:**
   - *2.1 Dual-Hemisphere Multi-Head Latent Attention:* Graduated analytical-to-generative head schedule over compressed MLA KV latents (`\cite{vaswani2017attention,deepseek2024v2,su2024roformer,zhou2024valueresidual}`).
   - *2.2 Topographic Corpus Callosum with Interhemispheric Inhibition:* Thin genu/splenium vs. thick midbody low-rank bridges and excitatory/IHI gating (`\cite{aboitiz1992fiber,bloom2005role,vanderknaap2011corpus}`).
   - *2.3 Active Inference MoralGovernor & Homeostatic VFE Objective:* Variational posterior $q(z \mid x, \delta)$, homeostatic prior $p^*(z)$, and Expected Free Energy policy selection (`\cite{friston2010free,friston2017process,seth2016interoceptive,parr2022active}`).
   - *2.4 Fine-Grained Shared-Expert MoE & Conditioned 2-Step Lookahead:* (`\cite{dai2024deepseekmoe,deepseek2024v3,gloeckle2024mtp}`).
3. **Training Methodology & Dual-Hemisphere Curriculum:** Hybrid Muon + AdamW (`\cite{liu2025muon}`), WSD cooldown (`\cite{hu2024minicpm}`), $Z$-loss (`\cite{chowdhery2023palm}`), TorchTitan (`\cite{liang2024torchtitan}`), and the 5-pillar scientific + analytical + moral data mix (`\cite{penedo2024fineweb,hendrycks2021ethics,emelin2021moralstories}`).
4. **Experiments & Efficiency Analysis:**
   - *4.1 Sample Efficiency vs. 40B–36T Token Baselines:* Core-5 trajectory (`Pythia-160M/410M`, `GPT-2 Medium`, `SmolLM2-135M/360M`, `Qwen3-0.6B`, `SmolLM3-3B`).
   - *4.2 Inference Memory & Compute Efficiency:* `62.5%` active-parameter sparsity (`260M / 415M`) + `6.4x–7.5x` MLA KV-cache compression (`15 KB/token` in BF16).
   - *4.3 Gate Telemetry & Active Inference VFE Probes:* Empirical evolution of `mtp_2step_tok_mix`, hemisphere attention temperature separation, and held-out ETHICS/MoralStories VFE deltas.
