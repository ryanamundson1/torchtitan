# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch


def multinomial_sample_one(
    probs: torch.Tensor, rng: torch.Generator | None = None
) -> torch.Tensor:
    q = torch.empty_like(probs).exponential_(1, generator=rng)
    return torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.long)


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_tokens: torch.Tensor,
    penalty: float = 1.0,
) -> torch.Tensor:
    """Apply HuggingFace / CTRL-style repetition penalty to seen token logits.

    Positive logits are divided by ``penalty`` and negative logits are multiplied
    by ``penalty``, discouraging verbatim phrase loops without distorting unseen tokens.
    """
    if penalty is None or penalty == 1.0:
        return logits
    score = torch.gather(logits, 1, generated_tokens)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return logits.scatter(1, generated_tokens, score)


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    logits = logits.float() / max(temperature, 1e-5)

    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
        pivot = v.select(dim=-1, index=-1).unsqueeze(-1)
        logits = torch.where(logits < pivot, -float("Inf"), logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(
            torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1
        )
        # Remove tokens with cumulative probability above the threshold, keeping at least top-1
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        mask = torch.zeros_like(sorted_mask).scatter(1, sorted_indices, sorted_mask)
        logits = logits.masked_fill(mask, -float("Inf"))

    probs = torch.nn.functional.softmax(logits, dim=-1)
    return probs


def generate_next_token(
    model,
    x: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    if getattr(model, "moral_loss_weight", None) is not None:
        output = model(x, return_moral_loss=False)
    else:
        output = model(x)
    # Handle models that return (logits, aux_loss) tuples (e.g., EleosModel)
    if isinstance(output, tuple):
        output = output[0]
    next_logits = apply_repetition_penalty(
        output[:, -1, :].float(), x, penalty=repetition_penalty
    )
    if temperature <= 0.0:
        return torch.argmax(next_logits, dim=-1, keepdim=True).to(dtype=torch.long)
    probs = logits_to_probs(next_logits, temperature, top_k, top_p=top_p)
    next_token = multinomial_sample_one(probs, rng=rng)
    return next_token


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.15,
    eos_id: int | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    # ensure batch dimension (T,) --> (B, T)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    rng = None
    if seed is not None:
        rng = torch.Generator(input_ids.device).manual_seed(seed)

    generated_tokens = input_ids.clone()
    finished = torch.zeros(
        generated_tokens.size(0), dtype=torch.bool, device=generated_tokens.device
    )

    for _ in range(max_new_tokens):
        next_token = generate_next_token(
            model,
            x=generated_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )

        generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
        if eos_id is not None:
            finished = finished | (next_token.squeeze(-1) == eos_id)
            if bool(finished.all()):
                break

    return generated_tokens
