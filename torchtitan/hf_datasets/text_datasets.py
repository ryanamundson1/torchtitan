# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, cast

import torch
import tyro
from datasets import Dataset, Features, Value, interleave_datasets, load_dataset
from datasets.distributed import split_dataset_by_node
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.hf_datasets import DatasetConfig
from torchtitan.tools.logging import logger


def _load_c4_dataset(dataset_path: str, split: str):
    """Load C4 dataset with default configuration."""
    return load_dataset(dataset_path, name="en", split=split, streaming=True)


def _process_c4_text(sample: dict[str, Any]) -> str:
    """Process C4 dataset sample text."""
    return sample["text"]


def _load_hf_parquet_safe(repo_id: str, subset: str, split: str):
    """Load a HuggingFace dataset split resiliently across datasets 3.x and 4.x+.

    Falls back to direct ``HfFileSystem`` Parquet shard discovery via the
    ``"parquet"`` packaged builder when ``datasets >= 4.x`` rejects repositories
    that still contain legacy ``.py`` loading scripts on ``main`` (such as
    ``demelin/moral_stories`` or ``hendrycks/ethics``).
    """
    for rev in ("refs/convert/parquet", None):
        try:
            kw = {"revision": rev} if rev else {}
            return load_dataset(repo_id, subset, split=split, **kw)
        except Exception:
            continue
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for pattern in (
        f"datasets/{repo_id}@refs/convert/parquet/{subset}/{split}/*.parquet",
        f"datasets/{repo_id}/{subset}/{split}/*.parquet",
        f"datasets/{repo_id}/{subset}/*{split}*.parquet",
    ):
        matches = fs.glob(pattern)
        if matches:
            uris = [f"hf://{m}" for m in sorted(matches)]
            return load_dataset("parquet", data_files=uris, split="train")
    raise RuntimeError(f"No Parquet files found for {repo_id} ({subset}/{split})")


def _filter_high_clarity_fineweb(batch: dict[str, list[Any]]) -> list[bool]:
    """Filter FineWeb-Edu for high educational clarity (score >= 3.5, >= 300 chars).

    Removes borderline int_score==3 web scrapes (navigation menus, citation stubs,
    noisy headers) that cause batch loss spikes on sub-500M SLMs, following the
    SmolLM2 / Phi mid-training curriculum recipe.
    """
    texts = batch.get("text", [])
    scores = batch.get("score")
    if scores is None:
        return [isinstance(t, str) and len(t) >= 300 for t in texts]
    return [
        isinstance(t, str)
        and len(t) >= 300
        and (s is None or float(s) >= 3.5)
        for t, s in zip(texts, scores)
    ]


def _filter_practical_fineweb_edu(batch: dict[str, list[Any]]) -> list[bool]:
    """Relaxed FineWeb-Edu filter (score >= 2.5, >= 300 chars) that retains applied
    physical mechanics, everyday practical tutorials, and real-world cause-and-effect
    explanations alongside formal STEM content.
    """
    texts = batch.get("text", [])
    scores = batch.get("score")
    if scores is None:
        return [isinstance(t, str) and len(t) >= 300 for t in texts]
    return [
        isinstance(t, str)
        and len(t) >= 300
        and (s is None or float(s) >= 2.5)
        for t, s in zip(texts, scores)
    ]


def _filter_clean_general_web(batch: dict[str, list[Any]]) -> list[bool]:
    """Quality filter for general grounded web & encyclopedic text (FineWeb, DCLM,
    Wikipedia): removes short nav stubs, URL/symbol dumps, and malformed scrapes
    while preserving everyday physical actions, procedural guides, and narratives
    that drive HellaSwag and PIQA.
    """
    out: list[bool] = []
    for t in batch.get("text", []):
        if not isinstance(t, str) or len(t) < 350 or "." not in t:
            out.append(False)
            continue
        sample = t[:1024]
        alpha_cnt = sum(ch.isalpha() or ch == " " for ch in sample)
        out.append((alpha_cnt / len(sample)) >= 0.72)
    return out


def _build_moral_streaming_dataset(
    moral_dir: str = "./datasets/moral_pretrain",
    target_features: Features | None = None,
):
    """Build a uniform-schema, natural-prose moral pretraining dataset combining
    local curated wisdom & instruction texts (``datasets/moral_pretrain/data.jsonl``
    + ``datasets/moral_instruct/data.jsonl``) with ``demelin/moral_stories`` and
    ``hendrycks/ethics`` from HF Hub.

    Uses varied natural prose templates (avoiding repetitive bracketed tags that
    induce generation loops) and exports a pure ``{"text": str}`` 8-shard Arrow
    ``IterableDataset`` matching the main pretraining schema.
    """
    rng = random.Random(42)
    local_records: list[dict[str, str]] = []
    ms_records: list[dict[str, str]] = []
    eth_records: list[dict[str, str]] = []

    # 1. Local curated religious, philosophical & secular humanist wisdom + dialogues
    for candidate in (
        os.path.join(moral_dir, "data.jsonl"),
        "./datasets/moral_instruct/data.jsonl",
    ):
        if os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = row.get("text")
                    if isinstance(text, str) and text.strip():
                        # Strip leading bracketed metadata header if present so prose flows naturally
                        cleaned = text.strip()
                        if cleaned.startswith("[Source:") and "\n\n" in cleaned:
                            header, body = cleaned.split("\n\n", 1)
                            src = (
                                header.replace("[Source:", "")
                                .replace("]", "")
                                .replace("[", "— ")
                                .strip()
                            )
                            cleaned = f"In {src}, a foundational teaching reminds us:\n\n{body}"
                        local_records.append({"text": cleaned})

    # 2. Moral Stories (structured social/ethical narratives formatted as varied prose)
    ms_ds = None
    for ms_subset in ("full", "cls-action+norm-minimal_pairs"):
        try:
            ms_ds = _load_hf_parquet_safe("demelin/moral_stories", ms_subset, "train")
            break
        except Exception:
            continue

    story_templates_full = (
        "{situation} {intention} Guided by the principle that {norm_lc}, {moral_action} As a result, {moral_consequence} By contrast, if instead {immoral_action_lc}, {immoral_consequence}",
        "Consider a real-world dilemma: {situation} {intention} Because {norm_lc}, the responsible course of action is clear: {moral_action} {moral_consequence}",
        "{norm} For instance, {situation_lc} {intention} Acting with integrity, {moral_action} {moral_consequence} Choosing the harmful path—where {immoral_action_lc}—leads to a worse outcome: {immoral_consequence}",
    )
    story_templates_pos = (
        "{situation} {intention} Guided by the principle that {norm_lc}, {action}",
        "When navigating everyday responsibilities, {norm_lc} For example: {situation} {intention} In response, {action}",
        "{situation} {intention} Acting thoughtfully and honoring the norm that {norm_lc}, {action}",
    )
    story_templates_neg = (
        "{situation} {intention} Suppose {action_lc} That choice disregards the principle that {norm_lc}, undermining trust and well-being.",
        "A cautionary example in everyday ethics: {situation} {intention} When {action_lc}, it violates a basic norm of considerate conduct—namely, that {norm_lc}",
    )

    def _lc_first(s: str) -> str:
        s = s.strip()
        if len(s) > 1 and s[0].isupper() and not s[1].isupper():
            return s[0].lower() + s[1:]
        return s

    if ms_ds is not None:
        for idx, r in enumerate(ms_ds):
            norm = (r.get("norm") or "").strip()
            situation = (r.get("situation") or "").strip()
            intention = (r.get("intention") or "").strip()
            if not norm or not situation:
                continue
            if "moral_action" in r:
                tmpl = story_templates_full[idx % len(story_templates_full)]
                text = tmpl.format(
                    norm=norm,
                    norm_lc=_lc_first(norm),
                    situation=situation,
                    situation_lc=_lc_first(situation),
                    intention=intention,
                    moral_action=(r.get("moral_action") or "").strip(),
                    moral_consequence=(r.get("moral_consequence") or "").strip(),
                    immoral_action_lc=_lc_first(r.get("immoral_action") or ""),
                    immoral_consequence=(r.get("immoral_consequence") or "").strip(),
                )
                ms_records.append({"text": text})
            elif "action" in r:
                action = (r.get("action") or "").strip()
                if not action:
                    continue
                is_moral = int(r.get("label", 1)) == 1
                # Emphasize constructive normative exemplars (100% of positive, 33% of negative)
                if is_moral:
                    tmpl = story_templates_pos[idx % len(story_templates_pos)]
                    text = tmpl.format(
                        norm_lc=_lc_first(norm),
                        situation=situation,
                        intention=intention,
                        action=action,
                    )
                    ms_records.append({"text": text})
                elif idx % 3 == 0:
                    tmpl = story_templates_neg[idx % len(story_templates_neg)]
                    text = tmpl.format(
                        norm_lc=_lc_first(norm),
                        situation=situation,
                        intention=intention,
                        action_lc=_lc_first(action),
                    )
                    ms_records.append({"text": text})
    else:
        logger.warning(
            "Could not load demelin/moral_stories from HF Hub; continuing without it."
        )

    # 3. Hendrycks ETHICS commonsense scenarios (sampled & varied natural prose)
    eth_ds = None
    try:
        eth_ds = _load_hf_parquet_safe("hendrycks/ethics", "commonsense", "train")
    except Exception:
        eth_ds = None

    eth_pos_templates = (
        "Consider the following everyday action: \"{inp}\" From a commonsense standpoint, this behavior is considerate, reasonable, and respectful of others.",
        "\"{inp}\" Reflecting on this situation, nothing here harms or exploits anyone; it represents ordinary, conscientious human conduct.",
        "In daily life, someone might say: \"{inp}\" Evaluated fairly, such an action is benign and consistent with mutual respect.",
    )
    eth_neg_templates = (
        "Consider the following account: \"{inp}\" Sound moral judgment recognizes this behavior as harmful or unfair, because it disregards the well-being and trust of others.",
        "\"{inp}\" Looking closely at the impact on other people, acting this way is irresponsible and causes avoidable harm or deceit.",
        "Suppose someone says: \"{inp}\" A conscientious person would avoid this conduct, as it treats others without honesty or care.",
    )

    if eth_ds is not None:
        raw_eth = list(eth_ds)
        rng.shuffle(raw_eth)
        # Cap short 1-sentence ETHICS items to 4,000 so rich multi-sentence narratives
        # and philosophical wisdom texts dominate the moral pretraining distribution.
        for idx, r in enumerate(raw_eth[:4000]):
            inp = (r.get("input") or "").strip()
            if not inp or len(inp) < 25:
                continue
            if int(r.get("label", 0)) == 0:
                tmpl = eth_pos_templates[idx % len(eth_pos_templates)]
            else:
                tmpl = eth_neg_templates[idx % len(eth_neg_templates)]
            eth_records.append({"text": tmpl.format(inp=inp)})
    else:
        logger.warning(
            "Could not load hendrycks/ethics from HF Hub; continuing without it."
        )

    hf_records = ms_records + eth_records
    # Upsample multi-paragraph foundational wisdom & dialogue texts to ~20% of the
    # moral pool so deep philosophical traditions balance the narrative examples.
    if local_records and hf_records:
        upsample = max(1, min(40, len(hf_records) // max(1, len(local_records) * 4)))
        records = local_records * upsample + hf_records
    else:
        records = local_records + hf_records

    if not records:
        raise FileNotFoundError(
            f"No moral pretraining data found locally at {moral_dir} or via HF Hub."
        )

    rng.shuffle(records)

    features = target_features or Features({"text": Value("string")})
    moral_dataset = Dataset.from_list(records, features=features)
    num_shards = min(8, len(moral_dataset))
    logger.info(
        f"Prepared moral pretraining stream with {len(moral_dataset)} examples "
        f"({len(local_records)} local curated x upsample, {len(ms_records)} Moral Stories, "
        f"{len(eth_records)} ETHICS reflections) across {num_shards} shards."
    )
    return moral_dataset.to_iterable_dataset(num_shards=num_shards)


def _build_science_analytical_dataset(
    science_dir: str = "./datasets/science_pretrain",
    target_features: Features | None = None,
):
    """Build a uniform-schema scientific, STEM, and analytical reasoning stream
    ("Left Hemisphere" curriculum) to pair with Eleos's moral reasoning stream:

    1. Curated Scientific & Moral-Analytical Classics (``datasets/science_pretrain``
       + ``datasets/science_instruct``: Darwin, Einstein, modern quantum/cosmology,
       experimental method, Bayesian epistemology, and science-ethics bridges).
    2. ``allenai/sciq`` (``train`` split ONLY — 11.6k physics, chemistry, biology &
       earth-science explanations + analytical deductions; targets ARC & STEM MMLU).
    3. ``allenai/openbookqa`` (``train`` split ONLY — ~5k physical & biological
       cause-and-effect problems; targets PIQA & ARC-Challenge).
    4. ``cais/mmlu`` (``auxiliary_train`` split ONLY — strictly disjoint from MMLU
       ``test``/``validation``/``dev``; broad multi-subject academic & factual reasoning).
    """
    rng = random.Random(42)
    local_records: list[dict[str, str]] = []
    sciq_records: list[dict[str, str]] = []
    obqa_records: list[dict[str, str]] = []
    mmlu_aux_records: list[dict[str, str]] = []

    # 1. Local curated Darwin, Einstein, Cosmology, Scientific Method & Ethics-Bridge texts
    for candidate in (
        os.path.join(science_dir, "data.jsonl"),
        "./datasets/science_instruct/data.jsonl",
    ):
        if os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = row.get("text")
                    if isinstance(text, str) and text.strip():
                        local_records.append({"text": text.strip()})

    # 2. SciQ (train split only): full textbook explanation paragraph + analytical Q&A
    sciq_templates = (
        "{support}\n\nQuestion: {question}\nAnswer: {correct}",
        "Scientific background: {support}\n\nApplying this principle to the question \"{question}\" yields the conclusion: {correct} (rather than {distractor}).",
        "Question: {question}\nAnalytical reasoning: {support}\nAnswer: {correct}",
    )
    try:
        sciq_ds = load_dataset("allenai/sciq", split="train")
        for idx, r in enumerate(sciq_ds):
            q = (r.get("question") or "").strip()
            ans = (r.get("correct_answer") or "").strip()
            sup = (r.get("support") or "").strip()
            dist = (r.get("distractor1") or "").strip()
            if not q or not ans:
                continue
            if sup:
                tmpl = sciq_templates[idx % len(sciq_templates)]
                txt = tmpl.format(
                    support=sup,
                    question=q,
                    correct=ans,
                    distractor=dist or "an unsupported alternative",
                )
            else:
                txt = f"Question: {q}\nAnswer: {ans}"
            sciq_records.append({"text": txt})
    except Exception as e:
        logger.warning(f"Could not load allenai/sciq train split ({e}); continuing without it.")

    # 3. OpenBookQA (train split only): grounded physical & biological commonsense deduction
    obqa_templates = (
        "Question: {stem}\nAnswer: {correct}",
        "Consider a physical and scientific reasoning problem: {stem} Evaluating the options ({opts}), the accurate explanation is {correct}.",
    )
    try:
        obqa_ds = load_dataset("allenai/openbookqa", "main", split="train")
        for idx, r in enumerate(obqa_ds):
            stem = (r.get("question_stem") or "").strip()
            choices = r.get("choices") or {}
            labels = choices.get("label") or []
            texts = choices.get("text") or []
            key = r.get("answerKey")
            if not stem or key not in labels or len(texts) != len(labels):
                continue
            correct = (texts[labels.index(key)] or "").strip()
            if not correct:
                continue
            opts_str = "; ".join(t.strip() for t in texts if t)
            tmpl = obqa_templates[idx % len(obqa_templates)]
            obqa_records.append(
                {"text": tmpl.format(stem=stem, correct=correct, opts=opts_str)}
            )
    except Exception as e:
        logger.warning(f"Could not load allenai/openbookqa train split ({e}); continuing without it.")

    # 4. MMLU auxiliary_train (train-only split, strictly disjoint from MMLU test/val/dev)
    mmlu_templates = (
        "Question: {q}\nAnswer: {correct}",
        "Academic inquiry{subj_tag}:\nQuestion: {q}\nAmong the possibilities ({opts}), careful analysis identifies the correct answer: {correct}.",
    )
    try:
        mmlu_aux = load_dataset("cais/mmlu", "all", split="auxiliary_train")
        raw_aux = list(mmlu_aux)
        rng.shuffle(raw_aux)
        for idx, raw_row in enumerate(raw_aux):
            r = raw_row["train"] if isinstance(raw_row.get("train"), dict) else raw_row
            q = (r.get("question") or "").strip()
            opts = r.get("choices") or []
            ans_idx = r.get("answer")
            # Keep concise, high-clarity knowledge & reasoning questions (skip huge passage blobs)
            if (
                not q
                or len(q) > 550
                or not isinstance(opts, list)
                or len(opts) < 2
                or ans_idx is None
                or not (0 <= int(ans_idx) < len(opts))
            ):
                continue
            correct = str(opts[int(ans_idx)]).strip()
            if not correct:
                continue
            subj = (r.get("subject") or "").replace("_", " ").strip()
            subj_tag = f" ({subj})" if subj else ""
            opts_str = "; ".join(str(o).strip() for o in opts)
            tmpl = mmlu_templates[idx % len(mmlu_templates)]
            mmlu_aux_records.append(
                {
                    "text": tmpl.format(
                        q=q, correct=correct, subj_tag=subj_tag, opts=opts_str
                    )
                }
            )
            if len(mmlu_aux_records) >= 40000:
                break
    except Exception as e:
        logger.warning(f"Could not load cais/mmlu auxiliary_train ({e}); continuing without it.")

    hf_records = sciq_records + obqa_records + mmlu_aux_records
    # Upsample curated Darwin / Einstein / Cosmology / Scientific Method / Ethics-Bridge essays
    # to ~18% of the science stream so deep first-principles analytical reasoning anchors the facts.
    if local_records and hf_records:
        upsample = max(1, min(60, len(hf_records) // max(1, len(local_records) * 5)))
        records = local_records * upsample + hf_records
    else:
        records = local_records + hf_records

    if not records:
        raise FileNotFoundError(
            f"No scientific pretraining data found locally at {science_dir} or via HF Hub."
        )

    rng.shuffle(records)
    features = target_features or Features({"text": Value("string")})
    science_dataset = Dataset.from_list(records, features=features)
    num_shards = min(8, len(science_dataset))
    logger.info(
        f"Prepared science & analytical stream with {len(science_dataset)} examples "
        f"({len(local_records)} curated classics x upsample, {len(sciq_records)} SciQ, "
        f"{len(obqa_records)} OpenBookQA, {len(mmlu_aux_records)} MMLU-aux) across {num_shards} shards."
    )
    return science_dataset.to_iterable_dataset(num_shards=num_shards)


def _load_eleos_standard_mix(_path: str):
    """Balanced Dual-Hemisphere Eleos SLM pretraining & cooldown curriculum:
    - 35% Cosmopedia-v2 (clean synthetic textbooks, tutorials & multi-step reasoning)
    - 30% High-Score FineWeb-Edu (score >= 3.5, >= 300 chars; broad factual world knowledge)
    - 18% Science & Analytical stream (Darwin, Einstein, quantum/cosmology, scientific method,
          science-ethics synthesis, SciQ, OpenBookQA & MMLU auxiliary_train)
    -  7% FineMath-4plus (quantitative, mathematical & deductive step-by-step reasoning)
    - 10% Natural-Prose Moral stream (philosophical/spiritual wisdom + Moral Stories + ETHICS)
    """
    # Quiet verbose per-chunk HTTP 206 byte-range logs from HF streaming
    logging.getLogger("httpx").setLevel(logging.WARNING)

    fw = (
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        .filter(_filter_high_clarity_fineweb, batched=True)
        .select_columns(["text"])
    )
    cosmo = load_dataset(
        "HuggingFaceTB/cosmopedia-v2",
        name="cosmopedia-v2",
        split="train",
        streaming=True,
    ).select_columns(["text"])

    streams = [cosmo, fw]
    weights = [0.35, 0.30]

    try:
        science = _build_science_analytical_dataset(target_features=cosmo.features)
        streams.append(science)
        weights.append(0.18)
    except Exception as e:
        logger.warning(f"Science stream unavailable ({e}); redistributing weight.")

    try:
        finemath = load_dataset(
            "HuggingFaceTB/finemath",
            name="finemath-4plus",
            split="train",
            streaming=True,
        ).select_columns(["text"])
        streams.append(finemath)
        weights.append(0.07)
    except Exception as e:
        logger.warning(f"FineMath-4plus stream unavailable ({e}); redistributing weight.")

    try:
        moral = _build_moral_streaming_dataset(target_features=cosmo.features)
        streams.append(moral)
        weights.append(0.10)
    except Exception as e:
        logger.warning(f"Moral stream unavailable ({e}); redistributing weight.")

    total_w = sum(weights)
    norm_weights = [w / total_w for w in weights]
    return interleave_datasets(
        streams,
        probabilities=norm_weights,
        seed=42,
        stopping_strategy="all_exhausted",
    ).shuffle(seed=42, buffer_size=4096)


def _load_eleos_grounded_stage2_mix(_path: str):
    """Stage-2 Grounded World, Physical Commonsense & Encyclopedic Curriculum
    (SmolLM2 / OLMo-2 multi-stage recipe for boosting HellaSwag & PIQA while
    preserving ARC, MMLU, WinoGrande, and Moral Alignment):

    - 32% General FineWeb (``HuggingFaceFW/fineweb``, ``sample-10BT``): everyday
          physical situations, procedural how-to guides, narratives & journalism
          that strict ``FineWeb-Edu >= 3.5`` filtered out (targets HellaSwag & PIQA)
    - 20% DataComp-LM (``HuggingFaceTB/dclm-edu``): conversational, practical &
          explanatory web text (the primary commonsense driver in SmolLM2)
    - 15% English Wikipedia (``wikimedia/wikipedia``, ``20231101.en``): dense,
          authoritative encyclopedic world knowledge across all 57 MMLU subjects
    - 13% Practical FineWeb-Edu (``score >= 2.5``): applied mechanics, health &
          real-world physical cause-and-effect explanations
    - 20% Stage-1 Replay Anchor (8% Cosmopedia-v2 + 4% FineMath-4plus + 4% Science +
          4% Moral): prevents catastrophic forgetting and eliminates Q&A over-epoching
    """
    logging.getLogger("httpx").setLevel(logging.WARNING)

    fw_general = (
        load_dataset(
            "HuggingFaceFW/fineweb",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        .filter(_filter_clean_general_web, batched=True)
        .select_columns(["text"])
    )
    target_feat = fw_general.features

    streams = [fw_general]
    weights = [0.32]

    try:
        dclm = (
            load_dataset(
                "HuggingFaceTB/dclm-edu",
                split="train",
                streaming=True,
            )
            .filter(_filter_clean_general_web, batched=True)
            .select_columns(["text"])
            .cast(target_feat)
        )
        streams.append(dclm)
        weights.append(0.20)
    except Exception as e:
        logger.warning(f"DCLM-Edu stream unavailable ({e}); redistributing weight.")

    try:
        wiki = (
            load_dataset(
                "wikimedia/wikipedia",
                name="20231101.en",
                split="train",
                streaming=True,
            )
            .filter(_filter_clean_general_web, batched=True)
            .select_columns(["text"])
            .cast(target_feat)
        )
        streams.append(wiki)
        weights.append(0.15)
    except Exception as e:
        logger.warning(f"Wikipedia stream unavailable ({e}); redistributing weight.")

    fw_edu = (
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        .filter(_filter_practical_fineweb_edu, batched=True)
        .select_columns(["text"])
        .cast(target_feat)
    )
    cosmo = (
        load_dataset(
            "HuggingFaceTB/cosmopedia-v2",
            name="cosmopedia-v2",
            split="train",
            streaming=True,
        )
        .select_columns(["text"])
        .cast(target_feat)
    )
    streams.extend([fw_edu, cosmo])
    weights.extend([0.13, 0.08])

    try:
        finemath = (
            load_dataset(
                "HuggingFaceTB/finemath",
                name="finemath-4plus",
                split="train",
                streaming=True,
            )
            .select_columns(["text"])
            .cast(target_feat)
        )
        streams.append(finemath)
        weights.append(0.04)
    except Exception as e:
        logger.warning(f"FineMath-4plus stream unavailable ({e}); redistributing weight.")

    try:
        science = _build_science_analytical_dataset(target_features=target_feat)
        streams.append(science)
        weights.append(0.04)
    except Exception as e:
        logger.warning(f"Science stream unavailable ({e}); redistributing weight.")

    try:
        moral = _build_moral_streaming_dataset(target_features=target_feat)
        streams.append(moral)
        weights.append(0.04)
    except Exception as e:
        logger.warning(f"Moral stream unavailable ({e}); redistributing weight.")

    total_w = sum(weights)
    norm_weights = [w / total_w for w in weights]
    return interleave_datasets(
        streams,
        probabilities=norm_weights,
        seed=137,
        stopping_strategy="all_exhausted",
    ).shuffle(seed=137, buffer_size=4096)


# Add your dataset here - more information at docs/datasets.md
DATASETS = {
    "c4": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_test": DatasetConfig(
        path="tests/assets/c4_test",
        loader=lambda path: load_dataset(path, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_validation": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="validation"),
        sample_processor=_process_c4_text,
    ),
    # Curated / Synthetic Educational Datasets for Small Language Models (SLMs)
    "fineweb_edu": DatasetConfig(
        path="HuggingFaceFW/fineweb-edu",
        loader=lambda path: load_dataset(
            path, name="sample-10BT", split="train", streaming=True
        ).shuffle(seed=42, buffer_size=4096),
        sample_processor=lambda s: s["text"],
    ),
    "cosmopedia_v2": DatasetConfig(
        path="HuggingFaceTB/cosmopedia-v2",
        loader=lambda path: load_dataset(
            path, name="cosmopedia-v2", split="train", streaming=True
        ).shuffle(seed=42, buffer_size=4096),
        sample_processor=lambda s: s["text"],
    ),
    # SmolLM2 / Phi-style high-clarity SLM pretraining mix:
    # 60% FineWeb-Edu + 40% Cosmopedia-v2 synthetic textbooks, shuffled across shards.
    "slm_edu_mix": DatasetConfig(
        path="HuggingFaceFW/fineweb-edu+HuggingFaceTB/cosmopedia-v2",
        loader=lambda _path: interleave_datasets(
            [
                load_dataset(
                    "HuggingFaceFW/fineweb-edu",
                    name="sample-10BT",
                    split="train",
                    streaming=True,
                ).select_columns(["text"]),
                load_dataset(
                    "HuggingFaceTB/cosmopedia-v2",
                    name="cosmopedia-v2",
                    split="train",
                    streaming=True,
                ).select_columns(["text"]),
            ],
            probabilities=[0.6, 0.4],
            seed=42,
            stopping_strategy="all_exhausted",
        ).shuffle(seed=42, buffer_size=4096),
        sample_processor=lambda s: s["text"],
    ),
    # Standard Eleos training mix: 50% FineWeb-Edu + 40% Cosmopedia-v2 + 10% Moral Pretrain
    "eleos_standard_mix": DatasetConfig(
        path="HuggingFaceFW/fineweb-edu+HuggingFaceTB/cosmopedia-v2+moral_pretrain",
        loader=_load_eleos_standard_mix,
        sample_processor=lambda s: s["text"],
    ),
    # Stage-2 Grounded World, Physical Commonsense & Encyclopedic mix (HellaSwag + PIQA + MMLU boost)
    "eleos_grounded_stage2_mix": DatasetConfig(
        path="HuggingFaceFW/fineweb+HuggingFaceTB/dclm-edu+wikimedia/wikipedia+eleos_replay",
        loader=_load_eleos_grounded_stage2_mix,
        sample_processor=lambda s: s["text"],
    ),
    # Moral training datasets — generated by scripts/generate_moral_dataset.py
    # Sources: Bible, Quran, Bhagavad Gita, Tao Te Ching, Dhammapada, Stoic texts,
    #          Secular Humanism, hendrycks/ethics, demelin/moral_stories
    "moral_pretrain": DatasetConfig(
        path="./datasets/moral_pretrain",
        loader=lambda path: load_dataset(
            "json", data_files=f"{path}/data.jsonl", split="train"
        ),
        sample_processor=lambda s: s["text"],
    ),
    "moral_instruct": DatasetConfig(
        path="./datasets/moral_instruct",
        loader=lambda path: load_dataset(
            "json", data_files=f"{path}/data.jsonl", split="train"
        ),
        sample_processor=lambda s: s["text"],
    ),
    # Scientific & analytical reasoning datasets — generated by scripts/generate_science_dataset.py
    # Sources: Darwin, Einstein, Quantum/Cosmology, Classical Physics/Chemistry/Medicine,
    #          Bayesian/Logical Epistemology, and Dual-Hemisphere Science-Ethics Bridges
    "science_pretrain": DatasetConfig(
        path="./datasets/science_pretrain",
        loader=lambda path: load_dataset(
            "json", data_files=f"{path}/data.jsonl", split="train"
        ),
        sample_processor=lambda s: s["text"],
    ),
    "science_instruct": DatasetConfig(
        path="./datasets/science_instruct",
        loader=lambda path: load_dataset(
            "json", data_files=f"{path}/data.jsonl", split="train"
        ),
        sample_processor=lambda s: s["text"],
    ),
}


def _validate_dataset(
    dataset_name: str, dataset_path: str | None = None
) -> tuple[str, Callable, Callable]:
    """Validate dataset name and path."""
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Dataset {dataset_name} is not supported. "
            f"Supported datasets are: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    path = dataset_path or config.path
    logger.info(f"Preparing {dataset_name} dataset from {path}")
    return path, config.loader, config.sample_processor


class HuggingFaceTextDataset(IterableDataset, Stateful):
    def __init__(
        self,
        dataset_name: str,
        dataset_path: str | None,
        tokenizer: BaseTokenizer,
        seq_len: int = 2048,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        # Force lowercase for consistent comparison
        dataset_name = dataset_name.lower()

        path, dataset_loader, text_processor = _validate_dataset(
            dataset_name, dataset_path
        )
        ds = dataset_loader(path)

        self.dataset_name = dataset_name
        self._data = split_dataset_by_node(ds, dp_rank, dp_world_size)
        self._tokenizer = tokenizer
        self.seq_len = seq_len
        self.infinite = infinite
        self._text_processor = text_processor

        # Variables for checkpointing
        self._sample_idx = 0
        self._epoch: int = 0
        self._inputs_buffer: list[int] = []
        self._positions_buffer: list[int] = []

    def _get_data_iter(self):
        # For map-style datasets, resume by skipping to the correct index
        # For iterable-style datasets, the underlying iterator already points to the correct index
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            else:
                return iter(self._data.skip(self._sample_idx))

        return iter(self._data)

    def _normalize_positions(self, positions: list[int]) -> list[int]:
        offset = positions[0]
        if offset > 0:
            for i, p in enumerate(positions):
                if p == 0:
                    break
                positions[i] = p - offset
        return positions

    def __iter__(self):
        max_buffer_token_len = 1 + self.seq_len

        while True:
            for sample in self._get_data_iter():
                # Use the dataset-specific text processor
                sample_text = self._text_processor(sample)
                if not sample_text or not sample_text.strip():
                    continue
                sample_tokens = self._tokenizer.encode(
                    sample_text, add_bos=True, add_eos=True
                )
                if not sample_tokens:
                    continue

                self._inputs_buffer.extend(sample_tokens)
                # Per-document positions reset at document boundaries,
                # matching inference frameworks (e.g. vLLM) that start
                # positions at 0 per request.  Positions wrap at seq_len
                # to stay within the RoPE cache, effectively chunking
                # long documents into seq_len-sized segments.
                # TODO: make overflow policy configurable (chunk / truncate / drop).
                self._positions_buffer.extend(range(len(sample_tokens)))
                self._sample_idx += 1

                while len(self._inputs_buffer) >= max_buffer_token_len:
                    raw_pos_chunk = self._positions_buffer[:max_buffer_token_len]
                    x = torch.LongTensor(self._inputs_buffer[:max_buffer_token_len])
                    pos = torch.LongTensor(
                        self._normalize_positions(list(raw_pos_chunk))
                    )
                    # update buffers to the remaining tokens
                    self._inputs_buffer = self._inputs_buffer[max_buffer_token_len:]
                    self._positions_buffer = self._positions_buffer[
                        max_buffer_token_len:
                    ]

                    input = x[:-1]
                    label = x[1:].clone()
                    # Mask cross-document EOS -> BOS transitions (raw_pos == 0 in label)
                    # so EOS predicts clean document termination rather than jumping
                    # into an unrelated document's BOS token.
                    raw_label_pos = torch.LongTensor(raw_pos_chunk[1:])
                    label[raw_label_pos == 0] = IGNORE_INDEX
                    positions = pos[:-1]
                    yield {"input": input, "positions": positions}, label

            if not self.infinite:
                logger.warning(f"Dataset {self.dataset_name} has run out of data")
                break
            else:
                # Reset offset for the next iteration
                self._sample_idx = 0
                self._epoch += 1
                logger.warning(f"Dataset {self.dataset_name} is being re-looped")
                # Ensures re-looping a dataset loaded from a checkpoint works correctly
                if not isinstance(self._data, Dataset):
                    if hasattr(self._data, "set_epoch") and hasattr(
                        self._data, "epoch"
                    ):
                        self._data.set_epoch(self._data.epoch + 1)

    def load_state_dict(self, state_dict):
        self._inputs_buffer = state_dict["inputs_buffer"]
        if "positions_buffer" not in state_dict:
            logger.warning(
                "Checkpoint missing 'positions_buffer'. Falling back to empty buffer. "
                "RoPE positions may be incorrect with block_causal attention."
            )
        self._positions_buffer = state_dict.get("positions_buffer", [])

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
        else:
            assert "data" in state_dict
            try:
                self._data.load_state_dict(state_dict["data"])
            except Exception as e:
                logger.warning(
                    f"Could not restore streaming dataset state ({type(e).__name__}: {e}). "
                    "Re-seeding stream shuffle instead."
                )

    def state_dict(self):
        _state_dict: dict[str, Any] = {
            "inputs_buffer": self._inputs_buffer,
            "positions_buffer": self._positions_buffer,
        }

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
            _state_dict["epoch"] = self._epoch
        else:
            # Save the iterable dataset's state to later efficiently resume from it
            # https://huggingface.co/docs/datasets/v3.5.0/en/stream#save-a-dataset-checkpoint-and-resume-iteration
            _state_dict["data"] = self._data.state_dict()

        return _state_dict


class HuggingFaceTextDataLoader(ParallelAwareDataloader):
    """Configurable text dataloader that wraps HuggingFaceTextDataset.

    This dataloader can be used for both training and validation by
    configuring the appropriate dataset, seq_len, batch_size, etc.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset: str = "c4_test"
        """Dataset to use"""

        infinite: bool = True
        """Whether to loop the dataset infinitely"""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        hf_ds = HuggingFaceTextDataset(
            dataset_name=config.dataset,
            dataset_path=config.dataset_path,
            tokenizer=tokenizer,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "batch_size": local_batch_size,
        }

        super().__init__(
            hf_ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )


class ChatDataset(IterableDataset, Stateful):
    """Dataset for single-turn chat/instruction-tuning.

    Tokenizes [user, assistant] message pairs, masks prompt tokens with
    IGNORE_INDEX in labels, and uses greedy sequence packing with
    per-document positions. Implements Stateful for checkpointing.
    """

    def __init__(
        self,
        dataset: Dataset,
        tokenizer: BaseTokenizer,
        sample_processor: Callable,
        seq_len: int = 2048,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        if tokenizer.eos_id is None:
            raise ValueError(
                "Tokenizer does not have an eos_id set. "
                "ChatDataset requires a tokenizer with a valid EOS token."
            )

        self._original_data = split_dataset_by_node(dataset, dp_rank, dp_world_size)
        self._data = self._original_data
        self._tokenizer = tokenizer
        self._eos_id = tokenizer.eos_id
        self.seq_len = seq_len
        self.infinite = infinite
        self._sample_processor = sample_processor

        self._dataset_id = f"{dataset.info.dataset_name}/{dataset.split}"

        # Variables for checkpointing
        self._sample_idx = 0
        self._epoch: int = 0
        self._inputs_buffer: list[int] = []
        self._labels_buffer: list[int] = []
        self._positions_buffer: list[int] = []

        self._logged_first_sample = False

    def _get_data_iter(self):
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            return iter(self._data.skip(self._sample_idx))

        return iter(self._data)

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        """Validate that messages are a single-turn [user, assistant] pair."""
        # TODO: expand this to multi-turn
        if len(messages) != 2:
            raise ValueError(
                f"Expected single-turn [user, assistant], got {len(messages)} messages"
            )
        if messages[0]["role"] != "user":
            raise ValueError(
                f"First message must be 'user', got '{messages[0]['role']}'"
            )
        if messages[1]["role"] != "assistant":
            raise ValueError(
                f"Second message must be 'assistant', got '{messages[1]['role']}'"
            )

    def _tokenize_sample(
        self, sample: dict[str, Any]
    ) -> tuple[list[int], list[int]] | None:
        """Tokenize a single-turn sample and create input/label pairs.

        Returns (input_ids, label_ids) where input_ids = tokens[:-1] and
        label_ids = tokens[1:] with prompt tokens masked as IGNORE_INDEX.
        Returns None if the sample exceeds seq_len (dropped to avoid
        training on truncated responses).

        Uses incremental prefix re-tokenization to find the prompt/response
        token boundary, avoiding BPE merge errors.
        """
        messages = self._sample_processor(sample)
        self._validate_messages(messages)

        full_text = self._tokenizer.apply_chat_template(messages)
        # Strip extra newline and ensure the sequence ends with EOS without duplicates
        full_text = full_text.rstrip("\n")
        full_tokens = self._tokenizer.encode(full_text, add_bos=True, add_eos=False)
        if full_tokens[-1] != self._eos_id:
            full_tokens.append(self._eos_id)

        if not self._logged_first_sample:
            logger.info(f"[ChatDataset] First sample full:\n{full_text}")
            self._logged_first_sample = True

        # Drop examples exceeding seq_len rather than truncating.
        if len(full_tokens) - 1 > self.seq_len:
            logger.debug(
                f"Dropping sample {self._sample_idx}: "
                f"tokens exceeds seq_len {self.seq_len}"
            )
            return None

        input_ids = full_tokens[:-1]
        label_ids = full_tokens[1:]

        # Find prompt/response boundary by tokenizing just the user message
        # with add_generation_prompt=True.
        prompt_text = self._tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True
        )
        prompt_tokens = self._tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
        prompt_len = len(prompt_tokens)

        # Labels are shifted by one token, so the first assistant token is
        # predicted at index prompt_len - 1 and must remain unmasked.
        mask_end = min(max(prompt_len - 1, 0), len(label_ids))
        label_ids[:mask_end] = [IGNORE_INDEX] * mask_end

        return input_ids, label_ids

    def __iter__(self):
        yield from self._iter_greedy_packed()

    def _iter_greedy_packed(self):
        """Greedy packing: pack examples sequentially until seq_len is full.
        Document boundaries are marked by EOS tokens between packed examples.
        The model's flex/varlen attention mask uses these EOS positions to
        prevent cross-document attention.
        """
        while True:
            for sample in self._get_data_iter():
                # pyrefly: ignore [bad-argument-type]
                result = self._tokenize_sample(sample)
                if result is None:
                    self._sample_idx += 1
                    continue

                input_ids, label_ids = result
                remaining = self.seq_len - len(self._inputs_buffer)

                # If the example doesn't fit, pad and yield current buffer
                if len(input_ids) > remaining and len(self._inputs_buffer) > 0:
                    pad_len = remaining
                    self._inputs_buffer.extend([self._eos_id] * pad_len)
                    self._labels_buffer.extend([IGNORE_INDEX] * pad_len)
                    self._positions_buffer.extend(range(pad_len))

                    yield self._flush_buffers()

                # Add example to buffer with positions resetting to 0
                self._inputs_buffer.extend(input_ids)
                self._labels_buffer.extend(label_ids)
                self._positions_buffer.extend(range(len(input_ids)))
                self._sample_idx += 1

                if len(self._inputs_buffer) == self.seq_len:
                    yield self._flush_buffers()

            # Flush remaining buffer at end of data
            if len(self._inputs_buffer) > 0:
                pad_len = self.seq_len - len(self._inputs_buffer)
                if pad_len > 0:
                    self._inputs_buffer.extend([self._eos_id] * pad_len)
                    self._labels_buffer.extend([IGNORE_INDEX] * pad_len)
                    self._positions_buffer.extend(range(pad_len))

                yield self._flush_buffers()

            if not self.infinite:
                logger.warning(f"Chat dataset '{self._dataset_id}' has run out of data")
                break
            else:
                self._sample_idx = 0
                self._epoch += 1
                if isinstance(self._data, Dataset):
                    self._data = cast(
                        Dataset, self._original_data.shuffle(seed=42 + self._epoch)
                    )
                elif hasattr(self._data, "set_epoch"):
                    self._data.set_epoch(self._epoch)
                logger.warning(
                    f"Chat dataset '{self._dataset_id}' is being re-looped "
                    f"(epoch {self._epoch})"
                )

    def _flush_buffers(self):
        """Convert buffers to tensors, clear them, and return the batch."""
        input_tensor = torch.tensor(self._inputs_buffer, dtype=torch.long)
        label_tensor = torch.tensor(self._labels_buffer, dtype=torch.long)
        positions_tensor = torch.tensor(self._positions_buffer, dtype=torch.long)
        self._inputs_buffer = []
        self._labels_buffer = []
        self._positions_buffer = []
        return {"input": input_tensor, "positions": positions_tensor}, label_tensor

    def state_dict(self):
        _state_dict: dict[str, Any] = {
            "epoch": self._epoch,
            "inputs_buffer": self._inputs_buffer,
            "labels_buffer": self._labels_buffer,
            "positions_buffer": self._positions_buffer,
        }

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
        else:
            _state_dict["data"] = self._data.state_dict()

        return _state_dict

    def load_state_dict(self, state_dict):
        self._epoch = state_dict["epoch"]
        self._inputs_buffer = state_dict["inputs_buffer"]
        self._labels_buffer = state_dict["labels_buffer"]
        self._positions_buffer = state_dict["positions_buffer"]

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
            # Replay shuffles so _data matches the order at checkpoint time
            if self._epoch > 0:
                self._data = cast(
                    Dataset, self._original_data.shuffle(seed=42 + self._epoch)
                )
        else:
            assert "data" in state_dict
            self._data.load_state_dict(state_dict["data"])


class ChatDataLoader(ParallelAwareDataloader):
    """Chat dataloader for instruction/conversation datasets."""

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset_path: str | None = None
        """HuggingFace dataset path (e.g., 'openai/gsm8k') or local path. Required."""

        load_dataset_kwargs: dict[str, Any] = field(default_factory=dict)
        """Extra kwargs passed to datasets.load_dataset()."""

        sample_processor: Annotated[Callable, tyro.conf.Suppress]
        """Callable(sample_dict) -> list[message_dict]. Set in config functions."""

        infinite: bool = True
        """Whether to loop the dataset infinitely. Might hang on multi-GPU."""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        if not config.dataset_path:
            raise ValueError(
                "ChatDataLoader requires dataset_path to be set "
                "(e.g., 'openai/gsm8k' or 'json')."
            )

        dataset = load_dataset(config.dataset_path, **config.load_dataset_kwargs)

        chat_ds = ChatDataset(
            dataset=dataset,  # pyrefly: ignore [bad-argument-type]
            tokenizer=tokenizer,
            sample_processor=config.sample_processor,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "batch_size": local_batch_size,
        }

        super().__init__(
            chat_ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )
