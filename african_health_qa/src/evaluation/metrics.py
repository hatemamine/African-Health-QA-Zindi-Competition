"""
Evaluation metrics for multilingual generative health QA.

Metrics:
  - ROUGE-L        (n-gram recall, primary Zindi metric)
  - chrF++         (character n-gram F-score, better for morphologically rich langs)
  - BERTScore F1   (semantic similarity using multilingual embeddings)
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF
from bert_score import score as bert_score_fn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

_ROUGE  = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
_CHRF   = CHRF(word_order=2)   # chrF++ (word_order=2 adds word n-grams)


# ─── Metric functions ─────────────────────────────────────────────────────────

def rouge_l(hypothesis: str, reference: str) -> float:
    return _ROUGE.score(reference, hypothesis)["rougeL"].fmeasure


def chrf_plus_plus(hypothesis: str, reference: str) -> float:
    return _CHRF.sentence_score(hypothesis, [reference]).score


def compute_bertscore(
    hypotheses: list[str],
    references: list[str],
    lang: str = "multilingual",
    device: str = "cpu",
) -> list[float]:
    """BERTScore F1 using microsoft/deberta-xlarge-mnli as backbone."""
    _, _, F1 = bert_score_fn(
        hypotheses, references,
        lang=lang,
        model_type="microsoft/deberta-xlarge-mnli",
        device=device,
        verbose=False,
    )
    return F1.tolist()


# ─── Inference: generate answers from model ───────────────────────────────────

@torch.no_grad()
def generate_answers(
    model:      PreTrainedModel,
    tokenizer:  PreTrainedTokenizerBase,
    dataset,
    cfg:        dict,
    device:     str = "cuda",
    batch_size: int = 8,
) -> list[str]:
    """
    Generate answers for all samples in `dataset`.
    Handles both seq2seq (mT5) and causal LM (aya-expanse).
    """
    from torch.utils.data import DataLoader
    model.eval()
    gen_cfg = cfg["generation"]
    model_type = cfg["model_type"]

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_answers: list[str] = []

    for batch in loader:
        input_ids  = batch["input_ids"].to(device)
        attn_mask  = batch["attention_mask"].to(device)

        if model_type == "seq2seq":
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=gen_cfg.get("max_new_tokens", 512),
                num_beams=gen_cfg.get("num_beams", 4),
                length_penalty=gen_cfg.get("length_penalty", 1.0),
                no_repeat_ngram_size=gen_cfg.get("no_repeat_ngram_size", 3),
                early_stopping=gen_cfg.get("early_stopping", True),
            )
        else:
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=gen_cfg.get("max_new_tokens", 512),
                num_beams=gen_cfg.get("num_beams", 1),
                do_sample=gen_cfg.get("do_sample", True),
                temperature=gen_cfg.get("temperature", 0.3),
                top_p=gen_cfg.get("top_p", 0.9),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            # For causal LM, strip the prompt tokens from output
            prompt_len = input_ids.shape[1]
            out_ids    = out_ids[:, prompt_len:]

        decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        all_answers.extend(decoded)

    return all_answers


# ─── Full evaluation report ───────────────────────────────────────────────────

def evaluate_predictions(
    predictions: list[str],
    references:  list[str],
    languages:   list[str],
    device:      str = "cpu",
    run_bertscore: bool = True,
) -> dict:
    """
    Compute per-language and overall ROUGE-L, chrF++, BERTScore.
    Returns a nested dict: {lang: {metric: score}, "overall": {metric: score}}
    """
    assert len(predictions) == len(references) == len(languages)

    # Per-sample scores
    rouge_scores = [rouge_l(p, r) for p, r in zip(predictions, references)]
    chrf_scores  = [chrf_plus_plus(p, r) for p, r in zip(predictions, references)]

    if run_bertscore:
        bert_scores = compute_bertscore(predictions, references, device=device)
    else:
        bert_scores = [0.0] * len(predictions)

    # Aggregate
    lang_metrics: dict[str, dict] = defaultdict(lambda: {"rouge_l": [], "chrf": [], "bertscore": []})
    for lang, r, c, b in zip(languages, rouge_scores, chrf_scores, bert_scores):
        lang_metrics[lang]["rouge_l"].append(r)
        lang_metrics[lang]["chrf"].append(c)
        lang_metrics[lang]["bertscore"].append(b)

    results = {}
    for lang, vals in lang_metrics.items():
        results[lang] = {
            "rouge_l":   float(np.mean(vals["rouge_l"])),
            "chrf":      float(np.mean(vals["chrf"])),
            "bertscore": float(np.mean(vals["bertscore"])),
            "n_samples": len(vals["rouge_l"]),
        }

    results["overall"] = {
        "rouge_l":   float(np.mean(rouge_scores)),
        "chrf":      float(np.mean(chrf_scores)),
        "bertscore": float(np.mean(bert_scores)),
        "n_samples": len(predictions),
    }
    return results


def print_evaluation_report(results: dict) -> None:
    """Pretty-print a per-language evaluation table."""
    print(f"\n{'Language':<14} {'ROUGE-L':>8} {'chrF++':>8} {'BERTScore':>10} {'N':>6}")
    print("─" * 50)
    for lang, metrics in results.items():
        if lang == "overall":
            continue
        print(
            f"{lang:<14} {metrics['rouge_l']:>8.4f} {metrics['chrf']:>8.2f} "
            f"{metrics['bertscore']:>10.4f} {metrics['n_samples']:>6}"
        )
    print("─" * 50)
    ov = results["overall"]
    print(
        f"{'OVERALL':<14} {ov['rouge_l']:>8.4f} {ov['chrf']:>8.2f} "
        f"{ov['bertscore']:>10.4f} {ov['n_samples']:>6}"
    )
    print()
