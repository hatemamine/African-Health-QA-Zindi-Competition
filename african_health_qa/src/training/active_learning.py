"""
Self-Active Learning for multilingual African Health QA.

Directly inspired by AfroLM (Dossou et al., arXiv 2211.03263):

  Round r:
    1. Split data:  D_train (80%) + D_held (20%)  [random, per language]
    2. Fine-tune model M on D_train
    3. Score D_held with M → pick the m most uncertain samples (Algorithm 1
       analogue for *fine-tuning* rather than pre-training)
    4. Optionally augment those samples via iterative MLM masking (§3 & Alg 1)
    5. Add selected + augmented samples to D_train → next round

Key differences from the AfroLM paper:
  • We adapt the loop for *supervised fine-tuning* (not MLM pre-training)
  • Uncertainty is measured by prediction-entropy over the 4 MCQ choices
    rather than MLM perplexity
  • Data augmentation generates paraphrases of question / choice text via the
    backbone's MLM head, preserving the original answer label
"""

from __future__ import annotations

import copy
import logging
import os
import random
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, pipeline

logger = logging.getLogger(__name__)


# ─── Uncertainty strategies ───────────────────────────────────────────────────

def _entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy H = -Σ p log p over choice dimension (N, C) → (N,)."""
    probs = np.clip(probs, 1e-12, 1.0)
    return -(probs * np.log(probs)).sum(axis=-1)


def _least_confidence(probs: np.ndarray) -> np.ndarray:
    return 1.0 - probs.max(axis=-1)


def _margin(probs: np.ndarray) -> np.ndarray:
    sorted_p = np.sort(probs, axis=-1)
    return sorted_p[:, -1] - sorted_p[:, -2]  # lower margin → more uncertain


_STRATEGIES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "entropy":           _entropy,
    "least_confidence":  _least_confidence,
    "margin":            lambda p: -_margin(p),  # negate so high = uncertain
}


# ─── MLM-based data augmentation (AfroLM Algorithm 1 adapted) ─────────────────

def _augment_text_mlm(
    texts: list[str],
    fill_mask,
    mask_ratio: float = 0.15,
) -> list[str]:
    """
    Generate one paraphrase per input text using iterative masked-token
    prediction — the core data-generation step from AfroLM Algorithm 1.

    For each sentence s of length n:
      ts  = ceil(n * mask_ratio) + 1    tokens to replace
      For i in range(ts):
        mask the (n - ts + i)-th position
        predict the top-1 fill and replace
    This progressively reconstructs the tail of the sentence with model
    predictions, producing a new sentence that stays semantically close
    but lexically varied.
    """
    augmented: list[str] = []
    for text in texts:
        words = text.split()
        n = len(words)
        if n < 4:
            augmented.append(text)
            continue
        ts = max(1, int(np.ceil(n * mask_ratio)))
        # Keep first (n-ts) words as prompt, iteratively predict the rest
        prompt_words = words[: n - ts]
        for _ in range(ts):
            masked = " ".join(prompt_words) + " [MASK]"
            try:
                result = fill_mask(masked, top_k=1)
                token  = result[0]["token_str"].strip()
                if token:
                    prompt_words.append(token)
                else:
                    prompt_words.append(words[len(prompt_words)])
            except Exception:
                prompt_words.append(words[len(prompt_words)] if len(prompt_words) < n else "")
        augmented.append(" ".join(prompt_words[:n]))
    return augmented


# ─── ActiveLearner ────────────────────────────────────────────────────────────

class ActiveLearner:
    """
    Manages iterative fine-tuning rounds with uncertainty-based sample
    selection and optional MLM augmentation.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        build_dataset_fn: Callable[[pd.DataFrame], object],
        trainer_factory_fn: Callable[[PreTrainedModel, object, object], object],
        cfg: dict,
    ) -> None:
        """
        Parameters
        ----------
        build_dataset_fn    : callable(df) → HealthQADataset
        trainer_factory_fn  : callable(model, train_ds, val_ds) → QATrainer
        """
        self.model             = model
        self.tokenizer         = tokenizer
        self.train_df          = train_df.copy()
        self.val_df            = val_df.copy()
        self.build_dataset     = build_dataset_fn
        self.trainer_factory   = trainer_factory_fn
        self.cfg               = cfg
        self.al_cfg            = cfg["active_learning"]
        self.results: list[dict] = []

    # ── public entry point ────────────────────────────────────────────────────

    def run(self, output_base: str = "outputs/al_rounds") -> PreTrainedModel:
        """Execute all active-learning rounds; returns best fine-tuned model."""
        num_rounds      = self.al_cfg["num_rounds"]
        strategy        = self.al_cfg["strategy"]
        samples_per_rnd = self.al_cfg["samples_per_round"]
        aug_enabled     = self.al_cfg["augmentation"]["enabled"]
        mask_ratio      = self.al_cfg["augmentation"]["mask_ratio"]

        assert strategy in _STRATEGIES, f"Unknown strategy: {strategy}"
        score_fn = _STRATEGIES[strategy]

        # Build initial hold-out pool from training set
        init_ratio = self.al_cfg["initial_train_ratio"]
        labelled_df = self.train_df.sample(frac=init_ratio, random_state=42)
        held_df     = self.train_df.drop(labelled_df.index).reset_index(drop=True)
        labelled_df = labelled_df.reset_index(drop=True)

        best_model     = copy.deepcopy(self.model)
        best_accuracy  = 0.0

        for rnd in range(num_rounds):
            round_dir = os.path.join(output_base, f"round_{rnd}")
            logger.info(
                "AL Round %d/%d | labelled=%d | pool=%d",
                rnd + 1, num_rounds, len(labelled_df), len(held_df),
            )

            # ── Step 1: train on current labelled set ─────────────────────────
            train_ds = self.build_dataset(labelled_df)
            val_ds   = self.build_dataset(self.val_df)
            trainer  = self.trainer_factory(self.model, train_ds, val_ds)
            trainer.train(output_dir=round_dir)

            metrics = trainer.evaluate()
            acc = metrics.get("eval_accuracy", 0.0)
            logger.info("Round %d accuracy: %.4f", rnd + 1, acc)
            self.results.append({"round": rnd, "accuracy": acc, "labelled_size": len(labelled_df)})

            if acc > best_accuracy:
                best_accuracy = acc
                best_model = copy.deepcopy(self.model)

            if len(held_df) == 0:
                logger.info("Held-out pool exhausted; stopping AL.")
                break

            # ── Step 2: score held-out pool ───────────────────────────────────
            held_ds  = self.build_dataset(held_df)
            logits   = trainer.predict_logits(held_ds)
            probs    = _softmax(logits)
            scores   = score_fn(probs)          # higher = more uncertain

            # Select top-k uncertain samples
            n_select = min(samples_per_rnd, len(held_df))
            top_idx  = np.argsort(scores)[-n_select:][::-1]
            selected = held_df.iloc[top_idx].copy()
            held_df  = held_df.drop(held_df.index[top_idx]).reset_index(drop=True)

            # ── Step 3: optional MLM augmentation (AfroLM Algorithm 1) ───────
            if aug_enabled and len(selected) > 0:
                selected = self._augment(selected, mask_ratio)

            labelled_df = pd.concat([labelled_df, selected], ignore_index=True)

        self.model = best_model
        logger.info("Best AL accuracy: %.4f", best_accuracy)
        return self.model

    # ── internal helpers ──────────────────────────────────────────────────────

    def _augment(self, df: pd.DataFrame, mask_ratio: float) -> pd.DataFrame:
        """Generate one augmented copy per row using MLM fill-mask."""
        q_col  = self.cfg["data"]["question_col"]
        c_cols = self.cfg["data"]["choice_cols"]

        try:
            filler = pipeline(
                "fill-mask",
                model=self.model.encoder
                      if hasattr(self.model, "encoder")
                      else self.cfg["model"]["name"],
                tokenizer=self.tokenizer,
                device=0 if torch.cuda.is_available() else -1,
            )
        except Exception as e:
            logger.warning("MLM augmentation pipeline failed (%s); skipping.", e)
            return df

        aug_df = df.copy()
        aug_df[q_col] = _augment_text_mlm(df[q_col].tolist(), filler, mask_ratio)
        for c in c_cols:
            if c in aug_df.columns:
                aug_df[c] = _augment_text_mlm(df[c].tolist(), filler, mask_ratio)
        # Preserve original labels — augmented samples keep the same answer
        return pd.concat([df, aug_df], ignore_index=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
