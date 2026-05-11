"""
Self-Active Learning for generative health QA (AfroLM Algorithm 1, adapted).

Uncertainty measure: per-token perplexity of the gold answer given the question.
  - Higher perplexity → model is more uncertain → sample is more informative.

Three-round loop:
  Round r:
    ① Score D_held with current model (perplexity)
    ② Select top-k per language (stratified, so no language is starved)
    ③ Augment via iterative MLM/CLM masking (AfroLM §3)
    ④ D_train ← D_train ∪ {selected + augmented}
    ⑤ Retrain from last checkpoint
"""
from __future__ import annotations

import copy
import logging
import os
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


# ─── Perplexity scoring ───────────────────────────────────────────────────────

@torch.no_grad()
def compute_perplexity_seq2seq(
    model:      PreTrainedModel,
    dataset,
    batch_size: int = 1,
    device:     str = "cuda",
) -> np.ndarray:
    """
    Per-sample perplexity for a seq2seq model.
    perplexity(i) = exp( CE_loss(i) ) where loss is averaged over answer tokens.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_ppl = []

    for batch in loader:
        input_ids  = batch["input_ids"].to(device)
        attn_mask  = batch["attention_mask"].to(device)
        labels     = batch["labels"].to(device)

        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            labels=labels,
        )
        # out.loss is the mean over non-(-100) tokens in the batch
        # We need per-sample loss → compute manually
        logits = out.logits                          # (B, L, V)
        shift_labels = labels[:, 1:].contiguous()   # decoder labels shifted
        shift_logits = logits[:, :-1, :].contiguous()

        loss_fn = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        token_losses = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())                 # (B, L-1)

        # Average over non-masked tokens per sample
        valid_mask = (shift_labels != -100).float()
        sample_loss = (token_losses * valid_mask).sum(-1) / valid_mask.sum(-1).clamp(min=1)
        ppl = torch.exp(sample_loss).cpu().numpy()
        all_ppl.extend(ppl.tolist())

    return np.array(all_ppl)


@torch.no_grad()
def compute_perplexity_causal(
    model:      PreTrainedModel,
    dataset,
    batch_size: int = 1,
    device:     str = "cuda",
) -> np.ndarray:
    """Per-sample perplexity for a causal LM (aya-expanse-8b)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_ppl = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        out    = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        logits = out.logits                          # (B, L, V)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss_fn = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        token_losses = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())

        valid_mask  = (shift_labels != -100).float()
        sample_loss = (token_losses * valid_mask).sum(-1) / valid_mask.sum(-1).clamp(min=1)
        ppl = torch.exp(sample_loss).cpu().numpy()
        all_ppl.extend(ppl.tolist())

    return np.array(all_ppl)


def score_uncertainty(
    model:      PreTrainedModel,
    dataset,
    model_type: str,
    device:     str,
    batch_size: int = 8,
) -> np.ndarray:
    """Dispatcher: returns per-sample perplexity for the given model type."""
    if model_type == "seq2seq":
        return compute_perplexity_seq2seq(model, dataset, batch_size, device)
    else:
        return compute_perplexity_causal(model, dataset, batch_size, device)


# ─── Augmentation via iterative masking (AfroLM Algorithm 1) ─────────────────

def _iterative_mask_augment(
    text:       str,
    tokenizer:  PreTrainedTokenizerBase,
    model:      PreTrainedModel,
    model_type: str,
    mask_ratio: float = 0.15,
    device:     str   = "cuda",
) -> str:
    """
    AfroLM Algorithm 1 adapted for a generative model.

    For each sentence of length n:
      ts = ceil(n * mask_ratio) + 1   tokens to regenerate
      Keep first (n - ts) tokens as prompt
      Iteratively predict next token ts times
    Returns the augmented sentence.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    n   = len(ids)
    if n < 5:
        return text

    ts = max(1, int(np.ceil(n * mask_ratio)))
    prompt_ids = ids[: n - ts]

    model.eval()
    with torch.no_grad():
        for _ in range(ts):
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            if model_type == "seq2seq":
                # Use model as a language model by feeding prompt as decoder input
                # We leverage the encoder-decoder structure: empty input, decode prompt
                empty_enc = tokenizer("", return_tensors="pt").to(device)
                dec_inp   = inp
                out = model(
                    input_ids=empty_enc["input_ids"],
                    attention_mask=empty_enc["attention_mask"],
                    decoder_input_ids=dec_inp,
                )
                next_tok = out.logits[0, -1, :].argmax().item()
            else:
                out      = model(input_ids=inp)
                next_tok = out.logits[0, -1, :].argmax().item()
            prompt_ids.append(next_tok)

    return tokenizer.decode(prompt_ids[:n], skip_special_tokens=True)


def augment_selected(
    selected_df:   pd.DataFrame,
    tokenizer:     PreTrainedTokenizerBase,
    model:         PreTrainedModel,
    model_type:    str,
    mask_ratio:    float = 0.15,
    question_col:  str   = "question",
    answer_col:    str   = "answer",
    device:        str   = "cuda",
) -> pd.DataFrame:
    """
    Generate one paraphrase per row using iterative masking.
    Augmented rows share the same gold answer label.
    """
    aug_rows = []
    for _, row in selected_df.iterrows():
        new_q = _iterative_mask_augment(
            str(row[question_col]), tokenizer, model, model_type, mask_ratio, device
        )
        new_row = row.copy()
        new_row[question_col] = new_q
        new_row["augmented"]  = True
        aug_rows.append(new_row)

    if not aug_rows:
        return pd.DataFrame()
    return pd.DataFrame(aug_rows)


# ─── Active Learner ───────────────────────────────────────────────────────────

class GenerativeActiveLearner:
    """
    Self-Active Learning loop for generative health QA.

    Parameters
    ----------
    model, tokenizer    : base objects (mutated in-place across rounds)
    train_df, val_df    : raw DataFrames
    build_dataset_fn    : callable(df, is_test) → Dataset
    trainer_factory_fn  : callable(model, train_ds, val_ds) → QAGenerativeTrainer
    cfg                 : full config dict
    """

    def __init__(
        self,
        model,
        tokenizer:          PreTrainedTokenizerBase,
        train_df:           pd.DataFrame,
        val_df:             pd.DataFrame,
        build_dataset_fn:   Callable,
        trainer_factory_fn: Callable,
        cfg:                dict,
        question_col:       str = "question",
        answer_col:         str = "answer",
        language_col:       str = "language",
        num_rounds:         int = 3,
        samples_per_round:  int = 100,   # per language per round
        mask_ratio:         float = 0.15,
        al_output_base:     str = "outputs/al_rounds",
    ) -> None:
        self.model              = model
        self.tokenizer          = tokenizer
        self.val_df             = val_df
        self.build_dataset      = build_dataset_fn
        self.trainer_factory    = trainer_factory_fn
        self.cfg                = cfg
        self.q_col              = question_col
        self.a_col              = answer_col
        self.lang_col           = language_col
        self.num_rounds         = num_rounds
        self.samples_per_round  = samples_per_round
        self.mask_ratio         = mask_ratio
        self.al_output_base     = al_output_base
        self.model_type         = cfg["model_type"]
        self.device             = cfg.get("device", "cuda")
        self.history: list[dict] = []

        # Initial 80/20 split (stratified by language).
        # Explicit loop avoids pandas 2.x groupby().apply() silently moving the
        # language column into the index (then losing it on reset_index(drop=True)),
        # and also fixes the held_df being the wrong rows when index was reset.
        labelled_parts: list[pd.DataFrame] = []
        held_parts:     list[pd.DataFrame] = []
        for _, grp in train_df.groupby(language_col):
            sampled_idx = grp.sample(frac=0.80, random_state=42).index
            labelled_parts.append(grp.loc[sampled_idx])
            held_parts.append(grp.drop(sampled_idx))
        self.labelled_df = pd.concat(labelled_parts, ignore_index=True)
        self.held_df     = pd.concat(held_parts,     ignore_index=True)

    def run(self) -> PreTrainedModel:
        """Execute all active-learning rounds. Returns the best model."""
        best_model    = copy.deepcopy(self.model)
        best_val_loss = float("inf")

        for rnd in range(self.num_rounds):
            round_dir = os.path.join(self.al_output_base, f"round_{rnd}")
            logger.info(
                "═══ AL Round %d/%d │ labelled=%d │ pool=%d ═══",
                rnd + 1, self.num_rounds, len(self.labelled_df), len(self.held_df),
            )

            # ── Step 1: train on labelled set ──────────────────────────────────
            train_ds = self.build_dataset(self.labelled_df, is_test=False)
            val_ds   = self.build_dataset(self.val_df,      is_test=False)
            trainer  = self.trainer_factory(self.model, train_ds, val_ds)
            trainer.output_dir = round_dir
            trainer.train()

            # Track val loss
            hf_trainer = trainer.get_trainer()
            if hf_trainer and hf_trainer.state.log_history:
                logs = [l for l in hf_trainer.state.log_history if "eval_loss" in l]
                val_loss = logs[-1]["eval_loss"] if logs else float("inf")
            else:
                val_loss = float("inf")

            self.history.append({
                "round": rnd, "val_loss": val_loss,
                "labelled_size": len(self.labelled_df),
            })
            logger.info("Round %d val_loss: %.4f", rnd + 1, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = copy.deepcopy(self.model)

            if self.held_df.empty:
                logger.info("Held-out pool exhausted; stopping AL early.")
                break

            # ── Step 2: score held-out pool (perplexity) ───────────────────────
            held_ds = self.build_dataset(self.held_df, is_test=False)
            ppl     = score_uncertainty(
                self.model, held_ds, self.model_type,
                self.device, batch_size=1,
            )

            # ── Step 3: stratified selection (top-k per language) ──────────────
            self.held_df = self.held_df.copy()
            self.held_df["_ppl"] = ppl

            selected_parts = []
            for lang, grp in self.held_df.groupby(self.lang_col):
                grp_sorted  = grp.sort_values("_ppl", ascending=False)
                n_select    = min(self.samples_per_round, len(grp_sorted))
                selected_parts.append(grp_sorted.head(n_select))

            selected = pd.concat(selected_parts).drop(columns=["_ppl"])
            self.held_df = (
                self.held_df
                .drop(selected.index)
                .drop(columns=["_ppl"])
                .reset_index(drop=True)
            )

            # ── Step 4: augment via iterative masking ──────────────────────────
            aug = augment_selected(
                selected, self.tokenizer, self.model,
                self.model_type, self.mask_ratio,
                self.q_col, self.a_col, self.device,
            )

            self.labelled_df = pd.concat(
                [self.labelled_df, selected, aug], ignore_index=True
            )

        self.model = best_model
        logger.info(
            "Active learning complete. Best val_loss: %.4f  History: %s",
            best_val_loss, self.history,
        )
        return self.model
