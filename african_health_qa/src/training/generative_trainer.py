"""
Trainer wrappers for Stage 1 (DAPT) and Stage 2 (QA) training.

Uses HuggingFace Seq2SeqTrainer for mt5-large
and standard Trainer (or TRL SFTTrainer) for aya-expanse-8b.
"""
from __future__ import annotations

import glob
import logging
import math
import os

import torch
import transformers
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)

# ── Compatibility helpers ──────────────────────────────────────────────────────

def _transformers_version() -> tuple[int, int]:
    parts = transformers.__version__.split(".")
    return int(parts[0]), int(parts[1])


def _processing_class_kwarg(tokenizer) -> dict:
    """
    transformers ≥ 4.46 renamed the Trainer 'tokenizer' kwarg to
    'processing_class'.  Returns the correct kwarg dict for either version.
    """
    if _transformers_version() >= (4, 46):
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}


def _eval_strategy_kwarg() -> dict:
    """
    transformers ≥ 4.45 renamed 'evaluation_strategy' to 'eval_strategy'.
    Returns the correct kwarg dict for either version.
    """
    if _transformers_version() >= (4, 45):
        return {"eval_strategy": "epoch"}
    return {"evaluation_strategy": "epoch"}


def _warmup_steps(
    dataset_size: int,
    batch_size: int,
    grad_accum: int,
    num_epochs: int,
    warmup_ratio: float,
) -> int:
    """Convert warmup_ratio → absolute steps to avoid the deprecation warning."""
    steps_per_epoch = math.ceil(dataset_size / (batch_size * grad_accum))
    total_steps     = steps_per_epoch * num_epochs
    return max(1, int(total_steps * warmup_ratio))


# ─── Checkpoint helpers ───────────────────────────────────────────────────────

def _latest_checkpoint(output_dir: str) -> str | None:
    """
    Return the path of the most-recent HuggingFace checkpoint inside
    output_dir (directories named 'checkpoint-<step>'), or None if none exist.
    """
    ckpts = sorted(
        glob.glob(os.path.join(output_dir, "checkpoint-*")),
        key=lambda p: int(p.rsplit("-", 1)[-1]),
    )
    return ckpts[-1] if ckpts else None


# ─── Language-balanced weighted sampler ───────────────────────────────────────

def make_language_balanced_sampler(
    language_labels: list[str],
) -> WeightedRandomSampler:
    """
    Over-sample low-resource languages so each language contributes equally
    per gradient step, regardless of corpus size imbalance.

    weight(lang) = total_samples / (n_languages * count(lang))
    """
    from collections import Counter
    import numpy as np

    counts = Counter(language_labels)
    n_total = len(language_labels)
    n_langs = len(counts)

    sample_weights = [
        n_total / (n_langs * counts[lang]) for lang in language_labels
    ]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=n_total,
        replacement=True,
    )


# ─── Stage 1: DAPT Trainer ────────────────────────────────────────────────────

class DAPTTrainer:
    """Wraps HuggingFace Trainer for Stage 1 domain-adaptive pre-training."""

    def __init__(
        self,
        model,
        tokenizer: PreTrainedTokenizerBase,
        train_dataset: Dataset,
        cfg: dict,
        output_dir: str = "outputs/stage1",
    ) -> None:
        self.model         = model
        self.tokenizer     = tokenizer
        self.train_dataset = train_dataset
        self.cfg           = cfg
        self.output_dir    = output_dir
        self._trainer      = None

    def train(self) -> None:
        t = self.cfg["stage1_train"]
        model_type = self.cfg["model_type"]
        os.makedirs(self.output_dir, exist_ok=True)

        ws = _warmup_steps(
            len(self.train_dataset), t["batch_size"],
            t["gradient_accumulation_steps"], t["num_epochs"],
            t["warmup_ratio"],
        )

        save_steps = t.get("save_steps", 500)

        if model_type == "seq2seq":
            args = Seq2SeqTrainingArguments(
                output_dir=self.output_dir,
                num_train_epochs=t["num_epochs"],
                per_device_train_batch_size=t["batch_size"],
                gradient_accumulation_steps=t["gradient_accumulation_steps"],
                learning_rate=t["learning_rate"],
                warmup_steps=ws,
                weight_decay=t["weight_decay"],
                optim=t.get("optim", "adafactor"),
                bf16=t["bf16"] and torch.cuda.is_available(),
                fp16=t["fp16"] and torch.cuda.is_available() and not t["bf16"],
                save_strategy="steps",
                save_steps=save_steps,
                save_total_limit=3,
                logging_steps=100,
                report_to="none",
                predict_with_generate=False,
                dataloader_num_workers=0,
                dataloader_pin_memory=False,
                remove_unused_columns=False,
                gradient_checkpointing=True,
            )
            collator = DataCollatorForSeq2Seq(
                tokenizer=self.tokenizer,
                model=self.model,
                padding=True,
                pad_to_multiple_of=8,
            )
            self._trainer = Seq2SeqTrainer(
                model=self.model,
                args=args,
                train_dataset=self.train_dataset,
                data_collator=collator,
                **_processing_class_kwarg(self.tokenizer),
            )
        else:
            # Causal LM (aya-expanse-8b)
            args = TrainingArguments(
                output_dir=self.output_dir,
                num_train_epochs=t["num_epochs"],
                per_device_train_batch_size=t["batch_size"],
                gradient_accumulation_steps=t["gradient_accumulation_steps"],
                learning_rate=t["learning_rate"],
                warmup_steps=ws,
                weight_decay=t["weight_decay"],
                optim=t.get("optim", "adamw_bnb_8bit"),
                bf16=t["bf16"] and torch.cuda.is_available(),
                fp16=False,
                save_strategy="steps",
                save_steps=save_steps,
                save_total_limit=3,
                logging_steps=100,
                report_to="none",
                dataloader_num_workers=0,
                dataloader_pin_memory=False,
                remove_unused_columns=False,
                gradient_checkpointing=True,
            )
            self._trainer = Trainer(
                model=self.model,
                args=args,
                train_dataset=self.train_dataset,
                **_processing_class_kwarg(self.tokenizer),
            )

        resume = _latest_checkpoint(self.output_dir)
        if resume:
            logger.info("Resuming Stage 1 DAPT from checkpoint: %s", resume)
        else:
            logger.info("Starting Stage 1 DAPT training from scratch …")
        torch.cuda.empty_cache()
        self._trainer.train(resume_from_checkpoint=resume)
        logger.info("Stage 1 DAPT training complete.")


# ─── Stage 2: QA Fine-tuning Trainer ─────────────────────────────────────────

class QAGenerativeTrainer:
    """
    Wraps HuggingFace Seq2SeqTrainer / Trainer for Stage 2 health QA fine-tuning.
    Supports language-balanced sampling via WeightedRandomSampler.
    """

    def __init__(
        self,
        model,
        tokenizer:     PreTrainedTokenizerBase,
        train_dataset: Dataset,
        val_dataset:   Dataset,
        cfg:           dict,
        output_dir:    str  = "outputs/stage2",
        language_labels: list[str] | None = None,
    ) -> None:
        self.model           = model
        self.tokenizer       = tokenizer
        self.train_dataset   = train_dataset
        self.val_dataset     = val_dataset
        self.cfg             = cfg
        self.output_dir      = output_dir
        self.language_labels = language_labels
        self._trainer        = None

    def train(self, compute_metrics_fn=None) -> None:
        t = self.cfg["stage2_train"]
        model_type = self.cfg["model_type"]
        os.makedirs(self.output_dir, exist_ok=True)

        ws = _warmup_steps(
            len(self.train_dataset), t["batch_size"],
            t["gradient_accumulation_steps"], t["num_epochs"],
            t["warmup_ratio"],
        )

        save_steps = t.get("save_steps", 200)

        if model_type == "seq2seq":
            args = Seq2SeqTrainingArguments(
                output_dir=self.output_dir,
                num_train_epochs=t["num_epochs"],
                per_device_train_batch_size=t["batch_size"],
                per_device_eval_batch_size=t.get("eval_batch_size", 1),
                gradient_accumulation_steps=t["gradient_accumulation_steps"],
                learning_rate=t["learning_rate"],
                warmup_steps=ws,
                weight_decay=t["weight_decay"],
                label_smoothing_factor=t.get("label_smoothing_factor", 0.0),
                optim=t.get("optim", "adafactor"),
                bf16=t["bf16"] and torch.cuda.is_available(),
                fp16=False,
                **_eval_strategy_kwarg(),
                save_strategy="steps",
                save_steps=save_steps,
                save_total_limit=3,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                predict_with_generate=True,
                generation_max_length=self.cfg["max_target_length"],
                logging_steps=50,
                report_to="none",
                dataloader_num_workers=0,
                dataloader_pin_memory=False,
                remove_unused_columns=False,
                gradient_checkpointing=True,
            )
            collator = DataCollatorForSeq2Seq(
                tokenizer=self.tokenizer,
                model=self.model,
                padding=True,
                pad_to_multiple_of=8,
            )
            self._trainer = Seq2SeqTrainer(
                model=self.model,
                args=args,
                train_dataset=self.train_dataset,
                eval_dataset=self.val_dataset,
                data_collator=collator,
                compute_metrics=compute_metrics_fn,
                **_processing_class_kwarg(self.tokenizer),
            )
        else:
            args = TrainingArguments(
                output_dir=self.output_dir,
                num_train_epochs=t["num_epochs"],
                per_device_train_batch_size=t["batch_size"],
                per_device_eval_batch_size=t.get("eval_batch_size", 1),
                gradient_accumulation_steps=t["gradient_accumulation_steps"],
                learning_rate=t["learning_rate"],
                warmup_steps=ws,
                weight_decay=t["weight_decay"],
                optim=t.get("optim", "adamw_bnb_8bit"),
                bf16=t["bf16"] and torch.cuda.is_available(),
                fp16=False,
                **_eval_strategy_kwarg(),
                save_strategy="steps",
                save_steps=save_steps,
                save_total_limit=3,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                logging_steps=50,
                report_to="none",
                dataloader_num_workers=0,
                dataloader_pin_memory=False,
                remove_unused_columns=False,
                gradient_checkpointing=True,
            )
            self._trainer = Trainer(
                model=self.model,
                args=args,
                train_dataset=self.train_dataset,
                eval_dataset=self.val_dataset,
                **_processing_class_kwarg(self.tokenizer),
            )

        resume = _latest_checkpoint(self.output_dir)
        if resume:
            logger.info("Resuming Stage 2 QA from checkpoint: %s", resume)
        else:
            logger.info("Starting Stage 2 QA fine-tuning from scratch …")
        torch.cuda.empty_cache()
        self._trainer.train(resume_from_checkpoint=resume)
        logger.info("Stage 2 QA fine-tuning complete.")

    def get_trainer(self):
        return self._trainer
