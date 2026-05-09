"""
QATrainer: thin wrapper around HuggingFace Trainer for multiple-choice QA.

Adds per-language accuracy logging on top of the standard trainer loop.
"""

from __future__ import annotations

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments

from ..utils.metrics import compute_metrics, per_language_accuracy


class QATrainer:
    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        val_dataset,
        cfg: dict,
    ) -> None:
        self.model     = model
        self.tokenizer = tokenizer
        self.train_ds  = train_dataset
        self.val_ds    = val_dataset
        self.cfg       = cfg
        self._trainer: Trainer | None = None

    def _make_training_args(self, output_dir: str) -> TrainingArguments:
        t = self.cfg["training"]
        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=t["num_epochs"],
            per_device_train_batch_size=t["batch_size"],
            per_device_eval_batch_size=t["batch_size"] * 2,
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            learning_rate=t["learning_rate"],
            weight_decay=t["weight_decay"],
            warmup_ratio=t["warmup_ratio"],
            max_grad_norm=t["max_grad_norm"],
            fp16=t.get("fp16", False) and torch.cuda.is_available(),
            evaluation_strategy=t["evaluation_strategy"],
            save_strategy=t["save_strategy"],
            load_best_model_at_end=t["load_best_model_at_end"],
            metric_for_best_model=t["metric_for_best_model"],
            greater_is_better=True,
            seed=self.cfg["training"].get("seed", 42),
            report_to=self.cfg["logging"]["report_to"],
            logging_steps=self.cfg["logging"]["logging_steps"],
            save_total_limit=2,
            dataloader_num_workers=0,
        )

    def train(self, output_dir: str | None = None) -> Trainer:
        if output_dir is None:
            output_dir = self.cfg["training"]["output_dir"]
        os.makedirs(output_dir, exist_ok=True)

        self._trainer = Trainer(
            model=self.model,
            args=self._make_training_args(output_dir),
            train_dataset=self.train_ds,
            eval_dataset=self.val_ds,
            tokenizer=self.tokenizer,
            compute_metrics=compute_metrics,
        )
        self._trainer.train()
        return self._trainer

    def evaluate(self) -> dict[str, float]:
        if self._trainer is None:
            raise RuntimeError("Call .train() before .evaluate()")
        return self._trainer.evaluate()

    # ── convenience: collect logits from any dataset ──────────────────────────

    @torch.no_grad()
    def predict_logits(self, dataset) -> np.ndarray:
        """Return raw logits (N, num_choices) for an arbitrary dataset."""
        if self._trainer is not None:
            out = self._trainer.predict(dataset)
            return out.predictions
        # Fallback: manual loop
        device = next(self.model.parameters()).device
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        all_logits = []
        self.model.eval()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            out = self.model(**batch)
            all_logits.append(out.logits.cpu().numpy())
        return np.concatenate(all_logits, axis=0)
