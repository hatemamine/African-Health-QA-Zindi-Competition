"""
Main training entry point.

Usage (standard fine-tuning)
─────────────────────────────
    python scripts/train.py

Usage (with active learning)
─────────────────────────────
    python scripts/train.py --active-learning

Usage (override model / paths)
───────────────────────────────
    python scripts/train.py \\
        --model Davlan/afro-xlmr-large \\
        --train data/raw/Train.csv \\
        --test  data/raw/Test.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data      import HealthQADataset, load_splits, preprocess_dataframe
from src.models    import build_model
from src.training  import QATrainer, ActiveLearner

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train African Health QA model")
    p.add_argument("--config",          default="configs/config.yaml")
    p.add_argument("--model",           default=None, help="Override model name")
    p.add_argument("--train",           default=None, help="Override train CSV path")
    p.add_argument("--test",            default=None, help="Override test CSV path")
    p.add_argument("--output-dir",      default=None)
    p.add_argument("--active-learning", action="store_true",
                   help="Enable self-active-learning rounds (AfroLM-style)")
    p.add_argument("--no-aug",          action="store_true",
                   help="Disable MLM augmentation in AL rounds")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config)

    # ── CLI overrides ──────────────────────────────────────────────────────────
    if args.model:
        cfg["model"]["name"] = args.model
    if args.train:
        cfg["data"]["train_path"] = args.train
    if args.test:
        cfg["data"]["test_path"] = args.test
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir
    if args.active_learning:
        cfg["active_learning"]["enabled"] = True
    if args.no_aug:
        cfg["active_learning"]["augmentation"]["enabled"] = False

    set_seed(cfg["training"]["seed"])
    os.makedirs(cfg["training"]["output_dir"], exist_ok=True)

    # ── Build model ────────────────────────────────────────────────────────────
    logger.info("Loading model: %s", cfg["model"]["name"])
    model, tokenizer = build_model(
        model_name=cfg["model"]["name"],
        num_choices=cfg["model"]["num_choices"],
        dropout=cfg["model"]["dropout"],
    )

    # ── Load data ──────────────────────────────────────────────────────────────
    d = cfg["data"]
    train_ds, val_ds, _ = load_splits(
        train_path=d["train_path"],
        test_path=d["test_path"],
        tokenizer=tokenizer,
        max_length=cfg["model"]["max_length"],
        question_col=d["question_col"],
        choice_cols=d["choice_cols"],
        answer_col=d["answer_col"],
        seed=cfg["training"]["seed"],
    )
    logger.info("Train=%d  Val=%d", len(train_ds), len(val_ds))

    # ── Training ───────────────────────────────────────────────────────────────
    if cfg["active_learning"]["enabled"]:
        logger.info("Running Self-Active-Learning (%d rounds)", cfg["active_learning"]["num_rounds"])
        raw_train = pd.read_csv(d["train_path"])
        raw_val   = raw_train.sample(frac=0.10, random_state=cfg["training"]["seed"])
        raw_train = raw_train.drop(raw_val.index).reset_index(drop=True)
        raw_val   = raw_val.reset_index(drop=True)

        def _build_ds(df: pd.DataFrame) -> HealthQADataset:
            return HealthQADataset(
                df, tokenizer,
                max_length=cfg["model"]["max_length"],
                question_col=d["question_col"],
                choice_cols=d["choice_cols"],
                answer_col=d["answer_col"],
            )

        def _make_trainer(mdl, tr_ds, vl_ds) -> QATrainer:
            return QATrainer(mdl, tokenizer, tr_ds, vl_ds, cfg)

        learner = ActiveLearner(
            model=model,
            tokenizer=tokenizer,
            train_df=raw_train,
            val_df=raw_val,
            build_dataset_fn=_build_ds,
            trainer_factory_fn=_make_trainer,
            cfg=cfg,
        )
        model = learner.run(output_base=cfg["training"]["output_dir"])
        logger.info("AL round results: %s", learner.results)
    else:
        logger.info("Standard fine-tuning (no active learning)")
        qa_trainer = QATrainer(model, tokenizer, train_ds, val_ds, cfg)
        qa_trainer.train()
        metrics = qa_trainer.evaluate()
        logger.info("Final eval metrics: %s", metrics)

    # Save final model + tokenizer
    save_path = os.path.join(cfg["training"]["output_dir"], "final")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    logger.info("Model saved to %s", save_path)


if __name__ == "__main__":
    main()
