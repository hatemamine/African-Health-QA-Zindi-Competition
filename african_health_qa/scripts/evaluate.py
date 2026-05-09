"""
Evaluate a saved checkpoint on a labelled CSV and report accuracy per language.

Usage
─────
    python scripts/evaluate.py \\
        --checkpoint outputs/checkpoints/final \\
        --data data/raw/Train.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data       import HealthQADataset
from src.models     import AfricanHealthQAModel
from src.utils      import compute_metrics, per_language_accuracy
from src.training   import QATrainer
from transformers   import AutoTokenizer

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data",       required=True, help="Labelled CSV")
    p.add_argument("--config",     default="configs/config.yaml")
    p.add_argument("--output",     default="outputs/eval_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    d = cfg["data"]
    logger.info("Loading checkpoint: %s", args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model     = AfricanHealthQAModel.from_pretrained(args.checkpoint)

    df = pd.read_csv(args.data)
    dataset = HealthQADataset(
        df, tokenizer,
        max_length=cfg["model"]["max_length"],
        question_col=d["question_col"],
        choice_cols=d["choice_cols"],
        answer_col=d["answer_col"],
    )

    # Use QATrainer just for predict_logits (no training needed)
    trainer = QATrainer(model, tokenizer, dataset, dataset, cfg)
    logits  = trainer.predict_logits(dataset)
    preds   = np.argmax(logits, axis=-1)
    labels  = np.array([int(dataset.df.iloc[i]["label"]) for i in range(len(dataset))])

    overall = compute_metrics((logits, labels))
    logger.info("Overall: %s", overall)

    lang_col = d.get("language_col", "language")
    if lang_col in df.columns:
        lang_acc = per_language_accuracy(preds, labels, df[lang_col].tolist())
        logger.info("Per-language accuracy:")
        for lang, acc in lang_acc.items():
            logger.info("  %-10s %.4f", lang, acc)
    else:
        lang_acc = {}

    results = {**overall, "per_language": lang_acc}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
