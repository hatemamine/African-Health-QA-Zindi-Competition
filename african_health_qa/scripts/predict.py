"""
Generate a Zindi-format submission CSV from a saved checkpoint.

Usage
─────
    python scripts/predict.py \\
        --checkpoint outputs/checkpoints/final \\
        --test data/raw/Test.csv \\
        --output outputs/submission.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data       import HealthQADataset
from src.data.preprocessing import IDX2LABEL
from src.models     import AfricanHealthQAModel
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
    p.add_argument("--test",       default=None,  help="Test CSV path")
    p.add_argument("--config",     default="configs/config.yaml")
    p.add_argument("--output",     default="outputs/submission.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    d = cfg["data"]
    test_path = args.test or d["test_path"]

    logger.info("Loading checkpoint: %s", args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model     = AfricanHealthQAModel.from_pretrained(args.checkpoint)

    test_df = pd.read_csv(test_path)
    dataset = HealthQADataset(
        test_df, tokenizer,
        max_length=cfg["model"]["max_length"],
        question_col=d["question_col"],
        choice_cols=d["choice_cols"],
        is_test=True,
    )

    trainer = QATrainer(model, tokenizer, dataset, dataset, cfg)
    logits  = trainer.predict_logits(dataset)
    preds   = np.argmax(logits, axis=-1)
    answers = [IDX2LABEL[int(p)] for p in preds]

    id_col = d.get("id_col", "ID")
    submission = pd.DataFrame({
        id_col:    test_df[id_col] if id_col in test_df.columns else range(len(test_df)),
        "answer":  answers,
    })

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    submission.to_csv(args.output, index=False)
    logger.info("Submission saved to %s  (%d rows)", args.output, len(submission))
    logger.info("Answer distribution:\n%s", submission["answer"].value_counts().to_string())


if __name__ == "__main__":
    main()
