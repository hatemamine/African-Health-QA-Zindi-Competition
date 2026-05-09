"""Evaluation metrics for multilingual MCQ health QA."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(eval_pred) -> dict[str, float]:
    """HuggingFace Trainer-compatible metric function."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="macro", zero_division=0)
    return {"accuracy": float(acc), "f1_macro": float(f1)}


def per_language_accuracy(
    preds: np.ndarray,
    labels: np.ndarray,
    languages: list[str],
) -> dict[str, float]:
    """Break down accuracy by language — useful for diagnosing weak languages."""
    df = pd.DataFrame({"pred": preds, "label": labels, "lang": languages})
    results: dict[str, float] = {}
    for lang, grp in df.groupby("lang"):
        results[str(lang)] = accuracy_score(grp["label"], grp["pred"])
    results["overall"] = accuracy_score(labels, preds)
    return results
