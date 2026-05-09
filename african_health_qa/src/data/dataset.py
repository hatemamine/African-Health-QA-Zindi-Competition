"""
PyTorch Dataset for Multiple-Choice Health QA.

Each sample encodes all 4 (question, choice) pairs as separate sequences:
    [CLS] question [SEP] choice_i [SEP]

The model scores each of the 4 sequences and returns a (batch, 4, seq_len)
tensor, matching HuggingFace's MultipleChoiceModelOutput convention.
"""

from __future__ import annotations

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .preprocessing import preprocess_dataframe, LABEL2IDX


class HealthQADataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        question_col: str = "question",
        choice_cols: list[str] | None = None,
        answer_col: str | None = "answer",
        is_test: bool = False,
    ) -> None:
        if choice_cols is None:
            choice_cols = ["A", "B", "C", "D"]
        self.choice_cols = choice_cols
        self.question_col = question_col
        self.answer_col = answer_col
        self.is_test = is_test
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.df = preprocess_dataframe(
            df,
            question_col=question_col,
            choice_cols=choice_cols,
            answer_col=None if is_test else answer_col,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        question = row[self.question_col]
        choices  = [row[c] for c in self.choice_cols]

        # Encode each (question, choice) pair separately → shape (4, seq_len)
        encodings = self.tokenizer(
            [question] * len(choices),
            choices,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item: dict[str, torch.Tensor] = {
            "input_ids":      encodings["input_ids"],       # (4, L)
            "attention_mask": encodings["attention_mask"],  # (4, L)
        }
        if "token_type_ids" in encodings:
            item["token_type_ids"] = encodings["token_type_ids"]

        if not self.is_test and "label" in self.df.columns:
            item["labels"] = torch.tensor(int(row["label"]), dtype=torch.long)

        return item


def load_splits(
    train_path: str,
    test_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 256,
    question_col: str = "question",
    choice_cols: list[str] | None = None,
    answer_col: str = "answer",
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[HealthQADataset, HealthQADataset, HealthQADataset]:
    """Return (train_dataset, val_dataset, test_dataset)."""
    if choice_cols is None:
        choice_cols = ["A", "B", "C", "D"]

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    val_df   = train_df.sample(frac=val_ratio, random_state=seed)
    train_df = train_df.drop(val_df.index).reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    kwargs = dict(
        tokenizer=tokenizer,
        max_length=max_length,
        question_col=question_col,
        choice_cols=choice_cols,
        answer_col=answer_col,
    )
    return (
        HealthQADataset(train_df, **kwargs),
        HealthQADataset(val_df,   **kwargs),
        HealthQADataset(test_df,  **kwargs, is_test=True),
    )
