"""
Stage 2 dataset: generative health QA (seq2seq or causal-LM format).

mt5-large  → "answer in {lang}: {question}"  → "{answer}"
aya-expanse → chat template with user/assistant roles
"""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


LANG_INSTRUCTION = {
    "akan":    "Answer this health question in Akan",
    "amharic": "Answer this health question in Amharic",
    "luganda": "Answer this health question in Luganda",
    "swahili": "Answer this health question in Swahili",
    "english": "Answer this health question in English",
}


def format_seq2seq(question: str, language: str) -> str:
    # language may be a full subset tag like "akan_gh" — match on prefix
    lang_key = language.lower().strip().split("_")[0]
    prefix = LANG_INSTRUCTION.get(lang_key, f"Answer this health question in {language}")
    return f"{prefix}: {question}"


def format_causal(
    question: str,
    language: str,
    answer:   str | None,
    tokenizer: PreTrainedTokenizerBase,
    is_test: bool = False,
) -> str:
    """Return a chat-template formatted string for causal LM training/inference."""
    lang_key = language.lower().strip().split("_")[0]
    instruction = LANG_INSTRUCTION.get(lang_key, f"Answer this health question in {language}")

    messages = [{"role": "user", "content": f"{instruction}:\n{question}"}]
    if not is_test and answer is not None:
        messages.append({"role": "assistant", "content": answer})

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=is_test,
        )
    # Fallback if no chat template
    user_part = f"<|USER|>{instruction}:\n{question}<|END|>"
    if not is_test and answer:
        return f"{user_part}\n<|ASSISTANT|>{answer}<|END|>"
    return f"{user_part}\n<|ASSISTANT|>"


class HealthQAGenerativeDataset(Dataset):
    """
    Dataset for Stage 2 health QA fine-tuning.

    Supports both seq2seq (mT5) and causal-LM (aya-expanse) formats.
    Expected DataFrame columns: question, answer (optional if is_test), language
    """

    def __init__(
        self,
        df:          pd.DataFrame,
        tokenizer:   PreTrainedTokenizerBase,
        model_type:  str,          # "seq2seq" | "causal"
        max_input_len:  int = 256,
        max_target_len: int = 512,
        question_col:   str = "question",
        answer_col:     str = "answer",
        language_col:   str = "language",
        is_test:        bool = False,
    ) -> None:
        self.df             = df.reset_index(drop=True)
        self.tokenizer      = tokenizer
        self.model_type     = model_type
        self.max_input_len  = max_input_len
        self.max_target_len = max_target_len
        self.question_col   = question_col
        self.answer_col     = answer_col
        self.language_col   = language_col
        self.is_test        = is_test

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row      = self.df.iloc[idx]
        question = str(row[self.question_col])
        language = str(row[self.language_col])
        answer   = str(row[self.answer_col]) if (
            not self.is_test and self.answer_col in row.index
        ) else None

        if self.model_type == "seq2seq":
            return self._encode_seq2seq(question, language, answer)
        else:
            return self._encode_causal(question, language, answer)

    # ── seq2seq encoding ──────────────────────────────────────────────────────

    def _encode_seq2seq(self, question, language, answer):
        inp_text = format_seq2seq(question, language)
        enc_inp  = self.tokenizer(
            inp_text,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc_inp["input_ids"].squeeze(0),
            "attention_mask": enc_inp["attention_mask"].squeeze(0),
        }
        if answer is not None:
            enc_tgt = self.tokenizer(
                answer,
                max_length=self.max_target_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = enc_tgt["input_ids"].squeeze(0).clone()
            # Replace padding token id with -100 (ignore in loss)
            labels[labels == self.tokenizer.pad_token_id] = -100
            item["labels"] = labels
        return item

    # ── causal LM encoding ────────────────────────────────────────────────────

    def _encode_causal(self, question, language, answer):
        full_text = format_causal(
            question, language, answer, self.tokenizer, self.is_test
        )
        total_max = self.max_input_len + self.max_target_len
        enc = self.tokenizer(
            full_text,
            max_length=total_max,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)
        labels    = input_ids.clone()

        if answer is not None and not self.is_test:
            # Mask the prompt tokens in the loss (only supervise the answer)
            prompt_text = format_causal(
                question, language, None, self.tokenizer, is_test=True
            )
            prompt_enc = self.tokenizer(
                prompt_text, add_special_tokens=False, return_tensors="pt"
            )
            prompt_len = prompt_enc["input_ids"].shape[1]
            labels[:prompt_len] = -100

        # Mask padding
        labels[input_ids == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attn_mask,
            "labels":         labels,
        }


def build_qa_dataset(
    df:             pd.DataFrame,
    tokenizer:      PreTrainedTokenizerBase,
    model_type:     str,
    max_input_len:  int  = 256,
    max_target_len: int  = 512,
    is_test:        bool = False,
    question_col:   str  = "question",
    answer_col:     str  = "answer",
    language_col:   str  = "language",
) -> HealthQAGenerativeDataset:
    return HealthQAGenerativeDataset(
        df, tokenizer, model_type,
        max_input_len, max_target_len,
        question_col, answer_col, language_col, is_test,
    )
