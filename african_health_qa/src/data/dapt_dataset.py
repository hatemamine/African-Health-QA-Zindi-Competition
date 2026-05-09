"""
Stage 1 datasets for Domain Adaptive Pre-Training (DAPT).

mt5-large  → span corruption  (T5-native denoising objective)
aya-expanse → causal LM       (next-token prediction on raw text)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase


# ─── Span-corruption helpers (mT5 / T5) ──────────────────────────────────────

def _random_spans_noise_mask(
    length: int,
    noise_density: float,
    mean_noise_span_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Boolean mask: True = this token is part of a corrupted span."""
    num_noise_tokens = max(1, int(round(length * noise_density)))
    num_noise_spans  = max(1, int(round(num_noise_tokens / mean_noise_span_length)))
    num_nonnoise     = length - num_noise_tokens

    # Interleave span lengths (noise / non-noise) summing to `length`
    def _spans(total, n_spans):
        lengths = rng.multinomial(total - n_spans, [1 / n_spans] * n_spans) + 1
        return lengths.tolist()

    noise_lens    = _spans(num_noise_tokens, num_noise_spans)
    nonnoise_lens = _spans(num_nonnoise,     num_noise_spans)

    mask = np.zeros(length, dtype=bool)
    offset = 0
    # Start with a non-noise segment, then alternate
    for nn, n in zip(nonnoise_lens, noise_lens):
        offset += nn
        mask[offset:offset + n] = True
        offset += n
    return mask


def _sentinel_id(tokenizer: PreTrainedTokenizerBase, idx: int) -> int:
    token = f"<extra_id_{idx}>"
    sid = tokenizer.convert_tokens_to_ids(token)
    if sid == tokenizer.unk_token_id:
        # Fallback: use vocab size - 100 + idx (safe for mT5)
        sid = tokenizer.vocab_size - 100 + idx
    return sid


def apply_span_corruption(
    token_ids:       list[int],
    tokenizer:       PreTrainedTokenizerBase,
    noise_density:   float = 0.15,
    mean_noise_span: float = 3.0,
    rng:             np.random.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """
    Apply T5-style span corruption to a sequence of token IDs.
    Returns (input_ids, labels).
    """
    if rng is None:
        rng = np.random.default_rng()

    ids = np.array(token_ids)
    n   = len(ids)
    if n < 8:
        return token_ids, token_ids

    mask = _random_spans_noise_mask(n, noise_density, mean_noise_span, rng)

    input_seq:  list[int] = []
    target_seq: list[int] = []
    sentinel_num = 0
    in_noise_span = False

    for i, (tok, is_noise) in enumerate(zip(ids.tolist(), mask.tolist())):
        if is_noise:
            if not in_noise_span:
                in_noise_span = True
                sid = _sentinel_id(tokenizer, sentinel_num)
                input_seq.append(sid)
                target_seq.append(sid)
                sentinel_num += 1
            target_seq.append(tok)
        else:
            in_noise_span = False
            input_seq.append(tok)

    input_seq.append(tokenizer.eos_token_id)
    target_seq.append(tokenizer.eos_token_id)
    return input_seq, target_seq


# ─── PyTorch Datasets ─────────────────────────────────────────────────────────

class SpanCorruptionDataset(Dataset):
    """
    In-memory mT5 span-corruption dataset.
    Built from a list of raw text strings.
    """

    def __init__(
        self,
        texts:           list[str],
        tokenizer:       PreTrainedTokenizerBase,
        max_input_len:   int   = 512,
        max_target_len:  int   = 192,
        noise_density:   float = 0.15,
        mean_noise_span: float = 3.0,
        seed:            int   = 42,
    ) -> None:
        self.tokenizer       = tokenizer
        self.max_input_len   = max_input_len
        self.max_target_len  = max_target_len
        self.noise_density   = noise_density
        self.mean_noise_span = mean_noise_span
        self.rng             = np.random.default_rng(seed)

        # Pre-tokenise all texts (strip EOS so we control it ourselves)
        self.token_seqs: list[list[int]] = []
        for txt in texts:
            enc = tokenizer(
                txt, max_length=max_input_len + max_target_len,
                truncation=True, add_special_tokens=False,
            )
            ids = enc["input_ids"]
            if len(ids) >= 8:
                self.token_seqs.append(ids)

    def __len__(self) -> int:
        return len(self.token_seqs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        inp, tgt = apply_span_corruption(
            self.token_seqs[idx], self.tokenizer,
            self.noise_density, self.mean_noise_span, self.rng,
        )

        def _pad(seq, max_len, pad_id):
            seq = seq[:max_len]
            pad = max_len - len(seq)
            return seq + [pad_id] * pad

        pad_id = self.tokenizer.pad_token_id or 0

        input_ids = _pad(inp, self.max_input_len, pad_id)
        labels    = _pad(tgt, self.max_target_len, -100)   # -100 = ignore in loss
        attn_mask = [1 if t != pad_id else 0 for t in input_ids]

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,    dtype=torch.long),
        }


class CausalLMDAPTDataset(Dataset):
    """
    In-memory causal-LM dataset for Stage 1 DAPT (aya-expanse-8b).
    Input and labels are the same token sequence (next-token prediction).
    """

    def __init__(
        self,
        texts:       list[str],
        tokenizer:   PreTrainedTokenizerBase,
        max_length:  int = 512,
    ) -> None:
        self.samples: list[list[int]] = []
        for txt in texts:
            enc = tokenizer(
                txt, max_length=max_length, truncation=True,
                add_special_tokens=True,
            )
            ids = enc["input_ids"]
            if len(ids) >= 4:
                self.samples.append(ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = torch.tensor(self.samples[idx], dtype=torch.long)
        return {
            "input_ids":      ids,
            "attention_mask": torch.ones_like(ids),
            "labels":         ids.clone(),
        }


def build_dapt_dataset(
    texts:         list[str],
    tokenizer:     PreTrainedTokenizerBase,
    model_type:    str,        # "seq2seq" | "causal"
    max_input_len: int = 512,
    noise_density: float = 0.15,
    mean_noise_span: float = 3.0,
    seed: int = 42,
) -> Dataset:
    """Factory: returns the right DAPT dataset for the chosen model type."""
    if model_type == "seq2seq":
        return SpanCorruptionDataset(
            texts, tokenizer, max_input_len, 192,
            noise_density, mean_noise_span, seed,
        )
    else:
        return CausalLMDAPTDataset(texts, tokenizer, max_input_len)
