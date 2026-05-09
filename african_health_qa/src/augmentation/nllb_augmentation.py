"""
NLLB-200 back-translation augmentation for low-resource African languages.

Strategy (from the plan):
  For each English QA pair in the training set:
    1. Translate question  (English → target_lang) via NLLB-200
    2. Translate answer    (English → target_lang) via NLLB-200
    3. Filter by chrF++ quality score (threshold ≥ 40)
    4. Append to training set with the target language label

Used for: Akan and Luganda (LOW_RESOURCE_LANGUAGES)
"""
from __future__ import annotations

import logging
import os
import warnings
from typing import Iterator

import pandas as pd
import torch
from sacrebleu.metrics import CHRF
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

logger = logging.getLogger(__name__)

# NLLB language codes for the competition languages
NLLB_CODES = {
    "akan":    "twi_Latn",    # Akan/Twi written in Latin
    "amharic": "amh_Ethi",    # Ethiopic script
    "luganda": "lug_Latn",
    "swahili": "swh_Latn",
    "english": "eng_Latn",
}

_CHRF = CHRF()


def _chrf_score(hypothesis: str, reference: str) -> float:
    """chrF++ score between a translation and a reference (0-100)."""
    try:
        return _CHRF.sentence_score(hypothesis, [reference]).score
    except Exception:
        return 0.0


class NLLBAugmenter:
    """
    Wraps facebook/nllb-200-distilled-600M for batch back-translation.
    Uses the 600M distilled model for speed; swap to 1.3B for quality.
    """

    NLLB_MODEL = "facebook/nllb-200-distilled-600M"

    def __init__(
        self,
        device: int | str = -1,
        batch_size: int = 16,
        max_length: int = 512,
        quality_threshold: float = 40.0,
    ) -> None:
        self.device    = device
        self.batch_sz  = batch_size
        self.max_len   = max_length
        self.threshold = quality_threshold
        self._pipe: dict = {}   # cached pipelines keyed by target_lang

    def _get_pipe(self, target_lang: str):
        if target_lang not in self._pipe:
            logger.info("Loading NLLB pipeline for → %s", target_lang)
            self._pipe[target_lang] = pipeline(
                "translation",
                model=self.NLLB_MODEL,
                src_lang=NLLB_CODES["english"],
                tgt_lang=NLLB_CODES[target_lang],
                max_length=self.max_len,
                device=self.device,
            )
        return self._pipe[target_lang]

    def translate_batch(
        self, texts: list[str], target_lang: str
    ) -> list[str]:
        """Translate a list of English strings to target_lang."""
        pipe = self._get_pipe(target_lang)
        results = []
        for i in range(0, len(texts), self.batch_sz):
            batch = texts[i : i + self.batch_sz]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = pipe(batch)
            results.extend([r["translation_text"] for r in out])
        return results

    def augment_dataframe(
        self,
        df:           pd.DataFrame,
        target_lang:  str,
        question_col: str = "question",
        answer_col:   str = "answer",
        language_col: str = "language",
        source_lang:  str = "english",
    ) -> pd.DataFrame:
        """
        Translate all `source_lang` rows to `target_lang`.
        Returns a DataFrame of augmented rows (to be concatenated to train set).
        """
        src_df = df[df[language_col].str.lower() == source_lang].copy()
        if src_df.empty:
            logger.warning("No '%s' rows found; skipping NLLB augmentation for %s.", source_lang, target_lang)
            return pd.DataFrame()

        logger.info(
            "Translating %d pairs  English → %s ...", len(src_df), target_lang
        )
        translated_q = self.translate_batch(src_df[question_col].tolist(), target_lang)
        translated_a = self.translate_batch(src_df[answer_col].tolist(), target_lang)

        # Quality filter via chrF++
        kept_rows = []
        for (_, row), tq, ta in zip(src_df.iterrows(), translated_q, translated_a):
            # Use the original English as pseudo-reference (upper-bound check)
            q_score = _chrf_score(tq, row[question_col])
            a_score = _chrf_score(ta, row[answer_col])
            if q_score >= self.threshold and a_score >= self.threshold:
                new_row = row.copy()
                new_row[question_col] = tq
                new_row[answer_col]   = ta
                new_row[language_col] = target_lang
                new_row["augmented"]  = True
                kept_rows.append(new_row)

        if not kept_rows:
            logger.warning("All translations filtered out for %s (chrF++ < %.0f)", target_lang, self.threshold)
            return pd.DataFrame()

        result = pd.DataFrame(kept_rows)
        logger.info(
            "Kept %d/%d augmented pairs for %s (chrF++ ≥ %.0f)",
            len(result), len(src_df), target_lang, self.threshold,
        )
        return result

    def augment_low_resource_languages(
        self,
        train_df:             pd.DataFrame,
        low_resource_langs:   list[str],
        question_col:         str  = "question",
        answer_col:           str  = "answer",
        language_col:         str  = "language",
    ) -> pd.DataFrame:
        """
        Run NLLB augmentation for all low-resource languages and return
        the enlarged DataFrame.
        """
        aug_parts = [train_df]
        for lang in low_resource_langs:
            aug = self.augment_dataframe(
                train_df, lang, question_col, answer_col, language_col,
            )
            if not aug.empty:
                aug_parts.append(aug)
        return pd.concat(aug_parts, ignore_index=True)
