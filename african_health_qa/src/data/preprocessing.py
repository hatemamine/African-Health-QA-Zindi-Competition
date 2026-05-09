"""
Text preprocessing for multilingual African health QA.

Normalises Unicode, strips noise common in web-scraped African-language text,
and maps answer letters to integer labels understood by the model.
"""

import re
import unicodedata
import pandas as pd

LABEL2IDX = {"A": 0, "B": 1, "C": 2, "D": 3}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE   = re.compile(r"<[^>]+>")


def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = _HTML_TAG_RE.sub(" ", text)
    # NFC normalisation covers composed diacritics (Yorùbá, Éwé, …)
    text = unicodedata.normalize("NFC", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def preprocess_dataframe(
    df: pd.DataFrame,
    question_col: str = "question",
    choice_cols: list[str] | None = None,
    answer_col: str | None = "answer",
) -> pd.DataFrame:
    """Clean text columns in-place and add an integer `label` column."""
    if choice_cols is None:
        choice_cols = ["A", "B", "C", "D"]

    df = df.copy()
    df[question_col] = df[question_col].map(_clean_text)
    for c in choice_cols:
        if c in df.columns:
            df[c] = df[c].map(_clean_text)

    if answer_col and answer_col in df.columns:
        # Normalise: strip whitespace, uppercase
        df[answer_col] = df[answer_col].str.strip().str.upper()
        df["label"] = df[answer_col].map(LABEL2IDX)

    return df
