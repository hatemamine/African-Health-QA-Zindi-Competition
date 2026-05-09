"""
Multiple-Choice QA head on top of AfroXLMR (or any XLM-R variant).

Architecture
────────────
Input  : (batch, num_choices, seq_len)  — 4 (question, choice) encodings
Encoder: AutoModel  (AfroXLMR / AfriBERTa / mDeBERTa …)
Pool   : [CLS] hidden state → (batch, num_choices, hidden_size)
Score  : Linear(hidden_size, 1) → (batch, num_choices)
Loss   : CrossEntropyLoss over the 4 scores

This follows the standard HuggingFace MultipleChoiceModelOutput convention,
making it compatible with the Trainer API.

Supported open-source backbones (open-source alternatives to AfroLM)
──────────────────────────────────────────────────────────────────────
| Model                              | Languages | Params  |
|------------------------------------|-----------|---------|
| Davlan/afro-xlmr-base   ← default  | 17+ Afr   | 125 M   |
| Davlan/afro-xlmr-large             | 17+ Afr   | 355 M   |
| castorini/afriberta_large          | 11 Afr    | 125 M   |
| microsoft/mdeberta-v3-base         | 100 langs | 86 M    |
| xlm-roberta-base                   | 100 langs | 125 M   |
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, PreTrainedModel


class AfricanHealthQAModel(PreTrainedModel):
    """Encoder + linear scoring head for multiple-choice QA."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.num_choices = getattr(config, "num_choices", 4)
        self.encoder = AutoModel.from_config(config)
        hidden = config.hidden_size
        self.dropout = nn.Dropout(getattr(config, "hidden_dropout_prob", 0.1))
        self.classifier = nn.Linear(hidden, 1)
        self.post_init()

    def forward(
        self,
        input_ids:      torch.Tensor | None = None,  # (B, C, L)
        attention_mask: torch.Tensor | None = None,  # (B, C, L)
        token_type_ids: torch.Tensor | None = None,  # (B, C, L)
        labels:         torch.Tensor | None = None,  # (B,)
        **kwargs,
    ):
        batch_size, num_choices, seq_len = input_ids.shape

        # Flatten choices into the batch dimension
        flat = lambda t: t.view(-1, seq_len) if t is not None else None

        outputs = self.encoder(
            input_ids=flat(input_ids),
            attention_mask=flat(attention_mask),
            token_type_ids=flat(token_type_ids),
        )

        # Pool: use [CLS] token (first token) hidden state
        pooled = outputs.last_hidden_state[:, 0, :]  # (B*C, H)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)              # (B*C, 1)
        logits = logits.view(batch_size, num_choices) # (B, C)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        from transformers.modeling_outputs import MultipleChoiceModelOutput
        return MultipleChoiceModelOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def build_model(
    model_name: str = "Davlan/afro-xlmr-base",
    num_choices: int = 4,
    dropout: float = 0.1,
) -> tuple[AfricanHealthQAModel, object]:
    """Load backbone config + weights, attach QA head, return (model, tokenizer)."""
    from transformers import AutoTokenizer

    config = AutoConfig.from_pretrained(model_name)
    config.num_choices = num_choices
    config.hidden_dropout_prob = dropout

    model = AfricanHealthQAModel.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
