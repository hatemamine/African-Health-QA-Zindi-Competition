# African Health QA — Multilingual Open-Source Solution

Zindi competition: **Multilingual Health Question Answering in Low-Resource African Languages Challenge**

---

## Overview

This solution tackles the challenge of multilingual health question answering in low-resource African languages using an open-source approach inspired by the **AfroLM self-active learning framework** (Dossou et al., 2022, arXiv 2211.03263).

Rather than using AfroLM itself (which requires pre-training from scratch on 23 languages), we adapt its core insight — *iterative data-efficient training via self-active learning* — to **supervised fine-tuning** of a purpose-built African-language encoder.

---

## Architecture

```
Input: question + 4 choices (A/B/C/D)
   │
   ▼  for each (question, choice_i) pair
┌──────────────────────────────────────────────┐
│  AfroXLMR  (Davlan/afro-xlmr-base)           │
│  XLM-RoBERTa + MAFT on 17+ African languages │
│  125 M parameters                            │
└──────────────────────────────────────────────┘
   │  [CLS] hidden state  →  Linear(hidden, 1)
   ▼
 score_A  score_B  score_C  score_D
   │
   ▼  argmax → predicted answer
```

The `(B, 4, seq_len)` input convention follows HuggingFace's `MultipleChoiceModelOutput`, making the model compatible with the standard `Trainer` API.

---

## Open-Source Model Alternatives

| Model | Backbone | African Languages | Params | Notes |
|-------|----------|-------------------|--------|-------|
| **`Davlan/afro-xlmr-base`** *(default)* | XLM-R + MAFT | 17+ | 125 M | Best all-round coverage |
| `Davlan/afro-xlmr-large` | XLM-R + MAFT | 17+ | 355 M | Higher accuracy, more GPU |
| `castorini/afriberta_large` | RoBERTa from scratch | 11 | 125 M | AfroLM's direct predecessor |
| `microsoft/mdeberta-v3-base` | DeBERTa v3 | 100 langs | 86 M | Smaller, faster |
| `xlm-roberta-base` | XLM-R | 100 langs | 125 M | Generic multilingual baseline |

Change the backbone in `configs/config.yaml` under `model.name`.

---

## Self-Active Learning (AfroLM-Inspired)

Directly adapted from **Algorithm 1** of the AfroLM paper:

```
Round 0
  ├── Split labelled data:  D_train (80%)  +  D_held (20%)
  ├── Fine-tune model M on D_train
  └── Evaluate on val set

Round r (r = 1, 2, 3)
  ├── Score D_held with M  →  uncertainty = entropy over 4 choices
  ├── Select top-k most uncertain samples
  ├── Augment via iterative MLM masking  (AfroLM Algorithm 1)
  │     For each sentence s of length n:
  │       ts = ceil(n × 0.15) + 1  tokens to regenerate
  │       mask rightmost ts tokens one by one, predict with M, append
  │     → new paraphrase s′ with same gold label
  └── D_train ← D_train ∪ {selected + augmented}  →  retrain
```

Key differences from the AfroLM paper:

- We apply active learning to **fine-tuning** (not MLM pre-training)
- Uncertainty = **prediction entropy** over MCQ choices (not MLM perplexity)
- Augmentation preserves the gold answer label, so no new annotation is needed

---

## Project Structure

```
african_health_qa/
├── configs/
│   └── config.yaml              # All hyperparameters (model, data, AL)
├── data/
│   ├── raw/                     # Place Train.csv and Test.csv here
│   └── processed/               # Auto-generated preprocessed files
├── src/
│   ├── data/
│   │   ├── dataset.py           # HealthQADataset (MCQ format)
│   │   └── preprocessing.py     # Unicode normalisation, label mapping
│   ├── models/
│   │   └── qa_model.py          # AfricanHealthQAModel + build_model()
│   ├── training/
│   │   ├── trainer.py           # QATrainer (HF Trainer wrapper)
│   │   └── active_learning.py   # ActiveLearner (entropy / MLM aug)
│   └── utils/
│       └── metrics.py           # accuracy, F1, per-language breakdown
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── evaluate.py              # Evaluate checkpoint on labelled data
│   └── predict.py               # Generate Zindi submission CSV
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place competition data

```
data/raw/Train.csv   # columns: ID, question, A, B, C, D, answer, language
data/raw/Test.csv    # same columns minus 'answer'
```

### 3. Standard fine-tuning

```bash
cd african_health_qa
python scripts/train.py
```

### 4. Self-active learning (recommended for data-scarce settings)

```bash
python scripts/train.py --active-learning
```

### 5. Evaluate a checkpoint

```bash
python scripts/evaluate.py \
    --checkpoint outputs/checkpoints/final \
    --data data/raw/Train.csv
```

### 6. Generate submission

```bash
python scripts/predict.py \
    --checkpoint outputs/checkpoints/final \
    --output outputs/submission.csv
```

---

## Configuration Reference

Key settings in `configs/config.yaml`:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `model` | `name` | `Davlan/afro-xlmr-base` | HuggingFace model ID |
| `model` | `max_length` | `256` | Max tokens per (question, choice) pair |
| `training` | `num_epochs` | `10` | Epochs per AL round |
| `training` | `learning_rate` | `2e-5` | AdamW LR |
| `active_learning` | `enabled` | `true` | Toggle AL |
| `active_learning` | `num_rounds` | `3` | AL rounds (AfroLM used 3) |
| `active_learning` | `strategy` | `entropy` | `entropy` / `least_confidence` / `margin` |
| `active_learning` | `augmentation.enabled` | `true` | MLM-based paraphrase generation |
| `active_learning` | `augmentation.mask_ratio` | `0.15` | Fraction of tokens to regenerate (matches AfroLM) |

---

## References

```bibtex
@inproceedings{dossou-etal-2022-afrolm,
    title     = "{A}fro{LM}: A Self-Active Learning-based Multilingual Pretrained Language Model for 23 African Languages",
    author    = "Dossou, Bonaventure F. P. and others",
    booktitle = "Proceedings of the 2nd Workshop on Sustainable NLP",
    year      = "2022",
    url       = "https://aclanthology.org/2022.sustainlp-1.11"
}

@article{alabi2022multilingual,
    title   = "Multilingual language model adaptive fine-tuning: A study on African languages",
    author  = "Alabi, Jesujoba O. and others",
    journal = "arXiv preprint arXiv:2204.06487",
    year    = "2022"
}
```
