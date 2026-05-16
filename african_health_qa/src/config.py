"""
Centralised, model-adaptive configuration for the African Health QA pipeline.
Switch MODEL_CHOICE to get a fully wired config for either backbone.
"""
from __future__ import annotations
import torch

SUPPORTED_MODELS = ["mt5-large", "aya-expanse-8b"]

CONFIGS: dict[str, dict] = {
    # ──────────────────────────────────────────────────────────────────────────
    # mt5-large  (Google)  –  seq2seq, 1.2B params, bf16 on single A100/A10
    # ──────────────────────────────────────────────────────────────────────────
    "mt5-large": {
        "model_name":  "google/mt5-large",
        "model_type":  "seq2seq",          # drives all branching logic downstream
        "max_input_length":  256,
        "max_target_length": 512,
        "quantization": None,              # no quant needed for 1.2B
        # ── LoRA configs ───────────────────────────────────────────────────────
        "stage1_lora": {
            "r": 64,
            "lora_alpha": 128,
            # all attention projections + both FFN layers for vocab adaptation
            "target_modules": ["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "SEQ_2_SEQ_LM",
        },
        "stage2_lora": {
            "r": 32,
            "lora_alpha": 64,
            "target_modules": ["q", "k", "v", "o"],   # attention only → less overfit
            "lora_dropout": 0.10,
            "bias": "none",
            "task_type": "SEQ_2_SEQ_LM",
        },
        # ── Training hyperparameters ────────────────────────────────────────────
        "stage1_train": {
            "num_epochs": 3,
            "batch_size": 4,
            "gradient_accumulation_steps": 8,   # effective batch = 32
            "learning_rate": 5e-4,
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "bf16": True,
            "fp16": False,
            "optim": "adafactor",
            "save_steps": 500,
            "predict_with_generate": False,     # Stage 1 = MLM, no generation eval
        },
        "stage2_train": {
            "num_epochs": 5,
            "batch_size": 4,
            "eval_batch_size": 1,
            "gradient_accumulation_steps": 4,   # effective batch = 16
            "learning_rate": 3e-4,
            "warmup_ratio": 0.06,
            "weight_decay": 0.01,
            "label_smoothing_factor": 0.0,
            "optim": "adafactor",
            "save_steps": 200,
            "bf16": True,
            "fp16": False,
            "predict_with_generate": True,
        },
        # ── Inference ───────────────────────────────────────────────────────────
        "generation": {
            "num_beams": 4,
            "max_new_tokens": 512,
            "length_penalty": 1.0,
            "no_repeat_ngram_size": 3,
            "early_stopping": True,
        },
        # ── Stage 1 DAPT objective ──────────────────────────────────────────────
        "dapt_objective": "span_corruption",  # T5-native objective
        "noise_density": 0.15,
        "mean_noise_span": 3.0,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # aya-expanse-8b  (Cohere)  –  causal LM, 8B params, QLoRA 4-bit
    # Requires 2× A100 40GB or 1× A100 80GB
    # ──────────────────────────────────────────────────────────────────────────
    "aya-expanse-8b": {
        "model_name":  "CohereForAI/aya-expanse-8b",
        "model_type":  "causal",
        "max_input_length":  512,
        "max_target_length": 512,
        # QLoRA 4-bit quantisation – makes 8B trainable on 40 GB GPU
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
        },
        # ── LoRA configs ───────────────────────────────────────────────────────
        "stage1_lora": {
            "r": 64,
            "lora_alpha": 128,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "stage2_lora": {
            "r": 32,
            "lora_alpha": 64,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "lora_dropout": 0.10,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        # ── Training hyperparameters ────────────────────────────────────────────
        "stage1_train": {
            "num_epochs": 2,
            "batch_size": 1,
            "gradient_accumulation_steps": 32,  # effective batch = 32
            "learning_rate": 2e-4,
            "warmup_ratio": 0.03,
            "weight_decay": 0.01,
            "bf16": True,
            "fp16": False,
            "optim": "adamw_bnb_8bit",
            "save_steps": 500,
            "predict_with_generate": False,
        },
        "stage2_train": {
            "num_epochs": 3,
            "batch_size": 1,
            "eval_batch_size": 1,
            "gradient_accumulation_steps": 16,  # effective batch = 16
            "learning_rate": 1e-4,
            "warmup_ratio": 0.06,
            "weight_decay": 0.01,
            "label_smoothing_factor": 0.0,      # TRL SFTTrainer handles this
            "optim": "adamw_bnb_8bit",
            "save_steps": 200,
            "bf16": True,
            "fp16": False,
            "predict_with_generate": False,     # generation done separately
        },
        # ── Inference ───────────────────────────────────────────────────────────
        "generation": {
            "num_beams": 1,
            "max_new_tokens": 512,
            "do_sample": True,
            "temperature": 0.3,
            "top_p": 0.9,
        },
        # ── Stage 1 DAPT objective ──────────────────────────────────────────────
        "dapt_objective": "causal_lm",   # next-token prediction on raw text
        "noise_density": 0.15,
        "mean_noise_span": 3.0,
    },
}


def get_config(model_choice: str) -> dict:
    assert model_choice in CONFIGS, (
        f"Unknown model '{model_choice}'. Choose from {SUPPORTED_MODELS}"
    )
    cfg = CONFIGS[model_choice].copy()
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["model_choice"] = model_choice
    return cfg


# Language metadata used across the pipeline
LANGUAGE_META = {
    "akan":    {"code": "twi_GH",  "nllb": "twi_Latn", "script": "latin"},
    "amharic": {"code": "amh_ET",  "nllb": "amh_Ethi", "script": "ethiopic"},
    "luganda": {"code": "lug_UG",  "nllb": "lug_Latn", "script": "latin"},
    "swahili": {"code": "swh_KE",  "nllb": "swh_Latn", "script": "latin"},
    "english": {"code": "eng_XX",  "nllb": "eng_Latn", "script": "latin"},
}

LOW_RESOURCE_LANGUAGES = {"akan", "luganda"}   # need NLLB augmentation

LANGUAGE_DISPLAY = {
    "akan": "Akan", "amharic": "Amharic",
    "luganda": "Luganda", "swahili": "Swahili", "english": "English",
}
