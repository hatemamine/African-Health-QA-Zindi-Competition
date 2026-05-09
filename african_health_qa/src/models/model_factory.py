"""
Model factory: builds the right model + tokenizer + LoRA adapter for
mt5-large (seq2seq) or aya-expanse-8b (causal LM with QLoRA).
"""
from __future__ import annotations

import logging
import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training,
)

logger = logging.getLogger(__name__)


def _bnb_config(quant_cfg: dict) -> BitsAndBytesConfig:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    return BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=dtype_map.get(
            quant_cfg["bnb_4bit_compute_dtype"], torch.bfloat16
        ),
    )


def _lora_config(lora_cfg: dict) -> LoraConfig:
    task_type_map = {
        "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
        "CAUSAL_LM":    TaskType.CAUSAL_LM,
    }
    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg.get("bias", "none"),
        task_type=task_type_map[lora_cfg["task_type"]],
    )


def build_model_and_tokenizer(cfg: dict, stage: int = 1):
    """
    Load base model + tokenizer and wrap with LoRA for the given stage.

    Parameters
    ----------
    cfg   : full config dict from src/config.py
    stage : 1 (DAPT) or 2 (QA fine-tuning)

    Returns
    -------
    model, tokenizer
    """
    model_name  = cfg["model_name"]
    model_type  = cfg["model_type"]
    quant_cfg   = cfg.get("quantization")
    lora_key    = f"stage{stage}_lora"
    lora_cfg    = cfg[lora_key]

    logger.info("Loading %s  (stage %d LoRA, r=%d)", model_name, stage, lora_cfg["r"])

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Base model ─────────────────────────────────────────────────────────────
    load_kwargs = dict(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = _bnb_config(quant_cfg)

    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(**load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

    # ── QLoRA prep (4-bit only) ────────────────────────────────────────────────
    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )

    # ── LoRA wrapper ───────────────────────────────────────────────────────────
    peft_cfg = _lora_config(lora_cfg)
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def load_merged_checkpoint(checkpoint_dir: str, cfg: dict):
    """
    Load a checkpoint that had its LoRA weights merged into the base model.
    Returns (model, tokenizer) ready for Stage 2 LoRA wrapping.
    """
    model_type = cfg["model_type"]
    tokenizer  = AutoTokenizer.from_pretrained(checkpoint_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg   = cfg.get("quantization")
    load_kwargs = dict(
        pretrained_model_name_or_path=checkpoint_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = _bnb_config(quant_cfg)

    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(**load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Wrap with Stage 2 LoRA
    peft_cfg = _lora_config(cfg["stage2_lora"])
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def merge_lora_and_save(model, tokenizer, save_dir: str) -> None:
    """
    Merge the active LoRA adapter into the base weights and save.
    The saved checkpoint is a plain HuggingFace model (no PEFT dependency).
    """
    logger.info("Merging LoRA adapter into base weights → %s", save_dir)
    os.makedirs(save_dir, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info("Merged model saved.")
