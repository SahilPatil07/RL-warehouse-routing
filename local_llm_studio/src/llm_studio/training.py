"""LoRA supervised fine-tuning with model-native chat templates."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_studio.data import load_jsonl, sha256_file

LOGGER = logging.getLogger("llm_studio.train")


def split_dataset(
    conversations: list[list[dict[str, str]]], validation_fraction: float, seed: int
) -> tuple[list[list[dict[str, str]]], list[list[dict[str, str]]]]:
    if len(conversations) < 3:
        raise ValueError("Training requires at least three examples for train/validation splitting")
    if not 0.01 <= validation_fraction <= 0.5:
        raise ValueError("Validation fraction must be between 0.01 and 0.5")
    indexes = list(range(len(conversations)))
    indexes.sort(key=lambda index: hashlib.sha256(f"{seed}:{index}".encode()).digest())
    validation_count = min(max(round(len(indexes) * validation_fraction), 1), len(indexes) - 1)
    validation_indexes = set(indexes[:validation_count])
    train = [row for index, row in enumerate(conversations) if index not in validation_indexes]
    validation = [row for index, row in enumerate(conversations) if index in validation_indexes]
    return train, validation


def _optional_dependencies():
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as error:
        raise RuntimeError(
            'Training packages are missing. Install this project with `pip install -e ".[train]"`.'
        ) from error
    return (
        torch,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )


def train_lora(
    *,
    model_name_or_path: str,
    revision: str | None = None,
    dataset_path: str | Path,
    output_dir: str | Path,
    data_format: str = "auto",
    epochs: float = 2,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    max_seq_length: int = 1024,
    validation_fraction: float = 0.1,
    seed: int = 42,
    local_files_only: bool = False,
    load_in_4bit: bool = False,
) -> dict[str, Any]:
    if epochs <= 0 or learning_rate <= 0 or batch_size < 1:
        raise ValueError("Epochs, learning rate, and batch size must be positive")
    if not Path(model_name_or_path).is_dir() and not re.fullmatch(
        r"[0-9a-fA-F]{40}", revision or ""
    ):
        raise ValueError(
            "Remote Hugging Face models require --revision with a full 40-character commit SHA"
        )
    if gradient_accumulation_steps < 1 or max_seq_length < 16:
        raise ValueError("Gradient accumulation must be positive and max sequence length >= 16")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    conversations = load_jsonl(dataset_path, data_format)
    train_rows, validation_rows = split_dataset(conversations, validation_fraction, seed)
    (
        torch,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    ) = _optional_dependencies()
    if not torch.cuda.is_available():
        LOGGER.warning(
            "CUDA is unavailable; loading/training the base model on CPU may be very slow."
        )
    if load_in_4bit and not torch.cuda.is_available():
        raise ValueError(
            "4-bit bitsandbytes loading currently requires a supported NVIDIA CUDA setup"
        )

    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        revision=revision,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    quantized = load_in_4bit
    if quantized:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as error:
            raise RuntimeError(
                "4-bit training requires compatible bitsandbytes; install the `qlora` extra."
            ) from error
        if importlib.util.find_spec("bitsandbytes") is None:
            raise RuntimeError(
                "4-bit training requires compatible bitsandbytes; install the `qlora` extra."
            )
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, revision=revision, **model_kwargs
    )
    if quantized:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    def tokenize_conversation(conversation: list[dict[str, str]]) -> dict[str, list[int]]:
        prefix = tokenizer.apply_chat_template(
            conversation[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        completion = tokenizer(conversation[-1]["content"], add_special_tokens=False)["input_ids"]
        if tokenizer.eos_token_id is not None:
            completion = completion + [tokenizer.eos_token_id]
        if not completion:
            raise ValueError("Assistant response tokenized to an empty sequence")
        completion = completion[: max_seq_length - 1]
        prefix = prefix[-(max_seq_length - len(completion)) :]
        input_ids = prefix + completion
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prefix) + completion,
        }

    class ConversationDataset:
        def __init__(self, rows: list[list[dict[str, str]]]) -> None:
            self.items = [tokenize_conversation(row) for row in rows]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return self.items[index]

    class CompletionCollator:
        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
            labels = [feature["labels"] for feature in features]
            model_inputs = tokenizer.pad(
                [
                    {key: value for key, value in feature.items() if key != "labels"}
                    for feature in features
                ],
                padding=True,
                return_tensors="pt",
            )
            padded_labels = torch.full(
                (len(labels), model_inputs["input_ids"].shape[1]), -100, dtype=torch.long
            )
            for index, label in enumerate(labels):
                padded_labels[index, : len(label)] = torch.tensor(label, dtype=torch.long)
            model_inputs["labels"] = padded_labels
            return model_inputs

    train_dataset = ConversationDataset(train_rows)
    validation_dataset = ConversationDataset(validation_rows)
    if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters:
        evaluation_argument = {"eval_strategy": "epoch"}
    else:
        evaluation_argument = {"evaluation_strategy": "epoch"}
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=seed,
        data_seed=seed,
        fp16=bool(torch.cuda.is_available() and not use_bf16),
        bf16=use_bf16,
        gradient_checkpointing=True,
        **evaluation_argument,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CompletionCollator(),
    )
    train_metrics = trainer.train().metrics
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": model_name_or_path,
        "base_model_revision": revision or "local-directory",
        "dataset_sha256": sha256_file(dataset_path),
        "dataset_examples": len(conversations),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "format": data_format,
        "adapter": "LoRA",
        "load_in_4bit": load_in_4bit,
        "seed": seed,
        "training": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_seq_length": max_seq_length,
        },
        "train_metrics": train_metrics,
        "evaluation_metrics": eval_metrics,
        "artifact": "adapter/ (PEFT adapter; base model is not bundled)",
    }
    with (output / "run.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, default=str)
    return metadata
