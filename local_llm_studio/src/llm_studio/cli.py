"""Command-line entry point for local dataset validation and LoRA training."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from llm_studio.data import dataset_summary, load_jsonl, sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-studio", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate a local JSONL dataset")
    validate.add_argument("data", type=Path)
    validate.add_argument("--format", choices=("auto", "instruction", "messages"), default="auto")
    validate.add_argument("--report", type=Path)

    routing = commands.add_parser("routing-baseline", help="Score a locked ticket-routing split")
    routing.add_argument("data", type=Path)
    routing.add_argument("--sha256", required=True)
    routing.add_argument(
        "--model", type=Path, help="Optional local pretrained chat model directory"
    )
    routing.add_argument("--model-mode", choices=("generated", "constrained"), default="generated")
    routing.add_argument("--report", type=Path)

    train = commands.add_parser("train", help="Fine-tune a causal LM with a LoRA adapter")
    train.add_argument(
        "--model", required=True, help="Hugging Face model ID or local model directory"
    )
    train.add_argument("--revision", help="Required 40-character commit SHA for remote Hub models")
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--format", choices=("auto", "instruction", "messages"), default="auto")
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--epochs", type=float, default=2)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--gradient-accumulation-steps", type=int, default=8)
    train.add_argument("--max-seq-length", type=int, default=1024)
    train.add_argument("--validation-fraction", type=float, default=0.1)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--local-files-only", action="store_true")
    train.add_argument("--load-in-4bit", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "routing-baseline":
            from llm_studio.routing import (
                constrained_model,
                load_split,
                measure,
                prompted_model,
                text_classifier,
            )

            splits = load_split(args.data, args.sha256)
            result = {
                "dataset_sha256": args.sha256,
                "train_tickets": len(splits["train"]),
                "text_classifier": measure(splits["test"], text_classifier(splits["train"])),
            }
            if args.model is not None:
                if not args.model.is_dir():
                    raise ValueError("--model must be an existing local model directory")
                result["base_model_directory"] = str(args.model)
                result["model_mode"] = args.model_mode
                loader = constrained_model if args.model_mode == "constrained" else prompted_model
                result["prompted_base"] = measure(splits["test"], loader(args.model))
            elif args.model_mode != "generated":
                raise ValueError("--model-mode constrained requires --model")
            encoded = json.dumps(result, indent=2)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("x", encoding="utf-8") as stream:
                    stream.write(encoded + "\n")
            print(encoded)
            return 0

        if args.command == "validate":
            conversations = load_jsonl(args.data, args.format)
            report = {
                "dataset": str(args.data),
                "sha256": sha256_file(args.data),
                **dataset_summary(conversations),
            }
            output = json.dumps(report, indent=2)
            print(output)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(output + "\n", encoding="utf-8")
            return 0

        from llm_studio.training import train_lora

        metadata = train_lora(
            model_name_or_path=args.model,
            revision=args.revision,
            dataset_path=args.data,
            output_dir=args.output,
            data_format=args.format,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_seq_length=args.max_seq_length,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            local_files_only=args.local_files_only,
            load_in_4bit=args.load_in_4bit,
        )
        print(json.dumps(metadata, indent=2, default=str))
        return 0
    except (OSError, ValueError, RuntimeError, FileExistsError) as error:
        logging.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
