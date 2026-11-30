"""Strict JSONL validation for instruction and chat supervised fine-tuning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = {"auto", "instruction", "messages"}
ALLOWED_ROLES = {"system", "user", "assistant"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nonempty_text(value: Any, label: str, line_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Line {line_number}: {label} must be a non-empty string")
    return value.strip()


def _normalize_record(record: Any, data_format: str, line_number: int) -> list[dict[str, str]]:
    if not isinstance(record, dict):
        raise ValueError(f"Line {line_number}: each JSONL value must be an object")
    detected = data_format
    if detected == "auto":
        detected = "messages" if "messages" in record else "instruction"

    if detected == "instruction":
        instruction = _nonempty_text(record.get("instruction"), "instruction", line_number)
        answer = _nonempty_text(record.get("output"), "output", line_number)
        context = record.get("input", "")
        if not isinstance(context, str):
            raise ValueError(f"Line {line_number}: input must be a string when provided")
        prompt = instruction
        if context.strip():
            prompt = f"{instruction}\n\nContext:\n{context.strip()}"
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"Line {line_number}: messages must contain at least two turns")
    normalized: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ALLOWED_ROLES:
            raise ValueError(
                f"Line {line_number}: message {index} role must be system, user, or assistant"
            )
        normalized.append(
            {
                "role": message["role"],
                "content": _nonempty_text(
                    message.get("content"), f"message {index} content", line_number
                ),
            }
        )
    if normalized[-1]["role"] != "assistant":
        raise ValueError(f"Line {line_number}: final message must be from assistant")
    if not any(message["role"] == "user" for message in normalized):
        raise ValueError(f"Line {line_number}: conversation must contain a user message")
    if any(
        first["role"] == second["role"] == "assistant"
        for first, second in zip(normalized, normalized[1:], strict=False)
    ):
        raise ValueError(f"Line {line_number}: consecutive assistant messages are not supported")
    return normalized


def load_jsonl(path: str | Path, data_format: str = "auto") -> list[list[dict[str, str]]]:
    """Load and validate rows, returning normalized conversations."""
    if data_format not in SUPPORTED_FORMATS:
        raise ValueError(f"Unknown format {data_format!r}; choose from {sorted(SUPPORTED_FORMATS)}")
    source = Path(path)
    conversations: list[list[dict[str, str]]] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Line {line_number}: invalid JSON: {error.msg}") from error
            conversation = _normalize_record(record, data_format, line_number)
            fingerprint = json.dumps(conversation, ensure_ascii=False, sort_keys=True)
            if fingerprint in seen:
                raise ValueError(f"Line {line_number}: duplicate normalized example")
            seen.add(fingerprint)
            conversations.append(conversation)
    if not conversations:
        raise ValueError("Dataset has no non-empty examples")
    return conversations


def dataset_summary(conversations: list[list[dict[str, str]]]) -> dict[str, Any]:
    assistant_responses = [conversation[-1]["content"] for conversation in conversations]
    return {
        "examples": len(conversations),
        "assistant_characters": sum(map(len, assistant_responses)),
        "average_assistant_characters": sum(map(len, assistant_responses)) / len(conversations),
        "normalized_schema": "conversation",
        "training_ready": len(conversations) >= 3,
        "note": "Three examples are only a technical minimum, not a quality recommendation.",
    }
