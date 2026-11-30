"""Locked-split maintenance routing benchmark; no ticket text in output reports."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from math import sqrt
from pathlib import Path
from time import perf_counter

LABELS = ("mechanical", "electrical", "controls", "needs_review")
PROMPT = (
    "Route the maintenance ticket. Reply with exactly one queue name: mechanical "
    "(moving parts or leaks), electrical (power or wiring), controls (software, sensors "
    "or automation), needs_review (insufficient or conflicting information)."
)


def load_split(path, expected_sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Routing dataset does not match the locked SHA-256")
    groups = {}
    texts = set()
    splits = {"train": [], "test": []}
    for line, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        row = json.loads(text)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("group", "text", "split", "label")
        ):
            raise ValueError(f"Invalid routing fields at line {line}")
        split, label = row["split"], row["label"]
        if split not in splits or label not in LABELS:
            raise ValueError(f"Unknown split or label at line {line}")
        group = row["group"].strip().casefold()
        normalized = tuple(re.findall(r"\w+", row["text"].casefold()))
        if not normalized or normalized in texts or groups.setdefault(group, split) != split:
            raise ValueError(f"Empty, duplicate, or cross-split incident at line {line}")
        texts.add(normalized)
        splits[split].append((row["text"], label))
    if any({label for _, label in rows} != set(LABELS) for rows in splits.values()):
        raise ValueError("Every split must represent every queue")
    return splits


def text_classifier(train):
    def vector(text):
        return Counter(re.findall(r"\w+", text.casefold()))

    profiles = {label: Counter() for label in LABELS}
    for text, label in train:
        profiles[label].update(vector(text))

    def predict(text):
        query = vector(text)
        scores = {
            label: sum(query[token] * count for token, count in profile.items())
            / sqrt(sum(count**2 for count in profile.values()))
            for label, profile in profiles.items()
        }
        winners = [label for label in LABELS if scores[label] == max(scores.values())]
        return winners[0] if len(winners) == 1 else "needs_review"

    return predict


def prompted_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()

    def predict(text):
        messages = [{"role": "user", "content": f"{PROMPT}\nTicket: {text}\nQueue:"}]
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            return_tensors="pt",
        )
        with torch.inference_mode():
            generated = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(generated[0, ids.shape[1] :], skip_special_tokens=True)
        return answer.strip().casefold()

    return predict


def score_label_tokens(model, prompt_ids, candidates):
    """Sum conditional log probabilities over each complete candidate token sequence."""
    import torch

    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty tokenized prompt")
    scores = {}
    with torch.inference_mode():
        for label, token_ids in candidates.items():
            if not token_ids:
                raise ValueError(f"Empty token sequence for label {label}")
            continuation = torch.tensor([token_ids], dtype=torch.long, device=prompt_ids.device)
            combined = torch.cat((prompt_ids, continuation), dim=1)
            logits = model(input_ids=combined, attention_mask=torch.ones_like(combined)).logits
            start = prompt_ids.shape[1] - 1
            token_logits = logits[:, start : start + len(token_ids), :].float()
            score = (
                torch.log_softmax(token_logits, dim=-1).gather(-1, continuation.unsqueeze(-1)).sum()
            )
            if not torch.isfinite(score).item():
                raise RuntimeError(f"Non-finite model score for label {label}")
            scores[label] = float(score.item())
    if not scores:
        raise ValueError("No candidate labels supplied")
    return scores


def constrained_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()

    def predict(text):
        messages = [{"role": "user", "content": f"{PROMPT}\nTicket: {text}\nQueue:"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        candidates = {}
        for label in LABELS:
            full = tokenizer(prompt + " " + label, add_special_tokens=False)["input_ids"]
            if full[: len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError(
                    "Tokenizer does not preserve the prompt boundary for label scoring"
                )
            candidates[label] = full[len(prefix) :]
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit and len(prefix) + max(map(len, candidates.values())) > limit:
            raise ValueError("Prompt exceeds the model context window")
        prompt_ids = torch.tensor([prefix], dtype=torch.long, device=model.device)
        scores = score_label_tokens(model, prompt_ids, candidates)
        highest = max(scores.values())
        winners = [label for label, score in scores.items() if score == highest]
        if len(winners) != 1:
            raise RuntimeError("Model produced tied routing scores; no route selected")
        return winners[0]

    return predict


def measure(test, predict):
    matrix = {label: dict.fromkeys((*LABELS, "invalid"), 0) for label in LABELS}
    start = perf_counter()
    for text, actual in test:
        prediction = predict(text)
        matrix[actual][prediction if prediction in LABELS else "invalid"] += 1
    elapsed = perf_counter() - start
    recall, f1 = {}, {}
    for label in LABELS:
        hits = matrix[label][label]
        actual = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        recall[label] = hits / actual
        f1[label] = 2 * hits / (actual + predicted)
    macro = sum(f1.values()) / len(LABELS)
    return {
        "tickets": len(test),
        "macro_f1": macro,
        "recall": recall,
        "review_rate": sum(row["needs_review"] for row in matrix.values()) / len(test),
        "invalid_outputs": sum(row["invalid"] for row in matrix.values()),
        "confusion_actual_by_predicted": matrix,
        "mean_seconds": elapsed / len(test),
        "meets_demo_targets": macro >= 0.8 and recall["needs_review"] == 1,
    }
