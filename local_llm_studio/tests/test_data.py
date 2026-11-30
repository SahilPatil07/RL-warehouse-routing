from __future__ import annotations

import json

import pytest

from llm_studio.data import dataset_summary, load_jsonl, sha256_file
from llm_studio.training import split_dataset


def _write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_loads_instruction_and_chat_formats(tmp_path):
    instruction = tmp_path / "instruction.jsonl"
    _write_rows(instruction, [{"instruction": "Do a task", "input": "Context", "output": "Done"}])
    loaded_instruction = load_jsonl(instruction)
    assert loaded_instruction[0] == [
        {"role": "user", "content": "Do a task\n\nContext:\nContext"},
        {"role": "assistant", "content": "Done"},
    ]

    chat = tmp_path / "chat.jsonl"
    _write_rows(
        chat,
        [
            {
                "messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Answer"},
                ]
            }
        ],
    )
    assert load_jsonl(chat, "messages")[0][-1]["content"] == "Answer"


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([{"instruction": "", "output": "A"}], "instruction"),
        ([{"instruction": "Q", "output": ""}], "output"),
        ([{"messages": [{"role": "user", "content": "Q"}]}], "at least two"),
        (
            [
                {
                    "messages": [
                        {"role": "user", "content": "Q"},
                        {"role": "user", "content": "Again"},
                    ]
                }
            ],
            "final message",
        ),
        (
            [
                {
                    "messages": [
                        {"role": "user", "content": "Q"},
                        {"role": "tool", "content": "bad"},
                        {"role": "assistant", "content": "A"},
                    ]
                }
            ],
            "role must be",
        ),
    ],
)
def test_rejects_malformed_rows(tmp_path, rows, expected):
    source = tmp_path / "bad.jsonl"
    _write_rows(source, rows)
    with pytest.raises(ValueError, match=expected):
        load_jsonl(source)


def test_rejects_invalid_json_and_duplicates(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text('{"instruction":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Line 1: invalid JSON"):
        load_jsonl(source)
    row = {"instruction": "Q", "output": "A"}
    _write_rows(source, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        load_jsonl(source)


def test_summary_hash_and_deterministic_split(tmp_path):
    source = tmp_path / "dataset.jsonl"
    _write_rows(source, [{"instruction": f"Q{i}", "output": f"A{i}"} for i in range(10)])
    conversations = load_jsonl(source)
    assert dataset_summary(conversations)["examples"] == 10
    assert len(sha256_file(source)) == 64
    first = split_dataset(conversations, 0.2, 7)
    second = split_dataset(conversations, 0.2, 7)
    assert first == second
    assert (len(first[0]), len(first[1])) == (8, 2)
