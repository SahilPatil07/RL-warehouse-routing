from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from llm_studio.training import train_lora


@pytest.mark.parametrize("revision", [None, "main", "latest", "a" * 39, "g" * 40])
def test_remote_model_requires_full_commit_sha(tmp_path, revision):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"instruction": f"Question {index}", "output": f"Answer {index}"})
            for index in range(3)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="40-character commit SHA"):
        train_lora(
            model_name_or_path="org/model",
            revision=revision,
            dataset_path=dataset,
            output_dir=output,
        )
    assert not output.exists()


def test_offline_cpu_adapter_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers

    base = tmp_path / "base"
    output = tmp_path / "run"
    words = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        "user",
        "assistant",
        "route",
        "pump",
        "valve",
        "fan",
        "motor",
        "mechanical",
    ]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ' ' + m.content + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    config = transformers.LlamaConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=None,
    )
    original = transformers.LlamaForCausalLM(config).eval()
    original.save_pretrained(base)
    prompt = "user route pump assistant"
    inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
    with torch.inference_mode():
        baseline = original(**inputs).logits.clone()
    dataset = tmp_path / "tickets.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"instruction": f"route {item}", "output": "mechanical"})
            for item in ("pump", "valve", "fan", "motor")
        ),
        encoding="utf-8",
    )

    reference = {}
    save = transformers.Trainer.save_model

    def observe_save(trainer, output_dir=None, **kwargs):
        if output_dir and Path(output_dir) == output / "adapter":
            assert trainer.state.global_step > 0
            assert trainer.model.device.type == "cpu"
            trainer.model.eval()
            with torch.inference_mode():
                reference["logits"] = trainer.model(**inputs).logits.clone()
            assert any(
                torch.count_nonzero(param).item()
                for name, param in trainer.model.named_parameters()
                if ".lora_B." in name
            )
        return save(trainer, output_dir, **kwargs)

    monkeypatch.setattr(transformers.Trainer, "save_model", observe_save)
    metadata = train_lora(
        model_name_or_path=str(base),
        dataset_path=dataset,
        output_dir=output,
        local_files_only=True,
        max_seq_length=32,
        epochs=1,
        learning_rate=0.005,
        gradient_accumulation_steps=1,
    )
    assert math.isfinite(metadata["evaluation_metrics"]["eval_loss"])
    assert not torch.allclose(baseline, reference["logits"])
    restored = peft.PeftModel.from_pretrained(
        transformers.AutoModelForCausalLM.from_pretrained(base, local_files_only=True),
        output / "adapter",
        local_files_only=True,
    ).eval()
    saved_tokenizer = transformers.AutoTokenizer.from_pretrained(
        output / "adapter", local_files_only=True
    )
    with torch.inference_mode():
        actual = restored(
            **saved_tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
        ).logits
    torch.testing.assert_close(actual, reference["logits"], rtol=1e-5, atol=1e-6)
    assert torch.equal(actual.argmax(-1), reference["logits"].argmax(-1))
