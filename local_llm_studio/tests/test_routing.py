import hashlib
import json

import pytest

from llm_studio.routing import LABELS, load_split, measure, text_classifier


@pytest.mark.parametrize("problem", ["digest", "duplicate", "group", "none"])
def test_locked_groups(tmp_path, problem):
    rows = [
        {"split": split, "label": label, "text": f"{split} {label}", "group": f"{split}-{label}"}
        for split in ("train", "test")
        for label in LABELS
    ]
    if problem == "duplicate":
        rows[-1]["text"] = rows[0]["text"].upper()
    if problem == "group":
        rows[-1]["group"] = rows[0]["group"]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if problem != "none":
        with pytest.raises(ValueError):
            load_split(path, "wrong" if problem == "digest" else digest)
        return
    splits = load_split(path, digest)
    assert measure(splits["test"], text_classifier(splits["train"]))["macro_f1"] == 1
    invalid = measure(splits["test"], lambda _: "some explanation")
    assert invalid["invalid_outputs"] == 4
    assert not invalid["meets_demo_targets"]


def test_score_label_tokens_counts_every_token_and_rejects_nonfinite():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from llm_studio.routing import score_label_tokens

    class Model:
        def __call__(self, input_ids, attention_mask):
            logits = torch.zeros((1, input_ids.shape[1], 5))
            logits[0, 0, 1] = 3
            logits[0, 0, 2] = 2
            logits[0, 1, 3] = 5
            return SimpleNamespace(logits=logits)

    scores = score_label_tokens(Model(), torch.tensor([[0]]), {"short": [1], "multi": [2, 3]})
    assert scores["short"] > scores["multi"]
    first = torch.log_softmax(torch.tensor([0.0, 3.0, 2.0, 0.0, 0.0]), dim=0)[2]
    second = torch.log_softmax(torch.tensor([0.0, 0.0, 0.0, 5.0, 0.0]), dim=0)[3]
    assert scores["multi"] == pytest.approx((first + second).item())

    class BadModel:
        def __call__(self, input_ids, attention_mask):
            return SimpleNamespace(logits=torch.full((1, input_ids.shape[1], 5), float("nan")))

    with pytest.raises(RuntimeError, match="Non-finite"):
        score_label_tokens(BadModel(), torch.tensor([[0]]), {"bad": [1]})
    with pytest.raises(ValueError, match="Empty token"):
        score_label_tokens(Model(), torch.tensor([[0]]), {"bad": []})


def test_inference_failure_does_not_produce_report():
    def failure(_text):
        raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        measure([("private ticket", label) for label in LABELS], failure)


def test_constrained_model_rejects_ties_and_bad_token_boundaries(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from types import SimpleNamespace

    from llm_studio.routing import constrained_model

    class Tokenizer:
        bad_boundary = False

        def apply_chat_template(self, messages, **kwargs):
            return "prompt"

        def __call__(self, text, **kwargs):
            if text == "prompt":
                return {"input_ids": [1]}
            return {"input_ids": [0 if self.bad_boundary else 1, 2]}

    class Model:
        config = SimpleNamespace(max_position_embeddings=32)
        device = torch.device("cpu")

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            return SimpleNamespace(logits=torch.zeros((1, input_ids.shape[1], 4)))

    tokenizer = Tokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: Model()
    )
    predict = constrained_model("local")
    with pytest.raises(RuntimeError, match="tied"):
        predict("ticket")
    tokenizer.bad_boundary = True
    with pytest.raises(ValueError, match="prompt boundary"):
        predict("ticket")


def test_constrained_cli_without_model_fails(tmp_path):
    from llm_studio.cli import main

    rows = [
        {"split": split, "label": label, "text": f"{split} {label}", "group": f"{split}-{label}"}
        for split in ("train", "test")
        for label in LABELS
    ]
    source = tmp_path / "tickets.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    report = tmp_path / "report.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert (
        main(
            [
                "routing-baseline",
                str(source),
                "--sha256",
                digest,
                "--model-mode",
                "constrained",
                "--report",
                str(report),
            ]
        )
        == 2
    )
    assert not report.exists()
