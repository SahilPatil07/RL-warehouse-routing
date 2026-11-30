# Local LLM Studio

A local-first starter for validating private instruction/chat datasets and
fine-tuning an existing causal language model with LoRA. It does not train a
foundation model from scratch. Dataset contents stay on the machine: there is
no upload, telemetry, hosted tracking, or `trust_remote_code` model execution.

## Install

Python 3.10+ is required. Install the matching PyTorch build for your hardware
from the official PyTorch selector, then install this project and its training
extra:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -e ".[train,test]"
```

The generic PyTorch install command may select CPU-only PyTorch. For NVIDIA
CUDA, use the CUDA-specific command from https://pytorch.org/get-started/locally/.
Windows QLoRA/bitsandbytes support is not promised; start with regular LoRA or
use a supported Linux environment. Loading even a LoRA model requires memory
for the base model. Check the model's size and license before downloading it.
For supported Linux/NVIDIA QLoRA setups, install the additional extra with
`python -m pip install -e ".[train,qlora]"` after installing the matching PyTorch build.

## Offline CPU smoke test

After installing `.[train,test]`, run this from the `local_llm_studio` directory:

```powershell
python -m pytest tests/test_training.py -k offline_cpu_adapter_round_trip -rs
```

Expect **1 passed**, not skipped. The test creates a tiny random model, tokenizer,
and four synthetic tickets in a temporary directory. It trains a real LoRA adapter,
checks that the adapter changes the base model's logits, and reloads the exported
adapter and tokenizer to verify the pre-save logits and greedy predictions. It
needs no downloaded model, external dataset, or GPU. This checks the training and
export mechanics, not ticket-routing accuracy or GPU/QLoRA support.

## Dataset

JSON Lines, one example per line. Instruction format:

```json
{"instruction":"Explain a safe restart procedure.","input":"Pump model A","output":"Follow the authorized site procedure..."}
```

Chat format:

```json
{"messages":[{"role":"system","content":"Answer using the supplied maintenance procedure."},{"role":"user","content":"What does warning W14 mean?"},{"role":"assistant","content":"W14 means..."}]}
```

Chat rows are rendered using the selected tokenizer's own chat template. If the
base model has no chat template, choose a compatible instruct/chat model or add
a reviewed template; this tool will not silently invent one. Training supervises
the final assistant response for each row. Prior turns are context only.

Validate data before a run:

```powershell
llm-studio validate .\data\maintenance.jsonl --format auto --report .\data\validation.json
```

The validator checks JSONL syntax, schema, empty content, duplicate examples,
and role order. It does not guarantee factual correctness, legal rights, consent,
PII removal, or safety. Review and minimize sensitive data before training.

## Fine-tune

### Establish a routing baseline first

The synthetic `examples/routing_pilot.jsonl` fixture contains 16 training tickets
and eight test incidents (two per queue). Labels are `mechanical`, `electrical`,
`controls`, and `needs_review` for insufficient or conflicting evidence. The
classifier uses train-only word counts; the zero-shot model sees only the prompt
and one ticket, not the training examples. The demo targets, fixed before scoring,
are macro-F1 >= 0.80 and `needs_review` recall = 1.0. These are not customer SLAs.

From this directory, install the current checkout with `python -m pip install -e ".[train]"`.
To reproduce the paired run, provision the public model once (about 270 MB):

```powershell
$model = python -c "from huggingface_hub import snapshot_download; print(snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct',revision='12fd25f77366fa6b3b4b768ec3050bf629380bac',allow_patterns=['*.json','*.txt','*.safetensors','*.jinja']))"
$env:HF_HUB_OFFLINE = '1'
llm-studio routing-baseline examples/routing_pilot.jsonl `
  --sha256 e661cc3d585951a42ac2b0a64fe1ccfffb37ddf6550e91a71a5270583fc1788b `
  --model $model --report runs/routing_reproduction.json
```

Omit `--model` for the dependency-free text classifier. The digest covers exact
file bytes; do not regenerate it at evaluation time. The evaluator rejects changed
bytes, shared incident groups across splits, and duplicate normalized text. Keep
related tickets under the same `group` when constructing a private fixture. Reports
contain aggregate metrics, not ticket text, and existing reports are not overwritten.

| Held-out synthetic results | Text classifier | SmolLM2-135M-Instruct |
| --- | ---: | ---: |
| Correct tickets | 6/8 | 0/8 |
| Macro-F1 | 0.742 | 0.000 |
| Recall on tickets requiring review | 2/2 | 0/2 |
| Invalid output format | 0/8 | 8/8 |

Neither met both targets. The base model failed the exact-label response contract;
this is not evidence that it misunderstood every ticket. Do not tune a prompt or
an adapter on these test results and then claim this fixture as fresh evidence.
Use authorized, incident-grouped data, a separate development split, and a new
locked final test before deciding whether fine-tuning adds value.

### Constrained label scoring

`--model-mode constrained` scores all four complete label continuations with
summed token log-probabilities and chooses the unique highest score. Labels are
tokenized in the prompt context, including a leading space; a changed token
boundary, context overflow, non-finite score, or exact tie stops evaluation
without publishing a result. The score is not a calibrated probability or a
confidence estimate: shorter labels can be favored. This is a research baseline,
not an automatic dispatch or abstention policy. The default `generated` mode
continues to measure exact free-text output separately.

The separate synthetic development fixture has eight train and eight development
rows (the file's `test` split is used only as development here). With the pinned
SmolLM2 snapshot above, local CPU results were macro-F1 0.10 and 0/2 review recall
for constrained scoring, versus 0.50 and 1/2 for the word-count baseline. The
model selected `mechanical` for every development row. This small, observed set
is not a final test or evidence of customer performance.

```powershell
llm-studio routing-baseline examples/routing_development.jsonl `
  --sha256 30986b265f6f09e70960c0ca6e11f31254dbc73fe0ebd1a4c98f118571a533f8 `
  --model $model --model-mode constrained --report runs/routing_development.json
```

Do not use the development results to choose or claim a final-test score. A real
pilot needs independently grouped authorized tickets, agreed error costs and
approval gates, and a newly locked final test.

### Train an adapter

```powershell
llm-studio train `
  --model Qwen/Qwen2.5-0.5B-Instruct `
  --revision <40-character-model-commit-sha> `
  --data .\data\maintenance.jsonl `
  --format messages `
  --output .\runs\maintenance-lora `
  --max-seq-length 1024 `
  --epochs 2 `
  --load-in-4bit
```

For private/offline base models, pass a local model directory and add
`--local-files-only`. The output is a PEFT adapter, not a standalone merged
model. Run metadata records the base-model identifier, dataset SHA-256, split
counts, training settings, and evaluation loss. No model or dataset is uploaded.
Remote Hub models require a full immutable commit SHA via `--revision`; model
branches and tags are not accepted. The revision is used for both tokenizer and
model loading and recorded in the run metadata.
Review the model's license and the adapter's intended distribution terms.

The initial release supports supervised fine-tuning only. It does not yet
provide a desktop UI, dataset connectors, automatic PII scrubbing, preference
optimization, inference server, general-purpose benchmark suite, or signed artifact registry.

## Example

`examples/maintenance_chat.jsonl` is a tiny, hand-written format demonstration;
it is not a useful training dataset. Do not expect meaningful model improvement
from it.