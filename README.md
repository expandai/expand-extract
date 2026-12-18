# Expand Extruct

Structured extraction models: give them a document and a set of typed fields, and they return one value per field, or
null when the document does not say. Three sizes, each Gemma 4 with a LoRA adapter and extraction heads that we trained:

| Model | Base | Extract Index | Seconds per request, A100 | Seconds per request, H100 |
| --- | --- | --- | --- | --- |
| `small` | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 83.25 | 0.078 | 0.046 |
| `medium` | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | 86.43 | 0.119 | 0.066 |
| `large` | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | 89.44 | 0.243 | 0.122 |
| Turion Extract alpha (previous best) | Gemma 4 12B | 71.78 (75.30 as published) | 0.120 | 0.061 |

Extract Index with SQuAD 2.0's questions shuffled, all 1,997 requests (on the A100; the H100 run is within 0.06).
Seconds per request on one NVIDIA A100 80GB PCIe and on one NVIDIA H100 NVL, one request at a time, mean over a
300-request sample, with Turion Extract alpha run with its own code on the same GPUs.
**How it works and results: see [the blog post](https://expand.ai/blog/fast-accurate-structured-data-from-documents).**

This repository holds the inference code, the full training pipeline and the synthetic document generator, under
Apache-2.0; the weights are on Hugging Face.

## Install

Linux, one NVIDIA GPU with CUDA 12.6 drivers (GPU memory: small about 11 GB, medium 17 GB, large 31 GB) and
[uv](https://docs.astral.sh/uv/). The base models are gated on Hugging Face: accept Gemma's terms on the model pages and
log in (`hf auth login`); the pinned base checkpoint and our weights are downloaded on first use.

```bash
git clone https://github.com/expandai/expand-extruct && cd expand-extruct
uv sync
```

## Quickstart

```bash
uv run expand-extruct extract --model medium --request examples/request.json
```

```json
{
 "answers": {"invoice_number": "INV-2026-0418", "issued": "2026-03-03", "total": 504.6, "payment_term": 30,
             "items": ["Office chair, ergonomic", "Desk lamp LED"], "customer": "Bluewater Logistics", "delivery_date": null},
 "missing": []
}
```

From Python:

```python
from expand_extruct import ExtractModel

model = ExtractModel.load('medium')  # compiles every pass shape first: several minutes
result = model.extract({
    'state': 'Invoice INV-0042, issued 3 March 2026. Total due: 1,250.00 EUR within 30 days.',
    'fields': {
        'invoice_number': {'type': 'text'},
        'total': {'type': 'number', 'unit': 'EUR', 'decimals': 2},
        'issued': {'type': 'date'},
        'payment_term': {'type': 'duration', 'unit': 'days'},
        'po_number': {'type': 'text', 'instructions': 'The customer purchase order number'},
    },
})
result['answers']  # {'invoice_number': {'value': 'INV-0042'}, 'total': {'value': 1250}, 'issued': {'value': '2026-03-03'},
                   #  'payment_term': {'value': 30}, 'po_number': {'value': None}}
```

A request is the Extract Index format: the document as plain text (`state`), the fields with their type (`text`, `number`,
`date`, `time`, `datetime`, `duration`, or `list` with `items` of `text`, `number` or `date`) and optional `unit`,
`decimals`, `integer` and `instructions`, and an optional `reference_date` (`YYYY-MM-DD`) for dates written without a year
or relative to today. Dates and times come back as ISO strings, numbers and durations as numbers (a duration in the
field's unit). `missing` lists the fields whose reply could not be read as a value of their type.

To decode a whole suite of requests in the benchmark's format (a directory of `*.jsonl.gz` files with `{"id", "request"}`
per line), writing one record per request:

```bash
uv run expand-extruct evaluate --model medium --suite <dir> --out <new dir>
```

Loading compiles the passes for every shape they take and records them as CUDA graphs before the first request: up to 20
minutes the first time (large takes longest), a few minutes once torch's compile cache is warm. A prompt and its fields must fit 8,192 KV slots.

## Weights

On Hugging Face: [expandaix/expand-extruct-small](https://huggingface.co/expandaix/expand-extruct-small),
[-medium](https://huggingface.co/expandaix/expand-extruct-medium) and [-large](https://huggingface.co/expandaix/expand-extruct-large),
each with the model's LoRA adapter and heads, its model card (`turion_extract.json`) and the tokenizer it was trained
with. `expand_extruct/models.py` pins the commit of each and of its base checkpoint, and every file's sha256, checked
when a model loads. The large model's tokenizer is the one it was trained with, which differs slightly from the current
Gemma 4 12B tokenizer on Hugging Face.

## Training

```bash
GPUS=0,1 scripts/train.sh medium runs/medium      # the released recipe (about 6 H100-hours for medium)
GPUS=0 scripts/train.sh small runs/smoke smoke     # a few hundred rows: checks that the pipeline runs
uv run expand-extruct evaluate --model medium --weights runs/medium/heads/final --suite <dir> --out <new dir>
```

The steps, each also a module with its own command line: download the six public datasets' training splits
(`expand_extruct.data.download`; SQuAD 2.0, DROP, TAT-QA, CUAD, CORD v2, Few-NERD, not redistributed here) and build the
rows with the synthetic documents (`expand_extruct.data.build`, `expand_extruct.data.synth`); train the LoRA and the heads
together (`expand_extruct.train.joint`); label every training row with the model's own answers
(`expand_extruct.train.label`, `expand_extruct.train.writer_targets`); train the heads again on those answers with the
LoRA frozen and checked bit for bit (`expand_extruct.train.heads`). Documents that appear in the benchmark or in our
development set are left out (`expand_extruct/data/exclusions.json`).

The released models were trained on an earlier build of the same data: it read only the first of CUAD's three training
shards and still held 100 CORD receipts that the pipeline now holds out for our development set, so the pipeline's build
has 84,022 training rows against the released models' 83,226. The other sources, the synthetic documents and the recipe
are the same.

## Checks

On our development set (1,734 requests), the decoder the models were benchmarked and deployed with and this package
write the same tokens for every field of every request (medium: all 1,734; small and large: the first 300 each), and the
development index matches the benchmarked runs: small 81.66 against 81.67, medium 85.24 against 85.21, large 88.74
against 88.65. `uv run pytest tests --ignore tests/gpu` needs no GPU (it downloads the models' small files); `tests/gpu` runs on the CPU but needs the large
model's base checkpoint in the Hugging Face cache.

## License and credits

- Code and weights: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
- Base models: [Gemma 4](https://huggingface.co/google/gemma-4-12B-it) by Google, Apache-2.0.
- Extraction heads and prompt layout: Turion Extract alpha by Turion AI, Apache-2.0, included unmodified in
  `vendor/turion-extract`.
- Dataset converters: a rewrite of the suite builders of the Extract Index kit (MIT).
- Training data: SQuAD 2.0 (CC BY-SA 4.0), DROP (CC BY-SA 4.0), TAT-QA (CC BY 4.0), CUAD (CC BY 4.0), CORD v2
  (CC BY 4.0), Few-NERD (CC BY-SA 4.0), under their own licenses; downloaded by the pipeline, not redistributed.
