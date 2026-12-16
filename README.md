# Expand Extract

Structured extraction models: give them a document and a set of typed fields, and they return one value per field, or
null when the document does not say. Three sizes, each Gemma 4 with a LoRA adapter and extraction heads that we trained:

| Model | Base | Extract Index | Seconds per request | Compute per request | Passes per request |
| --- | --- | --- | --- | --- | --- |
| `small` | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 83.25 | 0.109 | 4.1 TFLOPs | 8.0 |
| `medium` | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | 86.38 | 0.150 | 7.8 TFLOPs | 7.2 |
| `large` | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | 89.45 | 0.272 | 20.6 TFLOPs | 6.8 |
| Turion Extract alpha (previous best extraction model) | Gemma 4 12B | 71.78 (75.30 as published) | 0.112 | 13.3 TFLOPs | 1 |

[Extract Index](https://turion.ai/blog/turion-extract-alpha/) is the public benchmark for extraction models: 1,997
requests, 12,277 fields, seven tests. Every score here uses SQuAD 2.0 with its questions shuffled (see
[below](#a-fairer-squad-20-test)), which is why the previous best is at 71.78 rather than its published 75.30. Speed: one
NVIDIA A100 80 GB, one request at a time, mean over a 300-request sample. The [blog post](BLOG.md) has the plots and more.

This repository holds the weights (`weights/`), the inference code (`expand_extract/`), the full training pipeline
(`expand_extract/data/`, `expand_extract/train/`, `scripts/train.sh`) and the synthetic document generator, under
Apache-2.0.

## Quickstart

Linux, one NVIDIA GPU with CUDA 12.6 drivers (GPU memory: small about 11 GB, medium 16 GB, large 26 GB), [uv](https://docs.astral.sh/uv/)
and [git LFS](https://git-lfs.com/). The base models are gated on Hugging Face: accept Gemma's terms on the model pages
and log in (`hf auth login`); the pinned base checkpoint is downloaded on first use.

```bash
git lfs install
git clone https://github.com/expandai/expand-extract && cd expand-extract
uv sync
uv run expand-extract extract --model medium --request examples/request.json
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
from expand_extract import ExtractModel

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
or relative to today. Dates and times come back as ISO strings, numbers and durations as numbers (a duration in the field's
unit). `missing` lists the fields whose reply could not be read as a value of their type (on our development set, 8, 2
and 3 of 10,619 fields for small, medium and large). `expand-extract evaluate --model medium --suite <dir> --out <dir>`
decodes a whole suite of requests in the benchmark's format and writes one record per request.

Loading compiles the passes for every shape they take (CUDA graphs) before the first request: 10 to 15 minutes the first
time, a few minutes once torch's compile cache is warm. A prompt and its fields must fit 8,192 KV slots.

## How it works: point, then write

![Point, then write](docs/images/how-it-works.svg)

**Point.** The prompt lists the fields, then the document, then one short line per field. The model reads it in one forward
pass, and at each field's line small heads read the model's hidden state and draft an answer by pointing at the document:
where a value starts and ends, which numbers to add or subtract, which stretches of text are a list's items, or that the
field is empty. The heads follow the design of Turion Extract, whose Apache-2.0 code is included unmodified in
`vendor/turion-extract`.

**Write.** The same model then writes each field's answer as a one-field JSON reply, `{"total": 1250}`. Every field is its
own continuation of the shared prompt: it sees the document and itself, so all unfinished fields advance in the same
forward pass. Rather than one pass per token, each pass checks proposed tokens: the heads' draft for the field, and after a
mismatch, text copied from the document where the answer is heading or the guess that the value ends here. JSON syntax the
reply already determines (keys, braces) is fed without asking. The model keeps every proposed token that is its own greedy
choice and goes on from the first one that is not, so the answers are exactly those of plain greedy decoding (up to bf16
near-ties), in 7 to 8 passes per request.

Writing fixes what pointing gets wrong: the model can write a sum that appears nowhere in the text, keep a list item whole,
or decide that a field is empty. The drafts make the writing fast.

## Training

The training data is the training splits of six public datasets, converted to the Extract Index format, plus synthetic
business documents with exact labels from our generator (`expand_extract/data/synth.py`):

| Source | What it teaches | License |
| --- | --- | --- |
| SQuAD 2.0, questions shuffled | spans, and questions with no answer | CC BY-SA 4.0 |
| DROP | sums, counts, dates | CC BY-SA 4.0 |
| TAT-QA | tables and text, arithmetic | CC BY 4.0 |
| CUAD | contract clauses, and their absence | CC BY 4.0 |
| CORD v2 | receipts: totals and items | CC BY 4.0 |
| Few-NERD | lists of names and entities | CC BY-SA 4.0 |
| Our generator | 15,000 invoices, receipts, payslips, bank statements, tickets and more, in six languages | Apache-2.0 |

The pipeline downloads the datasets (they are not redistributed here). Documents that also appear in the benchmark, and
the documents of our development set, are left out (`expand_extract/data/exclusions.json`); the build fails if one would
reach a row.

The recipe, for each base:
1. **Data** (`expand_extract.data.download`, `expand_extract.data.build`): train and validation rows.
2. **Joint training** (`expand_extract.train.joint`): one LoRA (rank 32 on every linear layer of the language model) and the
   heads, trained together in one epoch, the heads' loss and the written answer's loss weighted equally, seed 0.
3. **Labels** (`expand_extract.train.label`): the trained model's own greedy answers on every training row.
4. **Targets** (`expand_extract.train.writer_targets`): rows with those answers as the heads' targets.
5. **Heads** (`expand_extract.train.heads`): the heads trained again on the writer's answers, the LoRA frozen and checked
   bit for bit unchanged. The drafts then match what the writer writes, so more of them are accepted.

`scripts/train.sh` runs all five steps:

```bash
GPUS=0,1 scripts/train.sh medium runs/medium         # the recipe (about 6 H100-hours for medium)
GPUS=0 scripts/train.sh small runs/smoke smoke        # a few hundred rows: a check that the pipeline runs
uv run expand-extract evaluate --model medium --weights runs/medium/heads/final --suite <dir> --out <dir>
```

The released models were trained on an earlier build of the same data: it read only the first of CUAD's three training
shards (813 documents in place of 1,707) and still held 100 CORD receipts that the pipeline now holds out for our
development set (729 in place of 631). The other sources, the synthetic documents and the recipe are the same.

## A fairer SQuAD 2.0 test

In the benchmark's SQuAD 2.0 test, a field's position says whether it has an answer. SQuAD 2.0 lists each paragraph's
answerable questions first and the unanswerable ones after them; the benchmark keeps that order and numbers the fields
q01, q02 and so on, so every empty field comes after every answered one. A model trained on SQuAD 2.0's training split,
which has the same order, learns the shortcut: Turion Extract alpha scores 93.3 on SQuAD 2.0 in the original order and
68.2 shuffled, which moves its index from 75.30 to 71.78. We shuffle the questions of each request with a fixed seed and
number them in the new order, in the test and in our training data (`expand_extract/data/sources.py`).

## Results by test

Extract Index, SQuAD 2.0 shuffled, all 1,997 requests:

| Model | Index | SQuAD 2.0 | CUAD | CORD | Documents | DROP | TAT-QA | Few-NERD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `small` | 83.25 | 84.1 | 78.5 | 97.0 | 93.9 | 73.5 | 69.2 | 86.5 |
| `medium` | 86.38 | 88.6 | 80.2 | 97.3 | 95.3 | 81.7 | 74.8 | 86.9 |
| `large` | 89.45 | 90.9 | 82.4 | 98.2 | 97.6 | 87.6 | 82.1 | 87.3 |
| Turion Extract alpha | 71.78 | 68.2 | 66.5 | 88.7 | 82.9 | 63.7 | 54.5 | 78.0 |

## Repository layout

- `expand_extract/`: the inference package. `api.py` (`ExtractModel`), `cli.py`, `model.py` (loading, the prompt pass and
  the heads), `decode.py` (the fields written in parallel on one KV cache), `field_decode.py` (one field's decoding loop),
  `grammar.py` (what the reply's JSON determines), `guesses.py` (end-of-value and copied guesses), `fields.py`,
  `reply.py`, `request.py`, `cache.py` (static KV caches for the compiled passes), `models.py` (the three releases, pinned).
- `expand_extract/data/`: downloads, dataset converters, the synthetic generator, the build.
- `expand_extract/train/`: the training steps.
- `weights/{small,medium,large}/`: LoRA adapter and heads (git LFS), model card, the tokenizer each model was trained with.
- `vendor/turion-extract/`: Turion Extract's inference package (prompt layout, heads, their decoding and loss), unmodified.
- `tests/`: `uv run pytest tests --ignore tests/gpu` needs no GPU; `tests/gpu` runs on the CPU too, but needs the large
  model's base checkpoint in the Hugging Face cache for its config (`uv run pytest tests`).

## Checks

- **Same answers as the models were measured with.** This package was cut down from the decoder the models were
  benchmarked and deployed with. On our development set (1,734 requests in the benchmark's format from the same sources
  but CORD, none of them in the benchmark or in the training data), on one H100, the original decoder and this package
  write the same tokens for every field of every request (medium: all 1,734; small and large: the first 300 each).
  Development index against the benchmarked runs (A100s, written without drafts), with paired bootstrap 95% intervals;
  the differences are bf16 near-ties:

  | Model | This package | Benchmarked | Difference |
  | --- | --- | --- | --- |
  | `small` | 81.66 | 81.67 | −0.01 [−0.14, +0.13] |
  | `medium` | 85.24 | 85.21 | +0.03 [−0.11, +0.16] |
  | `large` | 88.74 | 88.65 | +0.09 [−0.04, +0.22] |

- **Training data.** The build reproduces the original build byte for byte, and the synthetic generator's 15,000
  documents (seed 0) are byte for byte those the released models were trained on.
- **Training.** `scripts/train.sh small <dir> smoke` runs every step on a few hundred rows (the heads-only step's check:
  0 of 410 LoRA tensors changed), and the model it writes loads and decodes with this package.

## License and credits

- Code and weights: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
- Base models: [Gemma 4](https://huggingface.co/google/gemma-4-12B-it) by Google, Apache-2.0.
- Extraction heads and prompt layout: Turion Extract alpha by Turion AI, Apache-2.0, included unmodified in
  `vendor/turion-extract`.
- Dataset converters: a rewrite of the suite builders of the Extract Index kit (MIT).
- Benchmark: Extract Index by Turion AI.
- Training data: the datasets above, under their own licenses; downloaded by the pipeline, not redistributed.
