"""Step 3 of the recipe: the joint model's own greedy answers on the training and validation rows (the targets of step 5).

Plain greedy decoding of every field with its key given, many requests at a time. A batch is one forward pass over the
requests' prompts and keys (each key seeing the prompt and itself, as in training), then one pass per token: every
unfinished field of every request feeds its last token, with masks and positions over a cache that keeps every token. A
field stops when its value is over by the reply's grammar (fields.value_over) or the model ends its turn. Fields still
open after a stage's steps are continued in a later stage with what they wrote so far given.

Output: <out>/results.jsonl, one record per request ({id, answers, missing, hit_limit, status, extra}), appended as requests
finish; a rerun leaves out the ids the file holds.

Usage (one GPU per process; split the rows with --shard/--shards over several GPUs):
  python -m expand_extruct.train.label --rows <data>/train.jsonl.gz --model_dir <runs>/joint/final --base medium \
      --out <runs>/labels/train-0 --shard 0 --shards 2
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from jsonargparse import CLI

from expand_extruct.data.rows import read_rows
from expand_extruct.fields import PAD, PROMPT, key_text, read_value, value_over
from expand_extruct.grammar import Scanner
from expand_extruct.models import MODELS, ModelName

STAGES = (64, 256, 704)  # steps of each stage; a field may write their sum, 1,024 tokens


@dataclass
class Field:
    """One field of a request in a batch: `given` (its key, and what earlier stages wrote), `out` (this stage's tokens)."""
    name: str
    given: list[int]
    out: list[int] = field(default_factory=list)
    done: bool = False


@dataclass
class Request:
    id: str
    prompt: list[int]
    fields: list[Field]


def step_masks(owner: torch.Tensor, pos: torch.Tensor, new: int, window: int) -> dict[str, torch.Tensor]:
    """Masks for the last `new` tokens of every row against everything in the cache and themselves: owner, pos [batch,
    slots] (PROMPT, a field's index, or PAD). A token sees the prompt and its own field's earlier tokens, and itself."""
    slots = owner.shape[1]
    index = torch.arange(slots, device=owner.device)
    q = index[slots - new:]
    key, query = owner[:, None, :], owner[:, slots - new:, None]
    full = (index[None, None, :] <= q[None, :, None]) & ((key == PROMPT) | (key == query)) & (key != PAD)
    full = full | (index[None, None, :] == q[None, :, None])
    sliding = full & (pos[:, None, :] > pos[:, slots - new:, None] - window)
    return {'full_attention': full[:, None], 'sliding_attention': sliding[:, None]}


def decode_batch(model, head, requests: list[Request], pad_id: int, suppress: list[int], window: int, steps: int, over, ended: set[int]):
    """Greedy tokens for every field of every request of a batch, up to `steps` each: fills field.out and field.done.
    model: the decoder (ids, masks, positions, cache -> last hidden states); head: hidden states -> scores over the
    vocabulary; over(field) -> whether the field's value is over after its last token; ended: tokens that end a turn."""
    from transformers import DynamicCache

    device = next(model.parameters()).device
    width = max(len(r.fields) for r in requests)
    rows = []
    for r in requests:
        ids, owner, pos, last = list(r.prompt), [PROMPT] * len(r.prompt), list(range(len(r.prompt))), []
        for f, fld in enumerate(r.fields):
            ids += fld.given
            owner += [f] * len(fld.given)
            pos += range(len(r.prompt), len(r.prompt) + len(fld.given))
            last.append(len(ids) - 1)
        rows.append((ids, owner, pos, last))
    length = max(len(ids) for ids, _, _, _ in rows)

    def padded(k: int, fill: int) -> torch.Tensor:
        return torch.tensor([row[k] + [fill] * (length - len(row[k])) for row in rows], device=device)
    owner, pos, cache = padded(1, PAD), padded(2, 0), DynamicCache()  # built without the config: every layer keeps every token
    hidden = model(input_ids=padded(0, pad_id), attention_mask=step_masks(owner, pos, length, window), position_ids=pos, cache=cache, use_cache=True).last_hidden_state
    at = [(b, f) for b, r in enumerate(requests) for f in range(len(r.fields))]
    states = hidden[[b for b, _ in at], [rows[b][3][f] for b, f in at]]
    for step in range(steps):
        scores = head(states).float()
        scores[:, suppress] = float('-inf')
        for (b, f), token in zip(at, scores.argmax(-1).tolist(), strict=True):
            fld = requests[b].fields[f]
            if token in ended:
                fld.done = True
            else:
                fld.out.append(token)
                fld.done = over(fld)
        at = [(b, f) for b, f in at if not requests[b].fields[f].done]
        if not at or step == steps - 1:
            break
        tokens = torch.full((len(requests), width), pad_id, device=device)
        own = torch.full((len(requests), width), PAD, device=device)
        place = torch.zeros((len(requests), width), dtype=torch.long, device=device)
        for b, f in at:
            fld = requests[b].fields[f]
            tokens[b, f], own[b, f] = fld.out[-1], f
            place[b, f] = len(requests[b].prompt) + len(fld.given) + len(fld.out) - 1
        owner, pos = torch.cat([owner, own], 1), torch.cat([pos, place], 1)
        hidden = model(input_ids=tokens, attention_mask=step_masks(owner, pos, width, window), position_ids=place, cache=cache, use_cache=True).last_hidden_state
        states = hidden[[b for b, _ in at], [f for _, f in at]]


def batches(requests: list[Request], steps: int, budget: int, max_batch: int) -> list[list[Request]]:
    """Requests sorted by prompt length, cut into batches whose cache at the stage's end (rows x slots) fits `budget`."""
    out, current, widest, most = [], [], 0, 0
    for r in sorted(requests, key=lambda r: len(r.prompt)):
        slots = len(r.prompt) + sum(len(f.given) for f in r.fields)
        new_widest, new_most = max(widest, slots), max(most, len(r.fields))
        if current and ((len(current) + 1) * (new_widest + steps * new_most) > budget or len(current) == max_batch):
            out.append(current)
            current, new_widest, new_most = [], slots, len(r.fields)
        current.append(r)
        widest, most = new_widest, new_most
    return out + ([current] if current else [])


def record(request_id: str, fields: dict, keys: list[list[int]], written: dict, tok) -> dict:
    """One request's record from its fields' continuations (a field without a whole value is listed as missing)."""
    answers, missing, tokens, cut = {}, [], 0, False
    for (name, spec), key in zip(fields.items(), keys, strict=True):
        ids, ended = written[name]
        readable, value = read_value(name, spec, tok.decode(ids, skip_special_tokens=False))
        tokens += len(ids) - len(key)
        cut = cut or not ended
        if readable:
            answers[name] = {'value': value}
        else:
            missing.append(name)
    return {'id': request_id, 'raw': json.dumps({name: answer['value'] for name, answer in answers.items()}, ensure_ascii=False), 'output_tokens': tokens,
            'hit_limit': cut, 'status': 'ok', 'repair': None, 'answers': answers, 'missing': missing, 'extra': []}


def main(rows: Path, model_dir: Path, base: ModelName, out: Path, shard: int = 0, shards: int = 1, limit: int | None = None, budget: int = 110_000,
         max_batch: int = 64):
    """
    Args:
        rows: Training or validation rows; the gold is not read.
        model_dir: The joint model (step 2's final/: LoRA, heads, model card, tokenizer).
        base: Its base: small, medium or large.
        out: Output directory; results.jsonl is appended to.
        shard: Which of `shards` equal parts of the rows to label.
        shards: Into how many parts the rows are cut.
        limit: Only the first this many rows of the part.
        budget: Cache slots (rows x tokens) per batch at a stage's end.
        max_batch: Requests per batch at most.
    """
    from turion_extract.layout import Layout
    from turion_extract.model import load_tokenizer

    from expand_extruct.api import base_snapshot
    from expand_extruct.model import greedy_settings, merged_model

    out.mkdir(parents=True, exist_ok=True)
    path = out / 'results.jsonl'
    done = {json.loads(line)['id'] for line in path.open()} if path.exists() else set()
    todo = [row for row in read_rows(rows)[shard::shards][:limit] if row['id'] not in done]
    assert todo, 'nothing left to label'
    spec = MODELS[base]
    card = json.loads((model_dir / 'turion_extract.json').read_text())
    assert card['base_model'] == spec.base, (card['base_model'], spec.base)
    lm = merged_model(spec, base_snapshot(spec), model_dir)  # the writer: the heads are not loaded
    tok = load_tokenizer(str(model_dir))
    layout = Layout(tok, max_len=card['max_len'])
    stop, suppress, pad, _ = greedy_settings(lm)
    window = lm.config.get_text_config().sliding_window
    specs = {row['id']: row['request']['fields'] for row in todo}
    keys = {row['id']: tok([key_text(name) for name in row['request']['fields']], add_special_tokens=False)['input_ids'] for row in todo}
    requests = [Request(row['id'], layout.encode(row['request']).input_ids, [Field(name, list(key)) for name, key in zip(row['request']['fields'], keys[row['id']], strict=True)])
                for row in todo]
    print(f'{len(requests)} requests to label ({len(done)} done before), {sum(len(r.fields) for r in requests)} fields', flush=True)
    key_tokens = {(row['id'], name): len(key) for row in todo for name, key in zip(row['request']['fields'], keys[row['id']], strict=True)}
    seen = {}  # (request id, field) -> (the value's text so far, where it stands in the reply's grammar)

    def over(request_id: str, fld: Field) -> bool:
        """Whether the field's value is over after its last token: the grammar is read as the field writes."""
        start = Scanner.of({fld.name: specs[request_id][fld.name]}).feed(key_text(fld.name))
        text = tok.decode((fld.given + fld.out)[key_tokens[request_id, fld.name]:], skip_special_tokens=False)
        shown, scanner = seen.get((request_id, fld.name), ('', start))  # a field's first token: nothing seen yet
        scanner = scanner.feed(text[len(shown):]) if text.startswith(shown) else start.feed(text)
        seen[request_id, fld.name] = (text, scanner)
        return value_over(scanner)

    written = {r.id: {f.name: None for f in r.fields} for r in requests}  # field -> (tokens, ended) once it is closed
    started, finished = time.time(), 0
    with path.open('a') as f, torch.inference_mode():
        for stage, steps in enumerate(STAGES):
            last = stage == len(STAGES) - 1
            groups = batches(requests, steps, budget, max_batch)
            for i, batch in enumerate(groups):
                request_of = {id(fld): r.id for r in batch for fld in r.fields}
                decode_batch(lm.model, lm.lm_head, batch, pad, suppress, window, steps, lambda fld: over(request_of[id(fld)], fld), stop)
                for r in batch:
                    for fld in r.fields:
                        if fld.done or last:
                            written[r.id][fld.name] = (fld.given + fld.out, fld.done)
                    if all(v is not None for v in written[r.id].values()):
                        f.write(json.dumps(record(r.id, specs[r.id], keys[r.id], written[r.id], tok), ensure_ascii=False) + '\n')
                        finished += 1
                f.flush()
                seconds = time.time() - started
                print(f'stage {stage + 1}: batch {i + 1}/{len(groups)} of {len(batch)}, written {finished}/{len(todo)}, {seconds:.0f}s, '
                      f'{finished / seconds:.1f} requests/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
            requests = [Request(r.id, r.prompt, [Field(fld.name, fld.given + fld.out) for fld in r.fields if not fld.done]) for r in requests if any(not fld.done for fld in r.fields)]
            if not requests:
                break
    assert finished == len(todo), (finished, len(todo))
    print(json.dumps({'requests': len(todo), 'seconds': time.time() - started}), flush=True)


if __name__ == '__main__':
    CLI(main, as_positional=False)
