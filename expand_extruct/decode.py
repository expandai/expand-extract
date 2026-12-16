"""Decoding a request with its fields in parallel: one pass over the shared prompt (the heads draft every field from it),
then every pass advances every unfinished field.

Each field is decoded by field_decode.steps on the one-field request, its key given and the heads' answer as its draft. The
fields' tokens of a pass go into the request's one KV cache one after the other, with masks and positions that let a token
see the prompt and its own field only (Branches). Candidate tokens the model did not take are removed before the next pass
by moving the kept tokens of the last pass together. Passes are padded to cache.BUCKETS and run through the compiled call.
The answers are token for token those of plain greedy decoding of each field after the prompt, up to bf16 near-ties.
"""
import logging
import time

import torch

from expand_extruct.cache import BUCKETS, bucket
from expand_extruct.field_decode import drive, field_loops
from expand_extruct.fields import PAD, PROMPT, read_value
from expand_extruct.model import Clock, Loaded

log = logging.getLogger(__name__)


class Branches:
    """A request's KV cache with a branch per field after the shared prompt."""

    def __init__(self, loaded: Loaded):
        self.loaded, self.device = loaded, loaded.lm.device
        self.window = loaded.lm.config.get_text_config().sliding_window
        slots = loaded.cache.tiers[-1].slots
        self.owner = torch.full((slots,), PAD, dtype=torch.long, device=self.device)  # who owns each slot of the cache
        self.pos = torch.zeros(slots, dtype=torch.long, device=self.device)  # and at which position its token stands

    def open(self, cache, prompt: list[int]):
        """Start a request whose cache holds its prompt but for the last token, which the first pass feeds before the fields."""
        self.cache, self.prompt_tokens = cache, len(prompt)
        held = len(prompt) - 1
        assert cache.get_seq_length() == held
        self.owner[:held], self.pos[:held] = PROMPT, torch.arange(held, device=self.device)
        self.shared = [prompt[-1]]  # prompt tokens not fed yet
        self.lengths = {}  # per field, the tokens of its continuation in the cache
        self.last = (held, [])  # the last pass: its first slot, and per segment (field, slots it wrote)

    def remove(self, drops: dict[int, int]):
        """Take candidate tokens of the last pass out of the cache: per field, the last `drops[field]` it fed."""
        start, segments = self.last
        kept = [slot for field, slots in segments for slot in slots[:len(slots) - drops.get(field, 0)]]  # a field not in drops keeps all
        end = self.cache.get_seq_length()
        if len(kept) < end - start:
            static = self.cache.now
            index = torch.tensor(kept, dtype=torch.long, device=self.device)
            with torch.inference_mode():
                for layer in static.kv_layers:  # not the layers that share another's keys and values
                    layer.keys[:, :, start:start + len(kept)] = layer.keys[:, :, index]
                    layer.values[:, :, start:start + len(kept)] = layer.values[:, :, index]
                self.owner[start:start + len(kept)], self.pos[start:start + len(kept)] = self.owner[index], self.pos[index]
            static.crop(start + len(kept) - end)
        for field, n in drops.items():
            self.lengths[field] -= n

    def scores(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> tuple[torch.Tensor, dict[int, tuple[int, int]]]:
        """One pass: after `drops` are removed, the prompt tokens not fed yet and then every field in `feeds` feed their
        tokens. Returns the float32 logits after each token fed ([tokens, vocabulary], suppressed tokens at -inf) and per
        field the rows that are its tokens'."""
        self.remove(drops)
        owners = [PROMPT] * len(self.shared) + [field for field, ids in feeds.items() for _ in ids]
        positions = list(range(self.prompt_tokens - len(self.shared), self.prompt_tokens))
        for field, ids in feeds.items():
            at = self.prompt_tokens + self.lengths.get(field, 0)  # a field's first pass: nothing of it in the cache yet
            positions += range(at, at + len(ids))
        tokens = self.shared + [t for ids in feeds.values() for t in ids]
        own = len(tokens)
        fed = bucket(own) or own
        static = self.cache.room(fed)
        start = static.tokens
        logits = self.call_model(static, start, own, fed, tokens, owners, positions)
        static.wrote(fed)
        static.crop(own - fed)  # the padding's slots
        self.owner[start + own:start + fed] = PAD
        rows, at, segments = {}, len(self.shared), [(PROMPT, list(range(start, start + len(self.shared))))]
        for field, ids in feeds.items():
            rows[field] = (at, at + len(ids))
            segments.append((field, list(range(start + at, start + at + len(ids)))))
            self.lengths[field] = self.lengths.get(field, 0) + len(ids)
            at += len(ids)
        self.shared, self.last = [], (start, segments)
        return logits, rows

    def call_model(self, static, start: int, own: int, fed: int, tokens: list[int], owners: list[int], positions: list[int]) -> torch.Tensor:
        """The model's pass over `tokens` (padded to `fed`) written from slot `start` of `static`: the owner and position
        tables written for its slots, its masks built, the compiled call if it has a bucket; the float32 logits of its own
        tokens, suppressed tokens at -inf."""
        slots, pad = static.slots, self.loaded.pad
        q_owner = torch.tensor(owners + [PAD] * (fed - own), device=self.device)
        q_pos = torch.tensor(positions + [0] * (fed - own), device=self.device)
        self.owner[start:start + fed], self.pos[start:start + fed] = q_owner, q_pos
        slot, q_slot = torch.arange(slots, device=self.device)[None, :], (start + torch.arange(fed, device=self.device))[:, None]
        key_owner = self.owner[None, :slots]
        full = ((slot <= q_slot) & ((key_owner == PROMPT) | (key_owner == q_owner[:, None]))) | (slot == q_slot)
        sliding = full & (self.pos[None, :slots] > q_pos[:, None] - self.window)
        inputs = {'input_ids': torch.tensor([tokens + [pad] * (fed - own)], device=self.device), 'position_ids': q_pos[None],
                  'attention_mask': {'full_attention': full[None, None], 'sliding_attention': sliding[None, None]},
                  'cache': static, 'use_cache': True, 'logits_to_keep': fed}
        call = self.loaded.compiled if bucket(own) is not None else self.loaded.lm
        logits = call(**inputs, return_dict=True).logits[0, :own].to(torch.float32, copy=True)
        logits[:, self.loaded.suppress] = float('-inf')
        return logits

    def advance(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> dict[int, list[int]]:
        """One pass (scores): per field the model's greedy choice after each token it fed."""
        logits, rows = self.scores(drops, feeds)
        choices = logits.argmax(-1).tolist()
        return {field: choices[a:b] for field, (a, b) in rows.items()}

    def warm(self):
        """Compile every pass length on every cache size before the first request (a pass of a new shape compiles or
        records its CUDA graph)."""
        loaded = self.loaded
        prompt = [loaded.bos] + [loaded.pad] * 16
        with torch.inference_mode():
            for tier in range(len(loaded.cache.tiers)):
                cache = loaded.new_cache()
                cache.at = tier
                cache.now.empty()
                loaded.eager_prompt_pass(cache.now, prompt[:-1])
                cache.now.wrote(len(prompt) - 1)
                for b in BUCKETS:
                    seconds = []
                    for _ in range(3):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        self.open(cache, prompt)
                        self.advance({}, {0: prompt[1:2] * (b - 1)} if b > 1 else {})  # the prompt's last token and b - 1 of a field's
                        seconds.append(time.perf_counter() - start)
                        cache.crop(len(prompt) - 1 - cache.get_seq_length())
                    assert cache.at == tier, (cache.at, tier)
                    log.info('compiled for %d slots, %d tokens: %.2f s, %.3f s, %.3f s', cache.now.slots, b, *seconds)


def record(loaded: Loaded, request: dict, prompt_tokens: int, done: dict[int, dict], drafts: dict, widths: list[int], seconds: dict) -> dict:
    """One request's result from its fields' continuations: `answers` holds every field whose continuation holds a whole
    value, `missing` the others; `out_ids` every field's tokens in the request's field order; `drafts` the heads' answers."""
    names, tok = list(request['fields']), loaded.tok
    answers, missing, detail = {}, [], {}
    for index, name in enumerate(names):
        text = tok.decode(done[index]['reply'], skip_special_tokens=False)
        readable, value = read_value(name, request['fields'][name], text)
        detail[name] = {'raw': text, 'ended': done[index]['done'], 'readable': readable,
                        **{k: v for k, v in done[index].items() if k not in ('reply', 'done', 'checks')}}
        if readable:
            answers[name] = {'value': value}
        else:
            missing.append(name)
    return {'answers': answers, 'missing': missing, 'prompt_tokens': prompt_tokens, 'output_tokens': sum(len(d['reply']) for d in done.values()),
            'out_ids': [done[i]['reply'] for i in range(len(names))], 'hit_limit': any(not d['done'] for d in done.values()),
            'passes': 1 + len(widths), 'widths': widths, 'seconds': seconds, 'fields': detail, 'drafts': drafts}


def decode(loaded: Loaded, branches: Branches, request: dict, max_new: int) -> dict:
    """One request: the heads' drafts from the prompt pass, then every field written in parallel (record's result)."""
    clock = Clock()
    drafted = loaded.heads_pass(request, clock)
    replies = field_loops(loaded, request, drafted.answers, max_new)
    with torch.inference_mode():
        branches.open(drafted.cache, drafted.prompt)
        done, widths = drive(branches, replies)
    clock.lap('passes')
    return record(loaded, request, len(drafted.prompt), done, drafted.answers, widths, clock.phases)
