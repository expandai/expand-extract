"""Decoding a request with its fields in parallel: one pass over the shared prompt (the heads draft every field from it),
then every pass advances every unfinished field.

Each field is decoded by field_decode.steps on the one-field request, its key given and the heads' answer as its draft. The
fields' tokens of a pass go into the request's one KV cache one after the other, with masks and positions that let a token
see the prompt and its own field only (Branches). Candidate tokens the model did not take are removed before the next pass
by moving the kept tokens of the last pass together. Passes are padded to cache.BUCKETS and run through the compiled call,
recorded whole as one CUDA graph per cache size and pass length (pass_graph.py).
The answers are token for token those of plain greedy decoding of each field after the prompt, up to bf16 near-ties.
"""
import logging
import time
from dataclasses import dataclass

import torch

from expand_extruct import writer_attention
from expand_extruct.cache import BUCKETS, FullStaticCache, bucket
from expand_extruct.field_decode import drive, field_loops
from expand_extruct.fields import PAD, PROMPT, read_value
from expand_extruct.model import Clock, Loaded

log = logging.getLogger(__name__)


@dataclass
class Pass:
    """One pass as Branches.begin lays it out: written into `static` from slot `start`, its `own` tokens padded to `fed` (a
    compiled length, or its own length past the largest). `rows` holds per token (padding included) its id, position,
    owner and slot: the pass's inputs on the GPU (Branches.forward)."""
    static: FullStaticCache
    start: int
    own: int
    fed: int
    rows: list[list[int]]


def to_device(values: list, device: torch.device) -> torch.Tensor:
    """Ints (or lists of ints) as a long tensor on `device`, without waiting for the GPU (pinned memory, copied
    asynchronously; torch keeps the pinned block until the copy is done)."""
    host = torch.tensor(values, dtype=torch.long)
    return host.pin_memory().to(device, non_blocking=True) if device.type == 'cuda' else host.to(device)


class Branches:
    """A request's KV cache with a branch per field after the shared prompt."""

    def __init__(self, loaded: Loaded):
        self.loaded, self.device = loaded, loaded.lm.device
        self.window = loaded.lm.config.get_text_config().sliding_window
        slots = loaded.cache.tiers[-1].slots
        self.owner = torch.full((slots,), PAD, dtype=torch.long, device=self.device)  # who owns each slot of the cache
        self.pos = torch.zeros(slots, dtype=torch.long, device=self.device)  # and at which position its token stands
        suppress = list(loaded.suppress)
        self.suppress = torch.tensor(suppress, dtype=torch.long, device=self.device) if suppress else None
        self.graphs = {}  # (cache slots, pass length) -> pass_graph.Recorded pass, recorded by warm (on CUDA)
        self.compactions = {}  # (cache slots, length of the pass before) -> pass_graph.Recorded compaction
        writer_attention.install()

    def open(self, cache, prompt: list[int]):
        """Start a request whose cache holds its prompt but for the last token, which the first pass feeds before the fields."""
        self.cache, self.prompt_tokens = cache, len(prompt)
        held = len(prompt) - 1
        assert cache.get_seq_length() == held
        self.owner[:held], self.pos[:held] = PROMPT, torch.arange(held, device=self.device)
        self.shared = [prompt[-1]]  # prompt tokens not fed yet
        self.lengths = {}  # per field, the tokens of its continuation in the cache
        self.last = (held, [], 0)  # the last pass: its first slot, per segment (field, slots it wrote), its padded length

    def remove(self, drops: dict[int, int]):
        """Take candidate tokens of the last pass out of the cache: per field, the last `drops[field]` it fed."""
        start, segments, fed = self.last
        kept = [slot for field, slots in segments for slot in slots[:len(slots) - drops.get(field, 0)]]  # a field not in drops keeps all
        end = self.cache.get_seq_length()
        if len(kept) < end - start:
            static = self.cache.now
            graph = self.compactions.get((static.slots, fed))
            if graph is not None:  # the last pass's padded length: slots past the kept ones copy themselves
                graph.run([kept + list(range(start + len(kept), start + fed)), list(range(start, start + fed))])
            else:
                with torch.inference_mode():
                    self.compact(static, to_device([kept, list(range(start, start + len(kept)))], self.device))
            static.crop(start + len(kept) - end)
        for field, n in drops.items():
            self.lengths[field] -= n

    def compact(self, static, moves: torch.Tensor):
        """moves [2, n] on the device: slot moves[0][i] of every key/value layer, the owner and the position tables goes to
        slot moves[1][i] (the sources are read before any is written)."""
        src, dest = moves[0].clone(), moves[1].clone()
        for layer in static.kv_layers:  # not the layers that share another's keys and values
            layer.keys.index_copy_(2, dest, layer.keys.index_select(2, src))
            layer.values.index_copy_(2, dest, layer.values.index_select(2, src))
        self.owner.index_copy_(0, dest, self.owner.index_select(0, src))
        self.pos.index_copy_(0, dest, self.pos.index_select(0, src))

    def begin(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> Pass:
        """A pass laid out: after `drops` are removed, the prompt tokens not fed yet and then every field in `feeds` feed
        their tokens, into the cache size that holds them."""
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
        start, pad = static.tokens, fed - own
        rows = [tokens + [self.loaded.pad] * pad, positions + [0] * pad, owners + [PAD] * pad, list(range(start, start + fed))]
        return Pass(static, start, own, fed, rows)

    def end(self, p: Pass, feeds: dict[int, list[int]]) -> dict[int, tuple[int, int]]:
        """After the pass ran: the cache keeps its own tokens, not the padding's (their owner is PAD); per field the rows
        that are its tokens'."""
        p.static.wrote(p.fed)
        p.static.crop(p.own - p.fed)
        rows, at, segments = {}, len(self.shared), [(PROMPT, list(range(p.start, p.start + len(self.shared))))]
        for field, ids in feeds.items():
            rows[field] = (at, at + len(ids))
            segments.append((field, list(range(p.start + at, p.start + at + len(ids)))))
            self.lengths[field] = self.lengths.get(field, 0) + len(ids)
            at += len(ids)
        self.shared, self.last = [], (p.start, segments, p.fed)
        return rows

    def forward(self, static, inputs: torch.Tensor, call) -> torch.Tensor:
        """The pass on the GPU from its rows ([4, fed] on the device: Pass.rows): the owner and position tables written for
        its slots, its masks built, the model's call; the float32 logits after every row, suppressed tokens at -inf. Runs
        uncaptured (Branches.eager) or recorded whole (pass_graph.Recorded)."""
        ids, q_pos, q_owner, q_slot = (row.clone() for row in inputs)  # each its own contiguous tensor
        slots = static.slots
        self.owner.index_copy_(0, q_slot, q_owner)
        self.pos.index_copy_(0, q_slot, q_pos)
        slot, q_slot = torch.arange(slots, device=self.device)[None, :], q_slot[:, None]
        key_owner = self.owner[None, :slots]
        full = ((slot <= q_slot) & ((key_owner == PROMPT) | (key_owner == q_owner[:, None]))) | (slot == q_slot)
        sliding = full & (self.pos[None, :slots] > q_pos[:, None] - self.window)
        inputs = {'input_ids': ids[None], 'position_ids': q_pos[None],
                  'attention_mask': {'full_attention': full[None, None], 'sliding_attention': sliding[None, None]},
                  'cache': static, 'use_cache': True, 'logits_to_keep': ids.shape[0], 'writer_pass': True}  # writer_attention.py
        logits = call(**inputs, return_dict=True).logits[0].to(torch.float32, copy=True)
        if self.suppress is not None:  # index_fill_: a graph cannot record the host-to-device copy of an assigned scalar
            logits.index_fill_(1, self.suppress, float('-inf'))
        return logits

    def eager(self, p: Pass) -> torch.Tensor:
        """The pass run without a graph: the compiled call if it has a compiled length, else the plain model; the float32
        logits of its own rows."""
        call = self.loaded.compiled if bucket(p.own) is not None else self.loaded.lm
        return self.forward(p.static, to_device(p.rows, self.device), call)[:p.own]

    def scores(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> tuple[torch.Tensor, dict[int, tuple[int, int]]]:
        """One pass without a graph (begin): the float32 logits after each token fed ([tokens, vocabulary], suppressed
        tokens at -inf) and per field the rows that are its tokens'."""
        p = self.begin(drops, feeds)
        logits = self.eager(p)
        return logits, self.end(p, feeds)

    def advance(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> dict[int, list[int]]:
        """One pass (begin): per field the model's greedy choice after each token it fed; through the pass's graph when
        warm captured one."""
        p = self.begin(drops, feeds)
        graph = self.graphs.get((p.static.slots, p.fed)) if bucket(p.own) is not None else None
        choices = graph.run(p.rows).tolist()[:p.own] if graph is not None else self.eager(p).argmax(-1).tolist()
        rows = self.end(p, feeds)
        return {field: choices[a:b] for field, (a, b) in rows.items()}

    def warm(self):
        """Compile every pass length on every cache size before the first request (a pass of a new shape compiles), and on
        CUDA record each one's graph and the graph of the compaction that may follow it: a pass graph's choices must be
        those of the same pass run without it."""
        from expand_extruct.pass_graph import Recorded

        loaded = self.loaded
        prompt = [loaded.bos] + [loaded.pad] * 16
        pool = torch.cuda.graph_pool_handle() if self.device.type == 'cuda' else None
        with torch.inference_mode():
            for tier in range(len(loaded.cache.tiers)):
                cache = loaded.new_cache()
                cache.at = tier
                cache.now.empty()
                loaded.eager_prompt_pass(cache.now, prompt[:-1])
                cache.now.wrote(len(prompt) - 1)
                for b in BUCKETS:
                    feeds = {0: prompt[1:2] * (b - 1)} if b > 1 else {}  # the prompt's last token and b - 1 of a field's
                    seconds, choices = [], []
                    for run in range(3 if pool is None else 2):  # without a graph (compiles), then through the graph
                        if run == 1 and pool is not None:
                            static = cache.now
                            self.graphs[(static.slots, b)] = Recorded(lambda x, s=static: self.forward(s, x, loaded.compiled).argmax(-1), 4, b, self.device, pool)
                            self.compactions[(static.slots, b)] = Recorded(lambda x, s=static: self.compact(s, x), 2, b, self.device, pool)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        self.open(cache, prompt)
                        choices.append(self.advance({}, feeds))
                        seconds.append(time.perf_counter() - start)
                        cache.crop(len(prompt) - 1 - cache.get_seq_length())
                    assert cache.at == tier, (cache.at, tier)
                    assert all(c == choices[0] for c in choices), (cache.now.slots, b, choices)
                    log.info('compiled for %d slots, %d tokens: %s', cache.now.slots, b, ', '.join(f'{s:.3f} s' for s in seconds))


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


def decode(loaded: Loaded, branches: Branches, request: dict, enc, clock: Clock, max_new: int) -> dict:
    """One request (`enc`: the layout's encoding of it; `clock` started before it was encoded): the heads' drafts from the
    prompt pass, then every field written in parallel (record's result)."""
    drafted = loaded.heads_pass(request, enc, clock)
    replies = field_loops(loaded, request, drafted.answers, max_new)
    with torch.inference_mode():
        branches.open(drafted.cache, drafted.prompt)
        done, widths = drive(branches, replies)
    clock.lap('passes')
    return record(loaded, request, len(drafted.prompt), done, drafted.answers, widths, clock.phases)
