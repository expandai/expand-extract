"""A released model on one GPU: the base Gemma 4 with our LoRA merged in, the heads, and the passes the decoder runs.

One model does both jobs. The prompt is the heads' layout of the request (turion_extract.layout.Layout: the field list, the
document, then one query line per field). One pass over the prompt (all of it but its last token) fills the KV cache, and
the heads read that pass's hidden states and draft every field (heads_pass). The writer then continues from the same cache
(decode.py): the prompt's last token is fed with the first pass of the fields.

Passes: the prompt pass is compiled once with a dynamic length (torch.compile, default mode); every later pass goes through
the call generate() compiles for a static cache (mode reduce-overhead, CUDA graphs), on the static caches of cache.py.
"""
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from expand_extract.cache import HEADROOM, TIERS, FullStaticCache, TieredCache, bucket, share_storage
from expand_extract.models import ModelSpec

log = logging.getLogger(__name__)
END_OF_TURN = '<turn|>'  # the token Gemma 4 ends its replies with


def attention(snapshot: Path) -> str | dict:
    """transformers' attn_implementation for a base with its text layers on sdpa: 'sdpa' for the whole model, except that
    Gemma 4 E2B/E4B carry an audio tower, which has no sdpa path and gets eager attention (it never runs: requests are text)."""
    config = json.loads((snapshot / 'config.json').read_text())
    if 'audio_config' not in config:
        return 'sdpa'
    return {'': 'sdpa', **{key: 'sdpa' for key in ('text_config', 'vision_config') if key in config}, 'audio_config': 'eager'}


def merged_model(spec: ModelSpec, snapshot: Path, weights: Path):
    """The base in bf16 on GPU 0 with the LoRA adapter of `weights` merged in, in eval mode, use_cache off by default
    (every call below asks for the cache)."""
    from peft import PeftModel

    if spec.text_only:
        from turion_extract.model import load_model

        lm = load_model(str(snapshot), device='cuda')  # sets use_cache off
        lm = PeftModel.from_pretrained(lm, str(weights)).merge_and_unload()
        lm.eval()
        return lm
    from transformers import AutoModelForImageTextToText

    lm = AutoModelForImageTextToText.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation=attention(snapshot), device_map={'': 0})
    lm = PeftModel.from_pretrained(lm, str(weights)).merge_and_unload().eval()
    lm.config.use_cache = False
    return lm


def load_heads(weights: Path, device):
    """The extraction heads (float32) and the model card they were saved with."""
    from safetensors.torch import load_file
    from turion_extract.model import ExtractHeads

    card = json.loads((weights / 'turion_extract.json').read_text())
    heads = ExtractHeads(**card['heads'])
    heads.load_state_dict(load_file(str(weights / 'heads.safetensors')))
    return heads.to(device).eval(), card


def greedy_settings(lm) -> tuple[set[int], list[int], int, int]:
    """(stop tokens, suppressed tokens, pad token, bos token) of greedy decoding, from the model's generation config."""
    generation = lm.generation_config
    suppress = list(generation.suppress_tokens or [])  # None in Gemma 4 E2B/E4B's config: nothing suppressed
    return set(generation.eos_token_id), suppress, generation.pad_token_id, generation.bos_token_id


class Clock:
    """Wall time of named phases of one request, with the GPU synchronised at every boundary."""

    def __init__(self):
        torch.cuda.synchronize()
        self.last, self.phases = time.perf_counter(), {}

    def lap(self, name: str):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.phases[name] = self.phases.get(name, 0.0) + now - self.last
        self.last = now


@dataclass
class Drafted:
    """A request after the prompt pass: its prompt tokens, the cache that holds all of them but the last, the heads' answers."""
    prompt: list[int]
    cache: TieredCache
    answers: dict


class Loaded:
    """The merged model with its heads, tokenizer, layout and static caches, every pass shape compiled (build)."""

    def __init__(self, lm, tok, layout, heads, heads_decode, cache_len: int):
        self.lm, self.tok, self.layout, self.heads, self.heads_decode = lm, tok, layout, heads, heads_decode
        self.stop, self.suppress, self.pad, self.bos = greedy_settings(lm)
        self.end_of_turn = tok.convert_tokens_to_ids(END_OF_TURN)
        assert self.end_of_turn in self.stop, (self.end_of_turn, self.stop)
        sizes = [slots for slots in TIERS if slots <= cache_len]
        assert sizes and sizes[-1] == cache_len, f'cache_len must be one of {TIERS}'
        self.cache = TieredCache([FullStaticCache(lm.config, slots) for slots in sizes])
        self.compiled = lm.get_compiled_call(None)  # the call generate() makes for every token after the prompt
        self.prompt_compiled = torch.compile(lm.model)  # default mode: no CUDA graphs; the length is marked dynamic per call
        self.headroom = HEADROOM

    def new_cache(self) -> TieredCache:
        self.cache.empty()
        return self.cache

    def prompt_ids(self, request: dict) -> list[int]:
        return self.layout.encode(request).input_ids

    def eager_prompt_pass(self, static: FullStaticCache, ids: list[int]) -> torch.Tensor:
        """The last hidden states of `ids`, read into an empty static cache by the model without its LM head, uncompiled."""
        hidden = self.lm.model(input_ids=torch.tensor([ids], device='cuda'), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device='cuda'),
                               cache=static, use_cache=True).last_hidden_state[0]
        assert static.get_seq_length() == len(ids), static.get_seq_length()
        return hidden

    def prompt_pass(self, cache: TieredCache, ids: list[int]) -> torch.Tensor:
        """The last hidden states of `ids`, read into the request's empty cache by the compiled prompt pass."""
        static = cache.room(len(ids) + self.headroom)
        x, mask = torch.tensor([ids], device='cuda'), torch.ones(1, len(ids), dtype=torch.long, device='cuda')
        torch._dynamo.mark_dynamic(x, 1)  # one graph for every prompt length (the head sizes stay static)
        torch._dynamo.mark_dynamic(mask, 1)
        hidden = self.prompt_compiled(input_ids=x, attention_mask=mask, cache=static, use_cache=True).last_hidden_state[0]
        assert static.get_seq_length() == len(ids), static.get_seq_length()
        static.wrote(len(ids))
        return hidden

    def heads_pass(self, request: dict, clock: Clock) -> Drafted:
        """The prompt pass over all of the prompt but its last token, and the heads' answers from its hidden states (the
        heads read nothing at the last token, which the writer's first pass feeds)."""
        enc = self.layout.encode(request)
        ids = enc.input_ids
        assert max(enc.query_pos) < len(ids) - 1
        clock.lap('prepare')
        cache = self.new_cache()
        with torch.inference_mode():
            answers = self.heads_decode(self.heads(self.prompt_pass(cache, ids[:-1]), enc), enc, request)
        clock.lap('heads')
        return Drafted(ids, cache, answers)

    def check_logits(self, cache: TieredCache, ids: list[int], keep: int) -> torch.Tensor:
        """Feed `ids` after what the cache holds; the float32 logits of the last `keep` of them, suppressed tokens at -inf."""
        own = len(ids)
        assert 0 < keep <= own, (keep, own)
        fed = bucket(own) or own
        static = cache.room(fed)
        x = torch.tensor([ids + [self.pad] * (fed - own)], device='cuda')
        mask = torch.ones(1, static.tokens + fed, dtype=torch.long, device='cuda')
        if bucket(own) is None:
            rows = self.lm(input_ids=x, attention_mask=mask, cache=static, use_cache=True, logits_to_keep=keep).logits[0]
        else:
            inputs = self.lm.prepare_inputs_for_generation(x, cache=static, attention_mask=mask, use_cache=True, logits_to_keep=fed)
            rows = self.compiled(**inputs, return_dict=True).logits[0, own - keep:own]
        static.wrote(fed)
        static.crop(own - fed)  # the padding's slots
        logits = rows.to(torch.float32, copy=True)  # a compiled call's output is overwritten by the next call
        assert logits.shape[0] == keep, logits.shape
        logits[:, self.suppress] = float('-inf')
        return logits

    def warm(self):
        """Allocate the largest cache by writing it once and make the smaller ones its views; then compile the prompt pass
        on two lengths and two cache sizes."""
        dummy = [self.bos] + [self.pad] * 15
        with torch.inference_mode():
            big = self.cache.tiers[-1]
            big.empty()
            self.eager_prompt_pass(big, dummy)
            big.wrote(len(dummy))
            big.empty()
            share_storage(self.cache.tiers)
            for length in (40, 300):
                for at in (0, len(self.cache.tiers) - 1):
                    cache = self.new_cache()
                    cache.at = at
                    cache.now.empty()
                    self.prompt_pass(cache, dummy * (length // len(dummy)))
                    cache.now.empty()


def build(spec: ModelSpec, snapshot: Path, weights: Path, cache_len: int) -> Loaded:
    """The merged model with its heads, caches up to `cache_len` slots, the prompt pass compiled."""
    from turion_extract.layout import Layout
    from turion_extract.model import decode, load_tokenizer

    started = time.perf_counter()
    lm = merged_model(spec, snapshot, weights)
    heads, card = load_heads(weights, next(lm.parameters()).device)
    assert card['base_model'] == spec.base, (card['base_model'], spec.base)
    tok = load_tokenizer(str(weights))  # the tokenizer the model was trained with (Gemma 4 12B's differs from the hub's current one)
    loaded = Loaded(lm, tok, Layout(tok, max_len=card['max_len']), heads, decode, cache_len)
    log.info('loaded %s in %.0f s', spec.name, time.perf_counter() - started)
    started = time.perf_counter()
    loaded.warm()
    log.info('prompt pass compiled in %.0f s: caches of %s slots', time.perf_counter() - started, [t.slots for t in loaded.cache.tiers])
    return loaded


def check_shared_pass(loaded: Loaded, request: dict) -> dict:
    """The model's scores for the first answer token, computed on the heads' cached pass plus the last prompt token, against
    one plain pass of the whole model over the prompt: the same greedy token, and how far apart the scores are."""
    drafted = loaded.heads_pass(request, Clock())
    with torch.inference_mode():
        shared = loaded.check_logits(drafted.cache, drafted.prompt[-1:], 1)[0]
        whole = loaded.check_logits(loaded.new_cache(), drafted.prompt, 1)[0]
    finite = torch.isfinite(whole)
    gap = (shared - whole)[finite].abs().max().item()
    assert shared.argmax() == whole.argmax(), (shared.argmax().item(), whole.argmax().item(), gap)
    return {'max_logit_difference': gap, 'first_token': loaded.tok.decode([whole.argmax().item()]), 'prompt_tokens': len(drafted.prompt)}
