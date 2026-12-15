"""decode.Branches: the scores of a field's tokens in a parallel pass are those of the field alone after the prompt, across
passes, removed candidates, padding to the compiled lengths and a move to a larger cache."""
from types import SimpleNamespace

import pytest
import torch

from expand_extract.cache import FullStaticCache, TieredCache, share_storage
from expand_extract.decode import Branches
from tests.gpu.conftest import tokens

SUPPRESSED = 5


@pytest.fixture
def loaded(lm, config):
    cache = TieredCache([FullStaticCache(config, slots) for slots in (64, 256)])
    with torch.inference_mode():  # as Loaded.warm leaves them: the largest written once, the others its views
        big = cache.tiers[-1]
        lm.model(input_ids=torch.tensor([[2, 0]]), attention_mask=torch.ones(1, 2, dtype=torch.long), cache=big, use_cache=True)
        big.wrote(2)
        big.empty()
        share_storage(cache.tiers)

    def new_cache():
        cache.empty()
        return cache
    return SimpleNamespace(lm=lm, compiled=lm, pad=0, bos=2, suppress=[SUPPRESSED], cache=cache, new_cache=new_cache)


def alone_scores(lm, prompt: list[int], field: list[int]) -> torch.Tensor:
    """The logits after every token of [prompt + field] run as an ordinary sequence."""
    ids = torch.tensor([prompt + field])
    with torch.inference_mode():
        logits = lm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0].float()
        logits[:, SUPPRESSED] = float('-inf')
    return logits


def prompt_pass(loaded, prompt: list[int]):
    cache = loaded.new_cache()
    with torch.inference_mode():
        static = cache.room(len(prompt) - 1)
        loaded.lm.model(input_ids=torch.tensor([prompt[:-1]]), attention_mask=torch.ones(1, len(prompt) - 1, dtype=torch.long), cache=static, use_cache=True)
        static.wrote(len(prompt) - 1)
    return cache


def test_a_parallel_pass_scores_each_field_as_alone(loaded):
    lm, prompt = loaded.lm, tokens(23, 1)
    a, b, c = tokens(12, 2), tokens(15, 3), tokens(4, 4)
    cache = prompt_pass(loaded, prompt)
    with torch.inference_mode():
        branches = Branches(loaded)
        branches.open(cache, prompt)
        held = {0: [], 1: [], 2: []}  # what each field has in the cache
        script = [({}, {0: a[:6], 1: b[:3], 2: c}),  # every field feeds; field 2 feeds all it has
                  ({0: 2, 1: 0, 2: 4}, {0: a[4:9], 1: b[3:12]}),  # field 0 loses two candidates, field 2 is finished and leaves
                  ({0: 5, 1: 1}, {0: tokens(3, 9), 1: b[11:15]})]  # field 0 loses its whole last feed and goes on otherwise
        for drops, feeds in script:
            for field, n in drops.items():
                if n:
                    del held[field][-n:]
            logits, rows = branches.scores(drops, feeds)
            for field, ids in feeds.items():
                start = len(held[field])
                held[field] += ids
                want = alone_scores(lm, prompt, held[field])[len(prompt) + start:]
                got = logits[rows[field][0]:rows[field][1]]
                assert got.shape == want.shape and torch.allclose(got, want, atol=1e-5, rtol=0), (field, (got - want)[torch.isfinite(want)].abs().max())
    # the padded third pass moved the cache to the larger size; it holds the prompt and what every field kept, nothing else
    assert cache.at == 1 and cache.get_seq_length() == len(prompt) + sum(map(len, held.values())) == 23 + 7 + 15


def test_the_first_pass_feeds_the_prompts_last_token_once(loaded):
    prompt, a = tokens(11, 5), tokens(3, 6)
    cache = prompt_pass(loaded, prompt)
    with torch.inference_mode():
        branches = Branches(loaded)
        branches.open(cache, prompt)
        logits, rows = branches.scores({}, {0: a})
    assert rows == {0: (1, 4)} and logits.shape[0] == 4 and cache.get_seq_length() == len(prompt) + 3
    assert torch.allclose(logits, alone_scores(loaded.lm, prompt, a)[len(prompt) - 1:], atol=1e-5, rtol=0)
