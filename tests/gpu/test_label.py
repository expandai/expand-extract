"""train/label.py: batched greedy decoding of every field of many requests is each field decoded alone."""
import torch

from expand_extruct.train import label
from tests.gpu.conftest import WINDOW, tokens

SUPPRESSED = 5


def alone(lm, prompt: list[int], given: list[int], n: int) -> list[int]:
    """Greedy tokens of one field by itself after the prompt, each from a whole forward pass of the ordinary model."""
    ids, out = prompt + given, []
    with torch.inference_mode():
        for _ in range(n):
            x = torch.tensor([ids])
            scores = lm(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].float()
            scores[SUPPRESSED] = float('-inf')
            out.append(scores.argmax().item())
            ids.append(out[-1])
    return out


def test_a_batch_writes_every_field_as_the_field_alone(lm):
    requests = [label.Request('a', tokens(20, 1), [label.Field('x', tokens(3, 2)), label.Field('y', tokens(2, 3))]),
                label.Request('b', tokens(9, 4), [label.Field('z', tokens(4, 5))])]
    with torch.inference_mode():
        label.decode_batch(lm.model, lm.lm_head, requests, 0, [SUPPRESSED], WINDOW, 7, lambda fld: False, set())
    for r in requests:
        for fld in r.fields:
            assert fld.out == alone(lm, r.prompt, fld.given, 7), (r.id, fld.name)


def test_a_field_ends_at_an_end_of_turn_token(lm):
    request = label.Request('a', tokens(12, 6), [label.Field('x', tokens(2, 7))])
    first = alone(lm, request.prompt, request.fields[0].given, 3)
    with torch.inference_mode():
        label.decode_batch(lm.model, lm.lm_head, [request], 0, [SUPPRESSED], WINDOW, 7, lambda fld: False, {first[2]})
    assert request.fields[0].done and request.fields[0].out == first[:2]


def test_batches_keep_the_cache_within_the_budget():
    requests = [label.Request(str(i), [1] * (100 + 10 * i), [label.Field('x', [1, 2]), label.Field('y', [1])]) for i in range(10)]
    groups = label.batches(requests, 20, 600, 4)
    assert sum(map(len, groups)) == 10 and all(len(g) <= 4 for g in groups)
    for g in groups:
        slots = max(len(r.prompt) + 3 for r in g) + 20 * 2
        assert len(g) == 1 or len(g) * slots <= 600
