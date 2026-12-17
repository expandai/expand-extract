"""Attention for the writer's passes (decode.Branches.forward), as plain matmuls.

A writer pass feeds at most a few hundred tokens (usually under 32) against the whole cache, under an arbitrary mask (each
field sees the prompt and its own tokens). sdpa with such a mask runs the memory-efficient kernel, which splits the work
over heads and blocks of 32 queries but never over keys: on Gemma 4 E2B/E4B (8 query heads, one key/value head) a pass of
32 tokens runs 8 thread blocks that each read every key, about 60 µs a layer at 768 cached tokens and 500 µs at 6,144, on
an A100 or an H100 alike. That was 2.2 of the 5.7 ms a small-model pass spent on an H100's GPU (2026-12-17).

Here the query heads that share a key/value head are folded into the rows of one matmul against that head's keys, the
masked softmax and the matmul with the values follow, all in float32 (in float64 when the model runs in float64): every
step is a matmul or an elementwise op that uses the whole GPU. The prompt pass keeps sdpa (install routes only calls that
say writer_pass=True here), so the heads' drafts and the prompt's cache are unchanged.
"""
import torch


def writer_attention(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor,
                     scaling: float, **kwargs) -> tuple[torch.Tensor, None]:
    """query [b, heads, n, d]; key and value [b, kv heads, slots, d]; attention_mask bool [b, 1, n, slots] (True: may
    attend). Returns the output as transformers' attention functions do, [b, n, heads, d_v], and no weights."""
    assert attention_mask.dtype == torch.bool and not module.training, (attention_mask.dtype, module.training)
    b, heads, n, d = query.shape
    kv_heads, slots = key.shape[1], key.shape[2]
    group = heads // kv_heads
    assert group * kv_heads == heads and attention_mask.shape == (b, 1, n, slots), (query.shape, key.shape, attention_mask.shape)
    work = torch.promote_types(query.dtype, torch.float32)
    q = query.reshape(b, kv_heads, group * n, d).to(work)  # a kv head's query heads are consecutive (transformers' repeat_kv)
    scores = (q @ key.to(work).transpose(-1, -2)) * scaling  # [b, kv heads, group * n, slots]
    mask = attention_mask[:, :, None].expand(b, 1, group, n, slots).reshape(b, 1, group * n, slots)
    probs = scores.masked_fill(~mask, float('-inf')).softmax(-1)
    out = (probs @ value.to(work)).reshape(b, heads, n, value.shape[-1]).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def install():
    """Make transformers' sdpa attention route calls made with writer_pass=True to writer_attention (the model's other
    calls are transformers' own sdpa)."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def attention(module, query, key, value, attention_mask, writer_pass: bool = False, **kwargs):
        if writer_pass:
            return writer_attention(module, query, key, value, attention_mask, **kwargs)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register('sdpa', attention)
