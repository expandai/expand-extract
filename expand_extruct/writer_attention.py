"""Attention for the writer's passes (decode.Branches.forward), as plain matmuls.

A writer pass feeds at most a few hundred tokens (usually under 32) against the whole cache, under an arbitrary mask (each
field sees the prompt and its own tokens). sdpa with such a mask runs the memory-efficient kernel, which splits the work
over heads and blocks of 32 queries but never over keys: on Gemma 4 E2B/E4B (8 query heads over one or two key/value
heads) a pass of 32 tokens runs 8 thread blocks that each read every key, about 80 µs a layer at 768 cached tokens and
600 µs at 6,144, on an A100 or an H100 alike. That was 2.2 of the 5.7 ms a small-model pass spent on an H100's GPU
(2026-12-17).

Here the query heads that share a key/value head are folded into the rows of one matmul against that head's keys, then
the masked softmax and the matmul with the values: every step uses the whole GPU. The matmuls run on bf16 tensor cores
with float32 accumulation and float32 output (torch.bmm's out_dtype), the softmax in float32, and the probabilities go to
the values' matmul in bf16, as in the fused attention kernels; the scores are as precise as the memory-efficient kernel's.
(Float32 matmuls, the first version, were slower than the released kernel on an A100 for E4B and the 12B: an A100's
float32 rate is a third of an H100's.) A model run in float32 or float64 (the tests) keeps its own precision throughout.
The prompt pass keeps sdpa (install routes only calls that say writer_pass=True here), so the heads' drafts and the
prompt's cache are unchanged.
"""
import torch

LOW_PRECISION = (torch.bfloat16, torch.float16)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched a @ b in float32 for bf16/fp16 inputs (tensor cores, float32 accumulation and output), else in their own dtype."""
    return torch.bmm(a, b, out_dtype=torch.float32) if a.dtype in LOW_PRECISION else torch.bmm(a, b)


def writer_attention(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor,
                     scaling: float, **kwargs) -> tuple[torch.Tensor, None]:
    """query [b, heads, n, d]; key and value [b, kv heads, slots, d]; attention_mask bool [b, 1, n, slots] (True: may
    attend). Returns the output as transformers' attention functions do, [b, n, heads, d_v], and no weights."""
    assert attention_mask.dtype == torch.bool and not module.training, (attention_mask.dtype, module.training)
    b, heads, n, d = query.shape
    kv_heads, slots, dv = key.shape[1], key.shape[2], value.shape[-1]
    group = heads // kv_heads
    assert group * kv_heads == heads and attention_mask.shape == (b, 1, n, slots), (query.shape, key.shape, attention_mask.shape)
    q = query.reshape(b * kv_heads, group * n, d)  # a kv head's query heads are consecutive (transformers' repeat_kv)
    scores = matmul(q, key.reshape(b * kv_heads, slots, d).transpose(1, 2)) * scaling  # [b * kv heads, group * n, slots]
    mask = attention_mask[:, :, None].expand(b, 1, group, n, slots).reshape(b, 1, group * n, slots)
    probs = scores.view(b, kv_heads, group * n, slots).masked_fill(~mask, float('-inf')).softmax(-1)
    out = matmul(probs.view(b * kv_heads, group * n, slots).to(query.dtype), value.reshape(b * kv_heads, slots, dv))
    return out.view(b, heads, n, dv).to(query.dtype).transpose(1, 2).contiguous(), None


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
