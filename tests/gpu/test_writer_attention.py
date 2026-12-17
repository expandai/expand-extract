"""writer_attention: the writer's matmul attention equals sdpa with the same boolean mask (keys and values repeated to every
query head), in float64."""
import torch
import torch.nn.functional as F

from expand_extruct.writer_attention import writer_attention


def test_writer_attention_equals_sdpa():
    torch.manual_seed(0)
    b, heads, kv_heads, n, slots, d = 1, 8, 2, 5, 37, 16
    q, k, v = torch.randn(b, heads, n, d).double(), torch.randn(b, kv_heads, slots, d).double(), torch.randn(b, kv_heads, slots, d).double()
    mask = torch.rand(b, 1, n, slots) > 0.4
    mask[..., 0] = True  # every row attends somewhere
    module = torch.nn.Module().eval()
    got, weights = writer_attention(module, q, k, v, mask, scaling=0.7)
    group = heads // kv_heads
    want = F.scaled_dot_product_attention(q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), attn_mask=mask, scale=0.7)
    assert weights is None and got.shape == (b, n, heads, d)
    assert torch.allclose(got, want.transpose(1, 2), atol=1e-12, rtol=0)
