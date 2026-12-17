"""Static KV caches for the compiled passes.

Every pass after the prompt pass goes through the call `generate()` itself compiles for a static cache
(`lm.get_compiled_call`: torch.compile), recorded whole as one CUDA graph per shape (pass_graph.py). A graph needs fixed
shapes:
- the KV cache: static caches of the sizes in TIERS, every size a view of one buffer of the largest size, so a request
  starts in the smallest size that holds its prompt and HEADROOM, and moving it to a larger size when a pass would not fit
  copies nothing; a pass attends over the current size's slots only;
- the tokens of a pass: a pass is padded with pad tokens AFTER its own tokens to the next length in BUCKETS (attention is
  causal, so its own positions are unchanged), and the padding's cache slots are cut off again at once. A pass longer than
  the largest bucket goes through the uncompiled call on the same cache.
Cutting the cache back (candidate tokens the model did not take) moves a layer's length back in place. The library's static
sliding-window layer cannot be cut back once it has gone past its window, so the sliding layers get full static layers here;
the masks still apply the window by position.
"""
import torch
from transformers import StaticCache
from transformers.cache_utils import DummyLayer, StaticLayer, StaticSlidingWindowLayer

BUCKETS = (1, 32, 64, 128, 256, 384)  # tokens of a compiled pass
TIERS = tuple(range(512, 4096, 256)) + tuple(range(4096, 8192 + 1, 512))  # slots of the static caches
HEADROOM = 64  # slots a request's first cache has beyond its prompt


def bucket(tokens: int) -> int | None:
    """The smallest compiled pass length that holds `tokens`; None when it is longer than the largest."""
    assert tokens > 0, tokens
    return next((b for b in BUCKETS if b >= tokens), None)


class FullStaticCache(StaticCache):
    """A StaticCache whose sliding-window layers keep every token too, so that it can be cut back; it counts its tokens in
    Python (the layers' own count is a GPU tensor). Its layers may be views of a larger cache's tensors (share_storage)."""

    shares: 'FullStaticCache | None' = None  # the largest cache, whose tensors these views are of (None: this one)

    def __init__(self, config, slots: int):
        super().__init__(config=config, max_cache_len=slots)
        assert True in self.is_sliding, 'expected sliding-window layers to replace'
        self.layers = [StaticLayer(max_cache_len=slots) if type(layer) is StaticSlidingWindowLayer else layer for layer in self.layers]
        # DummyLayer: a layer that reads another layer's keys and values and stores none (Gemma 4 E2B/E4B's KV sharing)
        assert all(type(layer) in (StaticLayer, DummyLayer) for layer in self.layers), {type(layer).__name__ for layer in self.layers}
        self.kv_layers = [layer for layer in self.layers if type(layer) is StaticLayer]  # the layers that hold keys and values
        self.slots, self.tokens = slots, 0

    def wrote(self, tokens: int):
        self.tokens += tokens
        assert self.tokens <= self.slots, (self.tokens, self.slots)

    def _lengths(self) -> list[torch.Tensor]:
        return [layer.cumulative_length for layer in self.kv_layers]

    def crop(self, tokens_to_remove: int):
        """Forget the last -tokens_to_remove tokens: every layer's length moves back with one batched kernel."""
        assert -self.tokens <= tokens_to_remove <= 0, (tokens_to_remove, self.tokens)
        if tokens_to_remove:
            with torch.inference_mode():
                torch._foreach_add_(self._lengths(), tokens_to_remove)
        self.tokens += tokens_to_remove

    def empty(self):
        """Forget everything without zeroing: stale slots lie after every later query position, where the causal mask hides them."""
        if self.tokens:
            self.crop(-self.tokens)

    def take(self, other: 'FullStaticCache'):
        """Become what `other` holds: `other` is a smaller cache of the same storage, so only the lengths move."""
        root = lambda c: c.shares or c  # noqa: E731
        assert root(other) is root(self), 'caches of different storage'
        assert other.tokens <= self.slots and all(layer.is_initialized for layer in self.kv_layers)
        with torch.inference_mode():
            for length in self._lengths():
                length.fill_(other.tokens)
        self.tokens = other.tokens


def share_storage(tiers: list[FullStaticCache]):
    """Make every smaller cache's layers views of the largest cache's tensors (which must be allocated: written once)."""
    big = tiers[-1]
    assert all(layer.is_initialized for layer in big.kv_layers), 'write the largest cache once first'
    for tier in tiers[:-1]:
        for mine, theirs in zip(tier.kv_layers, big.kv_layers, strict=True):
            mine.device, mine.batch_size, mine.num_heads = theirs.device, theirs.batch_size, theirs.num_heads
            mine.k_head_dim, mine.v_head_dim = theirs.k_head_dim, theirs.v_head_dim
            mine.keys, mine.values = theirs.keys[:, :, :tier.slots], theirs.values[:, :, :tier.slots]
            mine.cumulative_length = torch.zeros((), dtype=theirs.cumulative_length.dtype, device=theirs.device)
            for t in (mine.keys, mine.values, mine.cumulative_length):
                torch._dynamo.mark_static_address(t)
            mine.is_initialized = True
        tier.shares = big
        assert tier.tokens == 0


class TieredCache:
    """What a request holds as its cache: the smallest static cache that has held it so far."""

    def __init__(self, tiers: list[FullStaticCache]):
        assert [t.slots for t in tiers] == sorted(t.slots for t in tiers)
        self.tiers, self.at = tiers, 0

    @property
    def now(self) -> FullStaticCache:
        return self.tiers[self.at]

    def get_seq_length(self) -> int:
        return self.now.tokens

    def crop(self, tokens_to_remove: int):
        self.now.crop(tokens_to_remove)

    def room(self, tokens: int) -> FullStaticCache:
        """The cache to write `tokens` more into: the current one, or a larger one the contents were moved to. Checked
        before every pass, because writing past the last slot is a device-side assert on the GPU."""
        while self.now.tokens + tokens > self.now.slots:
            assert self.at + 1 < len(self.tiers), f'{self.now.tokens} + {tokens} tokens do not fit the largest static cache ({self.now.slots})'
            self.tiers[self.at + 1].take(self.now)
            self.at += 1
        return self.now

    def empty(self):
        """Start a request: back to the smallest cache, emptied."""
        self.at = 0
        self.now.empty()
