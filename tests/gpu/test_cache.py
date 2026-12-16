"""cache.py: compiled pass lengths, static caches that keep every token and are cut back, sizes that share one buffer."""
import pytest
import torch

from expand_extruct.cache import BUCKETS, FullStaticCache, TieredCache, bucket, share_storage


def test_a_pass_is_padded_to_the_next_compiled_length():
    assert BUCKETS == (1, 32, 64, 128, 256, 384)
    assert [bucket(n) for n in (1, 2, 32, 33, 64, 65, 128, 129, 256, 384, 385, 4096)] == [1, 32, 32, 64, 64, 128, 128, 256, 256, 384, None, None]
    with pytest.raises(AssertionError):
        bucket(0)


@pytest.fixture
def tiers(config):
    caches = [FullStaticCache(config, slots) for slots in (8, 16, 32)]
    big = caches[-1]
    for layer in big.kv_layers:  # allocate the largest cache's tensors (a static layer does it on its first write)
        layer.update(torch.zeros(1, 2, 3, 16), torch.zeros(1, 2, 3, 16))
    big.wrote(3)
    big.crop(-3)
    share_storage(caches)
    return caches


def test_share_storage_views_and_free_moves(tiers):
    small, mid, big = tiers
    for t in (small, mid):
        for mine, theirs in zip(t.kv_layers, big.kv_layers):
            assert mine.keys.data_ptr() == theirs.keys.data_ptr() and mine.keys.shape[2] == t.slots
    k = torch.arange(5 * 2 * 16, dtype=torch.float32).reshape(1, 2, 5, 16)
    for layer in small.kv_layers:
        layer.update(k, k)
    small.wrote(5)
    assert torch.equal(big.kv_layers[0].keys[0, :, :5], k[0])  # written through the view
    cache = TieredCache(tiers)
    cache.at = 0
    assert cache.room(8).slots == 16 and cache.get_seq_length() == 5  # moving up copies nothing: only the lengths
    assert all(int(layer.cumulative_length) == 5 for layer in mid.kv_layers)


def test_crop_moves_every_layers_length_and_fails_loudly(tiers):
    small = tiers[0]
    for layer in small.kv_layers:
        layer.update(torch.zeros(1, 2, 6, 16), torch.zeros(1, 2, 6, 16))
    small.wrote(6)
    small.crop(-4)
    assert small.tokens == 2 and {int(layer.cumulative_length) for layer in small.kv_layers} == {2}
    with pytest.raises(AssertionError):
        small.crop(-3)
    with pytest.raises(AssertionError):
        small.crop(1)
    small.empty()
    assert small.tokens == 0 and {int(layer.cumulative_length) for layer in small.kv_layers} == {0}
    with pytest.raises(AssertionError):
        TieredCache(tiers[-1:]).room(33)  # no larger cache to move to
