"""Token-budget batching for training.

Documents are sorted by length and cut into micro-batches whose padded size (longest document x count) fits `micro_tokens`;
the micro-batches are shuffled with the seed and grouped into optimizer steps of `micro_per_step` micro-batches, so one step
holds at most micro_tokens * micro_per_step padded tokens (16,384 x 4 = 65,536 by default). Leftover micro-batches that do
not fill a step go into the last step. With several GPUs, rank r of `world` takes micro-batches r, r + world, ... of each
step, so every step must hold a multiple of `world` micro-batches: if the last step does not, its largest micro-batch is
split in two.
"""
import random


def micro_batches(lengths: list[int], micro_tokens: int) -> list[list[int]]:
    """Document indices cut into micro-batches of similar length whose padded size fits micro_tokens (stable order)."""
    assert lengths and max(lengths) <= micro_tokens, (max(lengths), micro_tokens)
    out, current, width = [], [], 0
    for i in sorted(range(len(lengths)), key=lambda i: (lengths[i], i)):
        new_width = max(width, lengths[i])
        if current and new_width * (len(current) + 1) > micro_tokens:
            out.append(current)
            current, new_width = [], lengths[i]
        current.append(i)
        width = new_width
    return out + [current]


def plan_steps(lengths: list[int], micro_tokens: int, micro_per_step: int, world: int, seed: int) -> list[list[list[int]]]:
    """Optimizer steps, each a list of micro-batches (lists of document indices); every document exactly once."""
    assert micro_per_step % world == 0, (micro_per_step, world)
    mbs = micro_batches(lengths, micro_tokens)
    random.Random(seed).shuffle(mbs)
    n_full = len(mbs) // micro_per_step
    assert n_full >= 1, f'only {len(mbs)} micro-batches for steps of {micro_per_step}'
    steps = [mbs[i * micro_per_step:(i + 1) * micro_per_step] for i in range(n_full)]
    steps[-1] = steps[-1] + mbs[n_full * micro_per_step:]
    last = steps[-1]
    while len(last) % world:
        big = max(range(len(last)), key=lambda k: len(last[k]))
        assert len(last[big]) >= 2, 'cannot split a micro-batch of one document'
        mb = last.pop(big)
        last += [mb[:len(mb) // 2], mb[len(mb) // 2:]]
    flat = sorted(i for step in steps for mb in step for i in mb)
    assert flat == list(range(len(lengths)))
    return steps


def rank_share(step: list[list[int]], rank: int, world: int) -> list[list[int]]:
    """The micro-batches of one step that rank `rank` runs."""
    return step[rank::world]
