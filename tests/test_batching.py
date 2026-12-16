import random

from expand_extruct.train.batching import micro_batches, plan_steps, rank_share


def test_micro_batches_fit_budget_and_cover_all():
    lengths = [random.Random(1).randint(10, 4096) for _ in range(500)]
    mbs = micro_batches(lengths, 16384)
    assert sorted(i for mb in mbs for i in mb) == list(range(500))
    assert all(max(lengths[i] for i in mb) * len(mb) <= 16384 for mb in mbs)


def test_plan_steps_every_doc_once_and_even_per_rank():
    r = random.Random(2)
    for n in (37, 200, 1001):
        lengths = [r.randint(50, 4096) for _ in range(n)]
        steps = plan_steps(lengths, 16384, 4, 2, seed=0)
        assert sorted(i for s in steps for mb in s for i in mb) == list(range(n))
        assert all(len(s) % 2 == 0 for s in steps)
        assert all(len(rank_share(s, 0, 2)) == len(rank_share(s, 1, 2)) for s in steps)
        assert all(len(s) == 4 for s in steps[:-1])


def test_plan_steps_deterministic():
    lengths = [random.Random(3).randint(50, 4096) for _ in range(300)]
    assert plan_steps(lengths, 16384, 4, 2, 0) == plan_steps(lengths, 16384, 4, 2, 0)
    assert plan_steps(lengths, 16384, 4, 2, 0) != plan_steps(lengths, 16384, 4, 2, 1)
