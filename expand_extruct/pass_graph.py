"""GPU work of the decoder replayed as CUDA graphs: a writer pass, and the cache compaction before it.

Through torch.compile's own CUDA graphs (mode reduce-overhead) a writer pass still spent about a millisecond of CPU in the
compiled call's dispatch, built its masks with a dozen eager kernels, and copied its inputs with a synchronisation per
copy; moving the kept candidate tokens together before a pass took some sixty small kernels. On an H100 the GPU waited
for the CPU for most of a small model's pass. Here everything a pass does on the GPU (decode.Branches.forward: the owner
and position tables, the masks, the compiled call, float32 logits with suppressed tokens at -inf, and the greedy choice
per row) is one CUDA graph per cache size and pass length, and the compaction (Branches.compact) one per cache size and
length of the pass before, all recorded at startup (Branches.warm): a pass is one copy of its inputs, one launch and one
read of its choices. A graph holds the same kernels as the uncaptured call, so its results are the same (Branches.warm
checks every pass graph's choices).
"""
from collections.abc import Callable

import torch

STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def side_stream(device: torch.device) -> torch.cuda.Stream:
    """The stream graphs are recorded on, one per device."""
    if device not in STREAMS:
        STREAMS[device] = torch.cuda.Stream(device)
    return STREAMS[device]


class Recorded:
    """fn(inputs) recorded as one CUDA graph, where inputs is a [rows, width] long tensor on the GPU; run(values) copies
    values (rows lists of width ints) into it and replays, returning fn's output tensor (overwritten by the next run)."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor | None], rows: int, width: int, device: torch.device, pool):
        self.host = torch.zeros(rows, width, dtype=torch.long, pin_memory=True)
        self.inputs = torch.zeros(rows, width, dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        # recorded, not run: no cache or table is written here. On a side stream as torch.cuda.graph records, without its
        # garbage collection and cache emptying before every graph (about a second each once hundreds of graphs existed)
        stream = side_stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            self.graph.capture_begin(pool=pool)
            self.output = fn(self.inputs)
            self.graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)

    def run(self, values: list[list[int]]) -> torch.Tensor | None:
        """The host buffer is free again by the next run: every pass ends by reading its choices, after its copies."""
        self.host.copy_(torch.tensor(values, dtype=torch.long))
        self.inputs.copy_(self.host, non_blocking=True)
        self.graph.replay()
        return self.output
