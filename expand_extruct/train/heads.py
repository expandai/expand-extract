"""Step 5 of the recipe: train the heads again, alone, on the writer's own answers (writer_targets.py), the LoRA frozen.

Decoding is fast when the heads' draft is what the writer writes, not when it is what the gold answer says, so the heads
are trained further on the joint model's own greedy answers. The hidden states are computed without gradient
(task.HeadsOnlyTask), so the LoRA gets no gradient, and its learning rate is 0: the writer stays bit for bit the model that
was trained. After the run, every LoRA tensor of final/ is checked against the joint model's (check_frozen).

Usage:
  torchrun --standalone --nproc_per_node 2 -m expand_extruct.train.heads --train <runs>/heads-data/train.jsonl.gz \
      --val <runs>/heads-data/val.jsonl.gz --base medium --run_dir <runs>/heads --init_from <runs>/joint/final
"""
import json
import os
from pathlib import Path

import torch
from jsonargparse import CLI
from safetensors.torch import load_file

from expand_extruct.models import ModelName
from expand_extruct.train.loop import train_task
from expand_extruct.train.task import HeadsOnlyTask, HParams


def compare(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict:
    """Counts over two state dicts with the same keys: tensors, tensors that changed, parameters."""
    assert before.keys() == after.keys(), sorted(before.keys() ^ after.keys())[:5]
    changed = [key for key in before if not torch.equal(before[key], after[key])]
    return {'tensors': len(before), 'changed': len(changed), 'parameters': sum(t.numel() for t in before.values()), 'changed_names': changed[:8]}


def check_frozen(before: Path, after: Path) -> dict:
    """Every LoRA tensor of `after` is bit for bit `before`'s, and the heads changed."""
    result = {name: compare(load_file(before / f'{name}.safetensors'), load_file(after / f'{name}.safetensors')) for name in ('adapter_model', 'heads')}
    assert result['adapter_model']['changed'] == 0, 'the LoRA changed: the writer is not the model that was trained'
    assert result['heads']['changed'] > 0, 'the heads did not change'
    return result


def main(train: Path, val: Path, base: ModelName, run_dir: Path, init_from: Path, hparams: HParams = HParams(lr=0.0, keep_checkpoints=0),
         eval_only: bool = False, resume: bool = False):
    """
    Args:
        train: Training rows with the writer's answers as gold (writer_targets.py).
        val: Validation rows, likewise.
        base: The joint model's base: small, medium or large.
        run_dir: Output directory; final/ is the released kind of model directory, frozen.json the check.
        init_from: The joint model whose heads are trained (its LoRA is loaded and left as it is).
        hparams: Hyperparameters; the LoRA's learning rate must stay 0.
        eval_only: Only evaluate on val and write <run_dir>/eval.json.
        resume: Continue the run in run_dir from its latest checkpoint.
    """
    assert hparams.lr == 0.0, 'the LoRA must not move: keep --hparams.lr 0.0'
    train_task(HeadsOnlyTask, train, val, base, run_dir, hparams, init_from, eval_only, resume)
    if not eval_only and os.environ['RANK'] == '0':  # torchrun sets RANK
        result = check_frozen(init_from, run_dir / 'final')
        (run_dir / 'frozen.json').write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    CLI(main, as_positional=False)
