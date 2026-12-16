"""Step 2 of the recipe: train the joint model, one LoRA and the heads on both losses (task.JointTask), one epoch.

Usage (any number of GPUs, also one):
  torchrun --standalone --nproc_per_node 2 -m expand_extruct.train.joint --train <data>/train.jsonl.gz --val <data>/val.jsonl.gz \
      --base medium --run_dir <runs>/joint
"""
from pathlib import Path

from jsonargparse import CLI

from expand_extruct.models import ModelName
from expand_extruct.train.loop import train_task
from expand_extruct.train.task import HParams, JointTask


def main(train: Path, val: Path, base: ModelName, run_dir: Path, hparams: HParams = HParams(), init_from: Path | None = None, eval_only: bool = False,
         resume: bool = False):
    """
    Args:
        train: Training rows (expand_extruct.data.build); ignored with eval_only.
        val: Validation rows.
        base: Which base: small (Gemma 4 E2B), medium (Gemma 4 E4B) or large (Gemma 4 12B), at the released models' commits.
        run_dir: Output directory (config.json, summary.json, checkpoints/, final/).
        hparams: Hyperparameters (the defaults are the released models').
        init_from: Start from this model directory's LoRA and heads.
        eval_only: Only evaluate on val and write <run_dir>/eval.json.
        resume: Continue the run in run_dir from its latest checkpoint.
    """
    train_task(JointTask, train, val, base, run_dir, hparams, init_from, eval_only, resume)


if __name__ == '__main__':
    CLI(main, as_positional=False)
