"""The training loop shared by the joint training and the heads-only training (task.py says what each trains).

Recipe: a new LoRA (lm.LORA) on the base in bf16 with float32 LoRA parameters, the heads in float32; AdamW in two groups
(LoRA lr, heads head_lr), weight decay 0; linear warmup then linear decay to 0 over one epoch; gradient clipping; gradient
checkpointing; sdpa attention; token-budget micro-batches (batching.py), several per optimizer step. Several GPUs (torchrun):
each rank runs its share of every step's micro-batches and the gradients (sums over the step, already divided by the step's
counts over all ranks) are all-reduced by hand before the step, so no DDP wrapper is needed (the heads leave parameters
unused in many micro-batches). Run under torchrun, also on one GPU (`--nproc_per_node 1`).

A model directory (final/ and checkpoints) holds what the inference package loads: adapter_model.safetensors,
adapter_config.json, heads.safetensors, turion_extract.json (the model card) and the tokenizer files.
"""
import dataclasses
import json
import math
import shutil
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

from expand_extract.data.rows import read_rows
from expand_extract.models import MODELS, TOKENIZER_FILES, ModelName, released_weights, sha256
from expand_extract.train.batching import micro_batches, plan_steps, rank_share
from expand_extract.train.lm import build_model, check_trainable
from expand_extract.train.task import HParams, JointTask, Parts

PACKAGES = ('torch', 'transformers', 'tokenizers', 'huggingface_hub', 'peft', 'accelerate', 'safetensors', 'numpy', 'jsonargparse', 'pydantic')


def all_sum(values: list[float], device) -> list[float]:
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return t.tolist()


def all_max(value: float, device) -> float:
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


@torch.no_grad()
def evaluate(task: JointTask, docs: list) -> dict:
    """The task's report on a validation file, its micro-batches split across the ranks."""
    p = task.p
    was_training = p.heads.training
    p.heads.eval()
    p.backbone.eval()
    mbs = micro_batches([len(task.ids(d)) for d in docs], p.hparams.micro_tokens)
    answers, sums = {}, Counter()
    for mb in mbs[p.rank::p.world]:
        batch_answers, batch_sums = task.eval_batch([docs[i] for i in mb])
        answers |= batch_answers
        sums.update(batch_sums)
    gathered = [None] * p.world
    dist.all_gather_object(gathered, answers)
    merged = {k: v for part in gathered for k, v in part.items()}
    assert len(merged) == len(docs)
    keys = sorted(sums)
    totals = dict(zip(keys, all_sum([sums[k] for k in keys], p.device), strict=True))
    if was_training:
        p.heads.train()
        p.backbone.train()
    return task.report(docs, merged, totals)


def backward(task: JointTask, docs: list[list], weights: list[float]) -> list[float]:
    """Add the gradient of the step's weighted losses over this rank's micro-batches; returns each loss's summed NLL."""
    nll = [0.0] * len(weights)
    for mb in docs:
        losses = task.nll(mb)
        sum(loss * w for loss, w in zip(losses, weights, strict=True)).backward()
        nll = [a + loss.item() for a, loss in zip(nll, losses, strict=True)]
    return nll


def backward_apart(task: JointTask, docs: list[list], weights: list[float], params: list[torch.nn.Parameter], n_shared: int) -> tuple[list[float], str]:
    """As backward followed by all_reduce_grads (leaves the summed gradient of the weighted losses in p.grad over all
    ranks), but one loss at a time, each with its own forward and backward passes: shows whether one loss drowns the other
    and whether they pull the shared weights the same way. Returns each loss's summed NLL and a log note: per loss the norm
    of its weighted gradient on the shared parameters (the first `n_shared` of `params`, the LoRA), and the cosine between
    the first two."""
    apart, nll = [], []
    for i, w in enumerate(weights):
        assert all(p.grad is None for p in params)
        total = 0.0
        for mb in docs:
            loss = task.nll(mb)[i]
            total += loss.item()
            if loss.requires_grad:  # a micro-batch without a learnable field has no heads loss
                (loss * w).backward()
            del loss
        nll.append(total)
        grads = [torch.zeros_like(p) if p.grad is None else p.grad for p in params]
        for p, g in zip(params, grads, strict=True):
            dist.all_reduce(g)
            p.grad = None
        apart.append(grads)
    for k, p in enumerate(params):
        p.grad = sum(per_loss[k] for per_loss in apart)
    shared = [torch.cat([g.flatten() for g in per_loss[:n_shared]]) for per_loss in apart]
    norms = [g.norm().item() for g in shared]
    cosine = (shared[0] @ shared[1]).item() / (norms[0] * norms[1]) if len(shared) > 1 and min(norms[:2]) > 0 else math.nan
    return nll, ' apart ' + ' '.join(f'{name} {norm:.3f}' for name, norm in zip(task.names, norms, strict=True)) + f' cos {cosine:.3f}'


def broadcast_params(params: list[torch.nn.Parameter]):
    """Every rank starts from rank 0's initial weights."""
    for p in params:
        dist.broadcast(p.data, src=0)


def all_reduce_grads(params: list[torch.nn.Parameter]):
    """Sum the gradients over ranks (each rank's loss is already divided by the step's total counts)."""
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad)


def load_weights(directory: Path, peft_model, heads, device):
    """A model directory's (or checkpoint's) LoRA and heads into the model being trained."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    result = set_peft_model_state_dict(peft_model, load_file(directory / 'adapter_model.safetensors', device=str(device)))
    assert not result.unexpected_keys, result.unexpected_keys[:5]
    assert not [k for k in result.missing_keys if 'lora_' in k], 'LoRA weights missing'
    heads.load_state_dict(load_file(directory / 'heads.safetensors', device=str(device)))


def model_card(hp: HParams, heads, name: str, base: str) -> dict:
    """turion_extract.json: what the loader reads (base, adapter, head sizes, the layout's limit)."""
    return {'name': name, 'base_model': base, 'adapter': True, 'heads': heads.config(), 'max_len': hp.serve_max_len, 'layout_version': 1}


def save_model(path: Path, peft_model, heads, tokenizer: Path, card: dict, training: dict):
    """A model directory the inference package loads, and training.json (the step, its validation, the hyperparameters)."""
    from safetensors.torch import save_file

    peft_model.save_pretrained(path)
    save_file({k: v.detach().cpu().contiguous() for k, v in heads.state_dict().items()}, path / 'heads.safetensors')
    for name in TOKENIZER_FILES:
        shutil.copy2(tokenizer / name, path / name)
    (path / 'turion_extract.json').write_text(json.dumps(card, indent=1) + '\n')
    (path / 'training.json').write_text(json.dumps(training, indent=1) + '\n')


def checkpoints(run_dir: Path) -> list[Path]:
    return sorted((run_dir / 'checkpoints').glob('step-*'))


def train_task(task_class: type[JointTask], train: Path, val: Path, base: ModelName, run_dir: Path, hparams: HParams, init_from: Path | None,
               eval_only: bool, resume: bool):
    """Train `task_class` on `base`'s pinned base model (the tokenizer: the one in that model's released weights) and
    write the run directory: config.json, the log's summary.json, checkpoints/ and final/."""
    from accelerate import Accelerator
    from transformers import get_linear_schedule_with_warmup
    from turion_extract import derive as D
    from turion_extract import layout as L
    from turion_extract import model as M
    from turion_extract import score as S

    from expand_extract.api import base_snapshot

    acc = Accelerator()
    rank, world, device = acc.process_index, acc.num_processes, acc.device
    say = acc.print
    spec = MODELS[base]
    snapshot, tokenizer = base_snapshot(spec), released_weights(spec, TOKENIZER_FILES)
    tok = M.load_tokenizer(str(tokenizer))
    layout_ = L.Layout(tok, max_len=hparams.max_len)
    torch.manual_seed(hparams.seed)
    peft_model, targets = build_model(snapshot, device, hparams.attn_implementation)
    n_lora = check_trainable(peft_model, targets)
    backbone = M.get_backbone(peft_model)
    heads = M.ExtractHeads(M.hidden_size(peft_model), hparams.head_dim).to(device)
    lora = [p for p in peft_model.parameters() if p.requires_grad]
    params = lora + list(heads.parameters())
    broadcast_params(params)
    if init_from is not None:
        load_weights(init_from, peft_model, heads, device)
    say(f'LoRA parameters {n_lora:,}, head parameters {sum(p.numel() for p in heads.parameters()):,}', flush=True)
    task = task_class(Parts(hparams, peft_model, peft_model.base_model.model, backbone, heads, tok, layout_, D, M, S, device, rank, world))
    val_docs = task.docs(read_rows(val))
    train_docs = [] if eval_only else task.docs(read_rows(train))
    say(f'encoded: train {len(train_docs)} val {len(val_docs)}', flush=True)
    task.check(val_docs)
    run_dir.mkdir(parents=True, exist_ok=True)

    if eval_only:
        result = evaluate(task, val_docs)
        if acc.is_main_process:
            (run_dir / 'eval.json').write_text(json.dumps({'init_from': str(init_from), 'val': str(val), 'val_sha256': sha256(val), **result}, indent=1))
        say(json.dumps(result, indent=1), flush=True)
        acc.end_training()
        return

    lengths = [len(task.ids(d)) for d in train_docs]
    steps = plan_steps(lengths, hparams.micro_tokens, hparams.micro_per_step, world, hparams.seed)
    plan = {'steps': len(steps), 'docs': len(lengths), 'micro_batches': sum(map(len, steps)), 'real_tokens': sum(lengths),
            'padded_tokens': sum(max(lengths[i] for i in mb) * len(mb) for s in steps for mb in s)}
    say(f'plan {plan}', flush=True)
    config = {'task': task_class.__name__, 'hparams': dataclasses.asdict(hparams), 'base': {'repo': spec.base, 'revision': spec.revision},
              'args': {'train': str(train), 'val': str(val), 'init_from': str(init_from)}, 'world': world, 'plan': plan, 'lora_parameters': n_lora,
              'data_sha256': {'train': sha256(train), 'val': sha256(val)}, 'versions': {p: version(p) for p in PACKAGES},
              'gpu': torch.cuda.get_device_name(0)}
    if acc.is_main_process:
        if resume:
            old = json.loads((run_dir / 'config.json').read_text())
            for c in (old, config):
                c['hparams'].pop('max_steps')
            assert old == config, 'the run was started with another config'
        else:
            assert not (run_dir / 'config.json').exists(), f'{run_dir} holds a run already; pass --resume true to continue it'
            (run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    acc.wait_for_everyone()

    optimizer = torch.optim.AdamW([{'params': lora, 'lr': hparams.lr}, {'params': list(heads.parameters()), 'lr': hparams.head_lr}],
                                  betas=(hparams.beta1, hparams.beta2), eps=hparams.eps, weight_decay=hparams.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, hparams.warmup_steps, len(steps))
    start = 0
    if resume:
        ckpt = checkpoints(run_dir)[-1]
        load_weights(ckpt, peft_model, heads, device)
        state = torch.load(ckpt / 'state.pt', map_location=device, weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = state['step']
        say(f'resumed at step {start}', flush=True)
    peft_model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    backbone.train()
    heads.train()

    def save(path: Path, step: int, val: dict | None):
        card = model_card(hparams, heads, f'expand-extruct-{base}', spec.base)
        save_model(path, peft_model, heads, tokenizer, card, {'step': step, 'val': val, 'config': config})

    last = len(steps) if hparams.max_steps is None else min(len(steps), start + hparams.max_steps)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    zeros = [0.0] * len(task.names)
    window = {'nll': zeros, 'n': zeros, 'real': 0.0, 'padded': 0.0, 'time': time.time()}
    done = {'real': 0.0, 'padded': 0.0, 'train_seconds': 0.0}
    vals = {}
    for step in range(start, last):
        t_step = time.time()
        n = step + 1
        mine = rank_share(steps[step], rank, world)
        docs = [[train_docs[i] for i in mb] for mb in mine]
        counts = all_sum([sum(per_loss) for per_loss in zip(*(task.counts(mb) for mb in docs), strict=True)], device)
        assert all(c > 0 for c in counts), counts
        weights = task.weights(counts)
        if task.probe(n):
            nll, apart = backward_apart(task, docs, weights, params, len(lora))
        else:
            nll, apart = backward(task, docs, weights), ''
            all_reduce_grads(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, hparams.grad_clip).item()
        lrs = scheduler.get_last_lr()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        real = sum(lengths[i] for mb in mine for i in mb)
        padded = sum(max(lengths[i] for i in mb) * len(mb) for mb in mine)
        *nll, real, padded = all_sum([*nll, real, padded], device)
        assert all(map(math.isfinite, nll)) and math.isfinite(grad_norm), (step, nll, grad_norm)
        done['real'] += real
        done['padded'] += padded
        done['train_seconds'] += time.time() - t_step
        window['nll'] = [a + b for a, b in zip(window['nll'], nll, strict=True)]
        window['n'] = [a + b for a, b in zip(window['n'], counts, strict=True)]
        window['real'] += real
        window['padded'] += padded
        if n % hparams.log_every == 0 or n == last or n <= 3 or apart:
            seconds = time.time() - window['time']
            peak = all_max(torch.cuda.max_memory_allocated() / 2**30, device)
            remaining = sum(max(lengths[i] for i in mb) * len(mb) for s in steps[n:last] for mb in s)
            rate = done['padded'] / done['train_seconds']
            losses = ' '.join(f'{name} {total / count:.4f}' for name, total, count in zip(task.names, window['nll'], window['n'], strict=True))
            say(f'step {n}/{len(steps)} {losses} lr {lrs[0]:.3e}/{lrs[1]:.3e} grad_norm {grad_norm:.3f}{apart} '
                f'tok/s real {window["real"] / seconds:,.0f} padded {window["padded"] / seconds:,.0f} peak {peak:.1f}GiB '
                f'elapsed {time.time() - t0:,.0f}s eta {remaining / rate:,.0f}s', flush=True)
            window = {'nll': zeros, 'n': zeros, 'real': 0.0, 'padded': 0.0, 'time': time.time()}
        if n % hparams.eval_every == 0 or n == last:
            vals[n] = evaluate(task, val_docs)
            say(f'step {n} val {json.dumps(vals[n])}', flush=True)
        if hparams.keep_checkpoints and (n % hparams.save_every == 0 or n == last) and acc.is_main_process:
            path = run_dir / 'checkpoints' / f'step-{n:06d}'
            save(path, n, vals[n] if n in vals else None)
            torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'step': n}, path / 'state.pt')
            for old in checkpoints(run_dir)[:-hparams.keep_checkpoints]:
                assert old.parent == run_dir / 'checkpoints'
                shutil.rmtree(old)
        acc.wait_for_everyone()

    peak = all_max(torch.cuda.max_memory_allocated() / 2**30, device)
    if acc.is_main_process:
        if last == len(steps):
            save(run_dir / 'final', last, vals[last])
        summary = {'steps_run': last - start, 'first_step': start, 'last_step': last, 'plan_steps': len(steps), 'real_tokens': done['real'],
                   'padded_tokens': done['padded'], 'wall_seconds': time.time() - t0, 'train_seconds': done['train_seconds'],
                   'real_tokens_per_second': done['real'] / done['train_seconds'], 'padded_tokens_per_second': done['padded'] / done['train_seconds'],
                   'peak_gpu_memory_gib': peak, 'val': {str(k): v for k, v in vals.items()}, 'final_saved': last == len(steps)}
        (run_dir / ('summary.json' if start == 0 else f'summary-from-{start}.json')).write_text(json.dumps(summary, indent=1))
        say(json.dumps(summary, indent=1), flush=True)
    acc.wait_for_everyone()
    acc.end_training()
