#!/usr/bin/env bash
# The released models' training recipe, end to end, on one machine with one or more GPUs (README.md, "Training").
#
#   scripts/train.sh <small|medium|large> <work dir> [smoke]
#
# Steps (each leaves <work dir>/<step>.done and is skipped when the script runs again):
#   data    download the six public datasets' training splits and build train/val rows (expand_extract.data)
#   joint   one LoRA + the heads on both losses, one epoch (expand_extract.train.joint)
#   label   the joint model's own greedy answers on every training and validation row (expand_extract.train.label)
#   targets rows with those answers as gold for the heads (expand_extract.train.writer_targets)
#   heads   the heads alone on them, the LoRA frozen and checked bit for bit (expand_extract.train.heads)
# The model to use is <work dir>/heads/final: `expand-extract evaluate --model <base> --weights <work dir>/heads/final ...`.
#
# GPUS (default: all visible, e.g. GPUS=0,1): the GPUs to use. `smoke` builds a few hundred rows and trains a few steps:
# a check that the pipeline runs, not a model.
set -euo pipefail
base=$1 work=$2 smoke=${3:-}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
IFS=, read -ra gpus <<< "$GPUS"
mkdir -p "$work"
data=$work/data runs=$work
build_args=() joint_args=() heads_args=()
if [[ $smoke == smoke ]]; then
  build_args=(--max_documents_per_source 60 --synth_n 60)
  # a whole (short) epoch, so that final/ is written; the gradient probe on every other step
  joint_args=(--hparams.eval_every 4 --hparams.warmup_steps 1 --hparams.probe_every 2 --hparams.keep_checkpoints 0)
  heads_args=(--hparams.eval_every 4 --hparams.warmup_steps 0 --hparams.micro_per_step 2)
fi
step_done() { [[ -e $work/$1.done ]] && echo "$(date -u) $1: done before, skipped"; }
torchrun_() { torchrun --standalone --nproc_per_node ${#gpus[@]} "$@"; }

step_done data || {
  python -m expand_extract.data.download --root "$work/raw"
  python -m expand_extract.data.build --raw "$work/raw" --out "$data" "${build_args[@]}"
  touch "$work/data.done"; }

step_done joint || {
  CUDA_VISIBLE_DEVICES=$GPUS torchrun_ -m expand_extract.train.joint --train "$data/train.jsonl.gz" --val "$data/val.jsonl.gz" --base "$base" \
    --run_dir "$runs/joint" "${joint_args[@]}"
  touch "$work/joint.done"; }

step_done label || {
  pids=()
  for i in "${!gpus[@]}"; do
    (CUDA_VISIBLE_DEVICES=${gpus[$i]} python -m expand_extract.train.label --rows "$data/val.jsonl.gz" --model_dir "$runs/joint/final" --base "$base" \
       --out "$runs/labels/val-$i" --shard "$i" --shards "${#gpus[@]}" &&
     CUDA_VISIBLE_DEVICES=${gpus[$i]} python -m expand_extract.train.label --rows "$data/train.jsonl.gz" --model_dir "$runs/joint/final" --base "$base" \
       --out "$runs/labels/train-$i" --shard "$i" --shards "${#gpus[@]}") &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  touch "$work/label.done"; }

step_done targets || {
  for part in train val; do
    labels=$(ls "$runs"/labels/$part-*/results.jsonl | paste -sd, -)
    python -m expand_extract.train.writer_targets --rows "$data/$part.jsonl.gz" --labels "[$labels]" --tokenizer "$runs/joint/final" \
      --out "$runs/heads-data/$part.jsonl.gz"
  done
  touch "$work/targets.done"; }

step_done heads || {
  CUDA_VISIBLE_DEVICES=$GPUS torchrun_ -m expand_extract.train.heads --train "$runs/heads-data/train.jsonl.gz" --val "$runs/heads-data/val.jsonl.gz" \
    --base "$base" --run_dir "$runs/heads" --init_from "$runs/joint/final" "${heads_args[@]}"
  touch "$work/heads.done"; }
echo "$(date -u) done: $runs/heads/final"
