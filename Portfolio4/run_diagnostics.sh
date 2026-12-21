#!/usr/bin/env bash
# AI-generated - GLM 5.3
# Week-2 gap diagnostics for the E task: rescale rules and batch sizes.
set -e
PY=.venv/bin/python
cd "$(dirname "$0")"

# controlled learning-rate diagnostic (the first gap check)
for opt in adamw c-adamw; do
  $PY experiments/train_fashion_mnist.py --optimizer "$opt" --seed 42 \
    --lr 3e-4 --out-dir outputs/e1_lr_sweep
done

# mask-only (alpha = 1) and the paper's Alg-2 rescale, both at batch 32
for opt in c-adamw-maskonly c-adamw-alg2; do
  $PY experiments/train_fashion_mnist.py --optimizer "$opt" --seed 42 \
    --out-dir outputs/e2_diagnostics
done

# batch-size sweep at lr 1e-3
for b in 128 512; do
  for opt in adamw c-adamw; do
    $PY experiments/train_fashion_mnist.py --optimizer "$opt" --seed 42 \
      --batch-size "$b" --out-dir "outputs/e2_diagnostics/batch$b"
  done
done

$PY experiments/plot_e2.py
