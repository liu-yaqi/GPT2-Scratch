#!/bin/bash
# GPT-2 124M training on FineWeb-Edu (sharded .bin)
# Usage: bash train_gpt2_124m.sh

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

ulimit -n 65535

python train.py \
    --train-data-path   data/edu_fineweb100B \
    --valid-data-path   data/edu_fineweb100B \
    --data-dtype        uint16 \
    --vocab-size        50304 \
    --d-model           768 \
    --num-heads         12 \
    --d-ff              2048 \
    --num-layers        12 \
    --max-seq-len       1024 \
    --context-length    1024 \
    --theta-base        10000.0 \
    --rms-eps           1e-5 \
    --learning-rate     6e-4 \
    --min-learning-rate 6e-5 \
    --warmup-steps      2000 \
    --cosine-cycle-steps 290000 \
    --beta1             0.9 \
    --beta2             0.95 \
    --adam-eps          1e-8 \
    --weight-decay      0.1 \
    --max-grad-norm     1.0 \
    --batch-size        16 \
    --train-steps       305176 \
    --eval-interval     1500 \
    --eval-steps        100 \
    --eval-gen-interval 4000 \
    --log-interval      100 \
    --device            cuda \
    --seed              2027 \
    --checkpoint-dir    logs \
    --run-name          gpt2-124m \
    --wandb-project     gpt-scratch \
    --num-workers 8 
    # --flash-attn  
    # --resume-from /hy-tmp/GPT2/logs/11-12-12-10-41-gpt2-124m/last.pt
