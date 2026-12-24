#!/usr/bin/env bash
set -euo pipefail

cd /home/johndpope/Documents/GitHub/Magenta-RT-3-LoRA
PY=/home/johndpope/Documents/GitHub/Magenta-RT-3-LoRA/.venv/bin/python

echo "=== PHASE 1: PREP (8 instruments, GPU SpectroStream + 10 CPU MusicCoCa workers) $(date -Is) ==="
"$PY" -u prep_newman.py --workers 10

echo "=== PHASE 2: TRAIN (rank 32, alpha 64, 3000 steps on RTX 5090) $(date -Is) ==="
"$PY" -u mrt_lora.py train data/thomas_newman runs/thomas_newman_r32 \
  --steps 3000 --rank 32 --alpha 64 --warmup 100 \
  --val-songs 12 --val-batches 24 --eval-every 200

echo "=== DONE $(date -Is) ==="
ls -lh runs/thomas_newman_r32/
