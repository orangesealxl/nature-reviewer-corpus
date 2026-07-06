#!/bin/bash
# Debug launch script for gh152 - run directly on the compute node
# Usage: bash debug_launch.sh

PROJ=/projects/bgjc/cjiang1/OpenReviewer
LOG="$PROJ/logs/debug5_gh152.log"

source /u/cjiang1/miniforge3/etc/profile.d/conda.sh
conda activate openreviewer

echo "[$(date)] Launching swift sft debug run (4 GPU, 3 steps)..." | tee -a "$LOG"
echo "[$(date)] Model: Qwen3.5-35B-A3B (4-bit QLoRA)" | tee -a "$LOG"

# 4-GPU DDP — --mem=0 gives full node HBM3, no cgroup OOM risk.
NPROC_PER_NODE=4 \
MASTER_PORT=29500 \
swift sft \
    --config "$PROJ/agents/training/configs/phase2_qlora.yaml" \
    --model_type qwen3_moe \
    --model "$PROJ/models/Qwen3.5-35B-A3B" \
    --dataset "$PROJ/data/training/swift/train.jsonl" \
    --val_dataset "$PROJ/data/training/swift/val.jsonl" \
    --output_dir "$PROJ/checkpoints/phase2_debug" \
    --num_train_epochs 1 \
    --model_kwargs '{"enable_thinking": false}' \
    --max_steps 3 \
    >> "$LOG" 2>&1

EXIT_CODE=$?
echo "[$(date)] Process exited with code: $EXIT_CODE" | tee -a "$LOG"
