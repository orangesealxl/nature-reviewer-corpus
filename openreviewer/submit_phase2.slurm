#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# OpenReviewer — Phase 2 QLoRA Fine-tuning
# Cluster : NCSA DeltaAI  (aarch64 GH200)
# Account : bgjc-dtai-gh     Partition: ghx4
# GPUs    : 4× NVIDIA GH200 120GB (94.5 GB usable each)
#
# Usage:
#   sbatch submit_phase2.slurm               # full 3-epoch run
#   sbatch --export=ALL,EPOCHS=1 submit_phase2.slurm   # smoke test (1 epoch)
#   sbatch --export=ALL,MAX_SAMPLES=200 submit_phase2.slurm  # 200-sample pilot
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=openreviewer-phase2
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=0                     # request all node memory
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# ── Fail fast on any error ────────────────────────────────────────────────────
set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJ=/projects/bgjc/cjiang1/OpenReviewer
MODEL=$PROJ/models/Qwen3.5-35B-A3B
DATA=$PROJ/data/training/swift
OUTPUT=$PROJ/checkpoints/phase2
LOGDIR=$PROJ/logs/phase2
CONFIG=$PROJ/agents/training/configs/phase2_qlora.yaml
DS_CONFIG=$PROJ/agents/training/configs/ds_zero2.json

# Override via sbatch --export (optional)
EPOCHS=${EPOCHS:-3}
MAX_SAMPLES=${MAX_SAMPLES:-0}   # 0 = use full dataset

mkdir -p "$OUTPUT" "$LOGDIR" logs

# ── Environment ───────────────────────────────────────────────────────────────
CONDA_BASE=/u/cjiang1/miniforge3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate openreviewer

# Allow PyTorch to reclaim fragmented reserved-but-unallocated GPU memory.
# Fixes: "Tried to allocate X GiB … Y GiB reserved but unallocated"
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Single-node GH200: GPUs communicate via NVLink — no network fabric plugin needed.
export NCCL_NET_PLUGIN=none

echo "======================================================================"
echo "OpenReviewer Phase 2 — QLoRA Fine-tuning"
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Started : $(date)"
echo "----------------------------------------------------------------------"
echo "Model   : $MODEL"
echo "Data    : $DATA"
echo "Output  : $OUTPUT"
echo "Epochs  : $EPOCHS"
echo "----------------------------------------------------------------------"

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ ! -d "$MODEL" ]; then
    echo "ERROR: Model directory not found: $MODEL" >&2
    exit 1
fi
if [ ! -f "$DATA/train.jsonl" ] || [ ! -f "$DATA/val.jsonl" ]; then
    echo "ERROR: Swift-format data not found in $DATA" >&2
    echo "  Run: python -m agents.training.prepare_dataset" >&2
    exit 1
fi

python -c "
import torch
n = torch.cuda.device_count()
print(f'GPUs available: {n}')
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    total = props.total_memory / 1024**3
    print(f'  GPU {i}: {props.name}  {total:.1f} GB')
assert n == 4, f'Expected 4 GPUs, got {n}'
"

# ── Verify transformers version (must be ≥ 4.58.0 for Qwen3.5) ───────────────
python -c "
import transformers
from packaging.version import Version
v = Version(transformers.__version__)
if v < Version('4.58.0'):
    print(f'WARNING: transformers {v} may not support Qwen3.5-35B-A3B. '
          'Run: pip install \"transformers>=4.58.0\"')
else:
    print(f'transformers {v} ✓')
"

# ── Build training command ─────────────────────────────────────────────────────
# MAX_SAMPLES: if non-zero, pass --max_steps to approximate sample limit
# (effective batch = 4 GPUs × 1 × 8 accum = 32; steps = samples / 32)
EXTRA_ARGS=""
if [ "$MAX_SAMPLES" -gt 0 ]; then
    MAX_STEPS=$(( MAX_SAMPLES / 32 + 1 ))
    EXTRA_ARGS="--max_steps $MAX_STEPS"
    echo "Pilot mode: MAX_SAMPLES=$MAX_SAMPLES → max_steps=$MAX_STEPS"
fi

# ── Launch training (4-GPU DDP via MS-SWIFT's NPROC_PER_NODE) ─────────────────
# NOTE: DeepSpeed ZeRO-2/3 is NOT compatible with bitsandbytes 4-bit QLoRA
# (Linear4bit layers cannot be sharded). With QLoRA the 4-bit model fits
# on each GH200 (~17.5 GB), so plain DDP is correct and sufficient.
echo ""
echo "Launching: NPROC_PER_NODE=4 swift sft (DDP, no DeepSpeed) ..."
echo "======================================================================"

NPROC_PER_NODE=4 \
MASTER_PORT=29500 \
swift sft \
    --config "$CONFIG" \
    --model_type qwen3_moe \
    --model "$MODEL" \
    --dataset "$DATA/train.jsonl" \
    --val_dataset "$DATA/val.jsonl" \
    --output_dir "$OUTPUT" \
    --logging_dir "$LOGDIR" \
    --num_train_epochs "$EPOCHS" \
    --model_kwargs '{"enable_thinking": false}' \
    $EXTRA_ARGS

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Training complete: $(date)"
echo "Checkpoint saved to: $OUTPUT"
echo "Latest checkpoint:"
ls -lth "$OUTPUT" | head -5
echo "======================================================================"
