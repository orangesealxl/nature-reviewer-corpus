#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# OpenReviewer — Phase 2 V3 QLoRA Fine-tuning
# Cluster : NCSA DeltaAI  (aarch64 GH200)
# Account : bgjc-dtai-gh     Partition: ghx4
# GPUs    : 4× NVIDIA GH200 120GB (94.5 GB usable each)
#
# V3 changes vs V2:
#   - enable_thinking=True  (model learns to emit <think>CoT</think>)
#   - max_length=32768      (V3 samples are longer due to CoT)
#   - Dataset: V3 Parquet → JSONL (natcomms_thinking_*.parquet)
#   - Val set: 1000 samples (fixed from V2's empty val)
#
# Usage:
#   sbatch submit_phase2_v3.slurm               # full 3-epoch run
#   sbatch --export=ALL,EPOCHS=1 submit_phase2_v3.slurm   # smoke test
#   sbatch --export=ALL,MAX_SAMPLES=200 submit_phase2_v3.slurm
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=openreviewer-v3
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=/projects/bgjc/cjiang1/OpenReviewer/v3/logs/slurm_%j.out
#SBATCH --error=/projects/bgjc/cjiang1/OpenReviewer/v3/logs/slurm_%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJ=/projects/bgjc/cjiang1/OpenReviewer
MODEL=$PROJ/models/Qwen3.5-35B-A3B
PARQUET_DIR=$PROJ/v3/data/dataset
SWIFT_DIR=$PROJ/v3/data/training/swift
OUTPUT=$PROJ/v3/checkpoints/phase2
LOGDIR=$PROJ/v3/logs/phase2
CONFIG=$PROJ/agents/training/configs/phase2_qlora_v3.yaml

EPOCHS=${EPOCHS:-3}
MAX_SAMPLES=${MAX_SAMPLES:-0}
RESUME=${RESUME:-""}

mkdir -p "$OUTPUT" "$LOGDIR" "$PROJ/v3/logs"

# ── Environment ───────────────────────────────────────────────────────────────
CONDA_BASE=/u/cjiang1/miniforge3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate openreviewer

# GH200 unified memory: allow PyTorch to reclaim fragmented reserved memory
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:512"
# Single-node GH200: NVLink only, no network fabric
export NCCL_NET_PLUGIN=none
# Liger LCE patch: forces skip_logits=True during eval to prevent ~15 GiB OOM
export PYTHONPATH="$PROJ/v3/patches:${PYTHONPATH:-}"
# GH200 UMA: disabled — debug run slurm_2068755 confirmed stable at 93.4 GiB without UMA
export GH200_UMA_DISABLED=1
# Triton kernel cache per job to avoid inter-job conflicts
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}

echo "======================================================================"
echo "OpenReviewer Phase 2 V3 — QLoRA Fine-tuning (enable_thinking=True)"
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Started : $(date)"
echo "----------------------------------------------------------------------"
echo "Model   : $MODEL"
echo "Data    : $SWIFT_DIR"
echo "Output  : $OUTPUT"
echo "Epochs  : $EPOCHS"
echo "----------------------------------------------------------------------"

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ ! -d "$MODEL" ]; then
    echo "ERROR: Model not found: $MODEL" >&2; exit 1
fi
if [ ! -f "$PARQUET_DIR/natcomms_thinking_train.parquet" ]; then
    echo "ERROR: V3 Parquet dataset not found in $PARQUET_DIR" >&2
    echo "  Run Stage 8 first: python run.py stage8" >&2; exit 1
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

# ── Convert V3 Parquet → MS-SWIFT JSONL ───────────────────────────────────────
echo ""
echo "Converting V3 Parquet to MS-SWIFT JSONL format..."
python "$PROJ/agents/training/prepare_dataset_v3.py" \
    --parquet-dir "$PARQUET_DIR" \
    --output-dir  "$SWIFT_DIR"

if [ ! -f "$SWIFT_DIR/train.jsonl" ] || [ ! -f "$SWIFT_DIR/val.jsonl" ]; then
    echo "ERROR: JSONL conversion failed" >&2; exit 1
fi
echo "Dataset ready: $(wc -l < "$SWIFT_DIR/train.jsonl") train, $(wc -l < "$SWIFT_DIR/val.jsonl") val samples"

# ── Optional: limit samples for pilot ─────────────────────────────────────────
EXTRA_ARGS=""
if [ "$MAX_SAMPLES" -gt 0 ]; then
    MAX_STEPS=$(( MAX_SAMPLES / 32 + 1 ))
    EXTRA_ARGS="--max_steps $MAX_STEPS"
    echo "Pilot mode: MAX_SAMPLES=$MAX_SAMPLES → max_steps=$MAX_STEPS"
fi
if [ -n "$RESUME" ]; then
    if [ "$RESUME" = "latest" ]; then
        # auto-detect latest checkpoint in output dir
        CKPT=$(ls -td "$OUTPUT"/checkpoint-* 2>/dev/null | head -1)
        if [ -z "$CKPT" ]; then
            echo "ERROR: No checkpoint found in $OUTPUT, cannot resume" >&2; exit 1
        fi
    else
        CKPT="$RESUME"
    fi
    echo "Resuming from checkpoint: $CKPT"
    EXTRA_ARGS="$EXTRA_ARGS --resume_from_checkpoint $CKPT"
fi

# ── Launch training ────────────────────────────────────────────────────────────
echo ""
echo "Launching: NPROC_PER_NODE=4 swift sft (DDP, QLoRA, enable_thinking=True)..."
echo "======================================================================"

NPROC_PER_NODE=4 \
MASTER_PORT=29500 \
swift sft \
    --config "$CONFIG" \
    --model_type qwen3_moe \
    --model "$MODEL" \
    --dataset "$SWIFT_DIR/train.jsonl" \
    --val_dataset "$SWIFT_DIR/val.jsonl" \
    --output_dir "$OUTPUT" \
    --logging_dir "$LOGDIR" \
    --num_train_epochs "$EPOCHS" \
    --model_kwargs '{"enable_thinking": true}' \
    $EXTRA_ARGS

echo ""
echo "======================================================================"
echo "Training complete: $(date)"
echo "Checkpoint: $OUTPUT"
ls -lth "$OUTPUT" | head -5
echo "======================================================================"
