#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# OpenReviewer — Phase 2 Evaluation
# Cluster : NCSA DeltaAI  (aarch64 GH200)
# Account : bgjc-dtai-gh     Partition: ghx4
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=openreviewer-eval
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJ=/projects/bgjc/cjiang1/OpenReviewer
MODEL=$PROJ/models/Qwen3.5-35B-A3B
ADAPTER=$PROJ/checkpoints/phase2/v4-20260303-090821/checkpoint-114
DATA=$PROJ/data/training/swift/val.jsonl
OUTPUT=$PROJ/eval/phase2
N_SAMPLES=${N_SAMPLES:-20}

mkdir -p "$OUTPUT" logs

# ── Environment ───────────────────────────────────────────────────────────────
CONDA_BASE=/u/cjiang1/miniforge3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate openreviewer

export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HOME=$PROJ/hf_cache

echo "======================================================================"
echo "OpenReviewer Phase 2 — Evaluation"
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Started : $(date)"
echo "----------------------------------------------------------------------"
echo "Model   : $MODEL"
echo "Adapter : $ADAPTER"
echo "Data    : $DATA"
echo "Output  : $OUTPUT"
echo "Samples : $N_SAMPLES"
echo "======================================================================"

python -c "
import torch
n = torch.cuda.device_count()
print(f'GPUs available: {n}')
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    total = props.total_memory / 1024**3
    print(f'  GPU {i}: {props.name}  {total:.1f} GB')
"

cd "$PROJ"
PYTHON=/u/cjiang1/miniforge3/envs/openreviewer/bin/python
"$PYTHON" -m agents.training.evaluate \
    --model   "$MODEL" \
    --adapter "$ADAPTER" \
    --data    "$DATA" \
    --output  "$OUTPUT" \
    --n-samples "$N_SAMPLES" \
    --max-new-tokens 1024

echo ""
echo "======================================================================"
echo "Evaluation complete: $(date)"
echo "Results saved to: $OUTPUT"
ls -lh "$OUTPUT"
echo "======================================================================"
