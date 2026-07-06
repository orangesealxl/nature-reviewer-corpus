#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# OpenReviewer — Merge LoRA adapter into base model
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=openreviewer-merge
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

set -euo pipefail

PROJ=/projects/bgjc/cjiang1/OpenReviewer
BASE=$PROJ/models/Qwen3.5-35B-A3B
ADAPTER=$PROJ/checkpoints/phase2/v4-20260303-090821/checkpoint-114
OUTPUT=$PROJ/models/Qwen3.5-35B-A3B-finetuned-OpenReviewer

mkdir -p logs

CONDA_BASE=/u/cjiang1/miniforge3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate openreviewer

export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HOME=$PROJ/hf_cache

echo "======================================================================"
echo "OpenReviewer — LoRA Merge"
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Started : $(date)"
echo "----------------------------------------------------------------------"
echo "Base    : $BASE"
echo "Adapter : $ADAPTER"
echo "Output  : $OUTPUT"
echo "======================================================================"

python -c "
import torch
props = torch.cuda.get_device_properties(0)
print(f'GPU: {props.name}  {props.total_memory/1024**3:.1f} GB')
"

PYTHON=$CONDA_BASE/envs/openreviewer/bin/python

"$PYTHON" - <<'EOF'
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE    = os.environ["BASE"]
ADAPTER = os.environ["ADAPTER"]
OUTPUT  = os.environ["OUTPUT"]

print(f"[1/4] Loading tokenizer from {BASE}")
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)

print(f"[2/4] Loading base model in bfloat16 ...")
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

print(f"[3/4] Loading LoRA adapter from {ADAPTER}")
model = PeftModel.from_pretrained(model, ADAPTER)

print(f"[4/4] Merging adapter into base weights ...")
model = model.merge_and_unload()

print(f"Saving merged model to {OUTPUT} ...")
model.save_pretrained(OUTPUT, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT)

print("Done.")
EOF

echo ""
echo "======================================================================"
echo "Merge complete: $(date)"
echo "Model saved to: $OUTPUT"
ls -lh "$OUTPUT"
echo "======================================================================"
