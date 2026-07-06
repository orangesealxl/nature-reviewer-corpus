#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# setup_env.sh — DeltaAI environment validation for OpenReviewer
#
# Checks that the conda environment, model, training data, and GPU are all
# ready before submitting the training job.
#
# Usage (on DeltaAI login or compute node):
#   bash setup_env.sh
#   bash setup_env.sh --prepare-data   # also run prepare_dataset.py
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

PREPARE_DATA=false
for arg in "$@"; do
    if [ "$arg" = "--prepare-data" ]; then PREPARE_DATA=true; fi
done

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJ=/projects/bgjc/cjiang1/OpenReviewer
MODEL=$PROJ/models/Qwen3.5-35B-A3B
DATA_RAW=$PROJ/data/training
DATA_SWIFT=$PROJ/data/training/swift
CONDA_BASE=/u/cjiang1/miniforge3

PASS=0
FAIL=0

check_ok()  { echo "  [OK]  $1"; PASS=$((PASS+1)); }
check_warn(){ echo "  [WARN] $1"; }
check_fail(){ echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

echo "======================================================================"
echo "  OpenReviewer — DeltaAI Environment Validation"
echo "  $(date)"
echo "======================================================================"

# ── 1. Conda environment ──────────────────────────────────────────────────────
echo ""
echo "── Conda environment ───────────────────────────────────────────────────"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate openreviewer 2>/dev/null && check_ok "conda activate openreviewer" || check_fail "conda activate openreviewer"
else
    check_fail "Conda not found at $CONDA_BASE"
fi

# ── 2. Python package versions ────────────────────────────────────────────────
echo ""
echo "── Python package versions ─────────────────────────────────────────────"
python - <<'PYEOF'
import sys
print(f"Python: {sys.version}")

packages = {
    "torch": "2.0.0",
    "transformers": "4.58.0",
    "swift": "3.0.0",
    "bitsandbytes": "0.40.0",
    "peft": "0.0.0",
}

from packaging.version import Version
all_ok = True
for pkg, min_ver in packages.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        ok = Version(str(ver)) >= Version(min_ver)
        status = "OK  " if ok else "WARN"
        print(f"  [{status}] {pkg}: {ver}  (min {min_ver})")
        if not ok:
            all_ok = False
    except ImportError:
        print(f"  [FAIL] {pkg}: not installed")
        all_ok = False

import torch
cuda_ok = torch.cuda.is_available()
gpu_count = torch.cuda.device_count()
print(f"  [{'OK  ' if cuda_ok else 'FAIL'}] CUDA available: {cuda_ok}")
print(f"  [{'OK  ' if gpu_count >= 1 else 'FAIL'}] GPU count: {gpu_count}")
for i in range(gpu_count):
    props = torch.cuda.get_device_properties(i)
    mem = props.total_memory / 1024**3
    print(f"         GPU {i}: {props.name}  {mem:.1f} GB")
PYEOF

# ── 3. Model files ────────────────────────────────────────────────────────────
echo ""
echo "── Model files ─────────────────────────────────────────────────────────"
if [ -d "$MODEL" ]; then
    config_ok=false
    [ -f "$MODEL/config.json" ] && config_ok=true
    tok_ok=false
    [ -f "$MODEL/tokenizer.json" ] || [ -f "$MODEL/tokenizer_config.json" ] && tok_ok=true
    weights=$(find "$MODEL" -name "*.safetensors" 2>/dev/null | wc -l)

    $config_ok && check_ok "config.json found" || check_fail "config.json missing"
    $tok_ok    && check_ok "tokenizer found"   || check_fail "tokenizer missing"
    [ "$weights" -gt 0 ] && check_ok "$weights safetensor shard(s) found" \
                         || check_fail "No .safetensors files found"

    size=$(du -sh "$MODEL" 2>/dev/null | cut -f1)
    echo "  Model size: $size"
else
    check_fail "Model directory not found: $MODEL"
fi

# ── 4. Raw training data ───────────────────────────────────────────────────────
echo ""
echo "── Training data (source) ──────────────────────────────────────────────"
for f in single_round_train single_round_val multi_round_train multi_round_val; do
    path="$DATA_RAW/${f}.jsonl"
    if [ -f "$path" ]; then
        n=$(wc -l < "$path")
        check_ok "$f.jsonl  ($n samples)"
    else
        check_fail "$f.jsonl not found"
    fi
done

# ── 5. MS-SWIFT format data ───────────────────────────────────────────────────
echo ""
echo "── Training data (MS-SWIFT format) ────────────────────────────────────"
if [ -f "$DATA_SWIFT/train.jsonl" ] && [ -f "$DATA_SWIFT/val.jsonl" ]; then
    n_train=$(wc -l < "$DATA_SWIFT/train.jsonl")
    n_val=$(wc -l < "$DATA_SWIFT/val.jsonl")
    check_ok "train.jsonl ($n_train samples)"
    check_ok "val.jsonl   ($n_val samples)"
else
    check_warn "Swift-format data not found — will run prepare_dataset.py"
    if [ "$PREPARE_DATA" = true ]; then
        echo "  Running prepare_dataset.py …"
        cd "$PROJ"
        python -m agents.training.prepare_dataset \
            --data-dir "$DATA_RAW" \
            --output-dir "$DATA_SWIFT"
        check_ok "prepare_dataset.py complete"
    else
        echo "  Run:  bash setup_env.sh --prepare-data"
        echo "  Or :  python -m agents.training.prepare_dataset"
    fi
fi

# ── 6. Disk space ─────────────────────────────────────────────────────────────
echo ""
echo "── Storage ─────────────────────────────────────────────────────────────"
df -h "$PROJ" | tail -1 | awk '{printf "  Project dir: %s used / %s total  (%s avail)\n", $3, $2, $4}'

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "  PASS: $PASS   FAIL: $FAIL"
if [ "$FAIL" -eq 0 ]; then
    echo "  ✓ Environment ready.  Submit training job with:"
    echo "    sbatch submit_phase2.slurm"
else
    echo "  ✗ Fix the FAIL items above before submitting."
fi
echo "======================================================================"
