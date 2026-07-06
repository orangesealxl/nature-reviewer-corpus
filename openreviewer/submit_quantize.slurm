#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# OpenReviewer — Convert merged model to GGUF Q4_K_M for Mac deployment
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=openreviewer-quantize
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

set -euo pipefail

PROJ=/projects/bgjc/cjiang1/OpenReviewer
MERGED=$PROJ/models/Qwen3.5-35B-A3B-finetuned-OpenReviewer
LLAMA_CPP=/projects/bgjc/cjiang1/llama.cpp
F16_GGUF=$PROJ/models/OpenReviewer-F16.gguf           # 中间文件，完成后删除
Q4_GGUF=$PROJ/models/OpenReviewer-Q4_K_M.gguf         # 最终交付文件

PYTHON=/u/cjiang1/miniforge3/envs/openreviewer/bin/python
PIP=/u/cjiang1/miniforge3/envs/openreviewer/bin/pip

mkdir -p logs

echo "======================================================================"
echo "OpenReviewer — GGUF Q4_K_M Quantization"
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Started : $(date)"
echo "----------------------------------------------------------------------"
echo "Merged model : $MERGED"
echo "Output       : $Q4_GGUF"
echo "======================================================================"

# ── 磁盘空间检查 ──────────────────────────────────────────────────────────────
FREE_GB=$(df /projects | awk 'NR==2 {printf "%.0f", $4/1024/1024}')
echo "Available disk: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 90 ]; then
    echo "ERROR: 磁盘空间不足（需要至少 90GB，当前可用 ${FREE_GB}GB）"
    exit 1
fi

# ── 验证 merged 模型存在 ───────────────────────────────────────────────────────
if [ ! -f "$MERGED/config.json" ]; then
    echo "ERROR: Merged model not found at $MERGED"
    exit 1
fi

# ── Step 1：克隆 llama.cpp ───────────────────────────────────────────────────
echo ""
echo "[1/4] Cloning llama.cpp ..."
if [ ! -d "$LLAMA_CPP" ]; then
    git clone https://github.com/ggerganov/llama.cpp "$LLAMA_CPP" --depth=1
else
    echo "  llama.cpp already cloned, pulling latest ..."
    git -C "$LLAMA_CPP" stash --include-untracked 2>/dev/null || true
    git -C "$LLAMA_CPP" pull --ff-only
fi

# ── Step 2：编译 llama-quantize（CPU build，不需要 CUDA）──────────────────────
echo ""
echo "[2/4] Building llama-quantize ..."

# Fix Cray PE compiler wrapper conflict: CXX=CC confuses CMake
unset CC CXX FC F77 F90
export CC=gcc
export CXX=g++

cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" \
    -DGGML_CUDA=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF
cmake --build "$LLAMA_CPP/build" --config Release -j32 --target llama-quantize

QUANTIZE_BIN="$LLAMA_CPP/build/bin/llama-quantize"
echo "  Built: $QUANTIZE_BIN"

# ── 安装 Python 依赖（convert 脚本需要）─────────────────────────────────────
$PIP install --quiet gguf sentencepiece protobuf

# ── Step 3：转换为 F16 GGUF（中间格式）───────────────────────────────────────
echo ""
echo "[3/4] Converting to F16 GGUF ..."
echo "  Input : $MERGED"
echo "  Output: $F16_GGUF"

$PYTHON "$LLAMA_CPP/convert_hf_to_gguf.py" \
    "$MERGED" \
    --outfile "$F16_GGUF" \
    --outtype f16

echo "  F16 GGUF size: $(du -sh $F16_GGUF | cut -f1)"

# ── Step 4：量化 F16 → Q4_K_M ─────────────────────────────────────────────
echo ""
echo "[4/4] Quantizing F16 → Q4_K_M ..."
echo "  Input : $F16_GGUF"
echo "  Output: $Q4_GGUF"

"$QUANTIZE_BIN" "$F16_GGUF" "$Q4_GGUF" Q4_K_M

echo "  Q4_K_M GGUF size: $(du -sh $Q4_GGUF | cut -f1)"

# ── 删除 F16 中间文件（释放 ~67GB）────────────────────────────────────────────
echo ""
echo "Removing F16 intermediate file to free disk space ..."
rm -f "$F16_GGUF"
echo "  Freed ~67GB."

# ── 完成 ───────────────────────────────────────────────────────────────────
FREE_AFTER=$(df /projects | awk 'NR==2 {printf "%.0f", $4/1024/1024}')
echo ""
echo "======================================================================"
echo "Quantization complete: $(date)"
echo "Output file  : $Q4_GGUF"
echo "File size    : $(du -sh $Q4_GGUF | cut -f1)"
echo "Disk free    : ${FREE_AFTER} GB"
echo ""
echo "Mac deployment:"
echo "  # Download:"
echo "  scp cjiang1@dt-login.delta.ncsa.illinois.edu:$Q4_GGUF ~/Downloads/"
echo ""
echo "  # Run with Ollama:"
echo "  echo 'FROM ~/Downloads/OpenReviewer-Q4_K_M.gguf' > Modelfile"
echo "  ollama create openreviewer -f Modelfile"
echo "  ollama run openreviewer"
echo "======================================================================"
