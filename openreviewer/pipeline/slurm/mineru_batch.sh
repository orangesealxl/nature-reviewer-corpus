#!/bin/bash
#SBATCH --job-name=mineru_batch
#SBATCH --account=bgjc
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=A40:1
#SBATCH --time=08:00:00
#SBATCH --output=%j_mineru.log
#SBATCH --error=%j_mineru.err

# ── Environment ──────────────────────────────────────────────────────────
module load anaconda3/23.9.0
conda activate mineru

# MANIFEST_PATH and OUTPUT_BASE passed via --export from sbatch command
: "${MANIFEST_PATH:?MANIFEST_PATH not set}"
: "${OUTPUT_BASE:?OUTPUT_BASE not set}"

echo "[$(date)] Starting MinerU batch conversion"
echo "Manifest: $MANIFEST_PATH"
echo "Output base: $OUTPUT_BASE"

# ── Python batch runner ───────────────────────────────────────────────────
python - <<'PYEOF'
import json
import os
import subprocess
import sys
from pathlib import Path

manifest_path = os.environ["MANIFEST_PATH"]
output_base = os.environ["OUTPUT_BASE"]

with open(manifest_path) as f:
    manifest = json.load(f)

print(f"Processing {len(manifest)} PDFs")
success = 0
fail = 0

for entry in manifest:
    doi = entry["doi"]
    article_id = entry["article_id"]
    pdf_path = entry["pdf_path"]
    out_dir = Path(output_base) / article_id

    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already done
    md_file = out_dir / f"{article_id}.md"
    if md_file.exists() and md_file.stat().st_size > 100:
        print(f"[SKIP] {article_id} already converted")
        success += 1
        continue

    if not Path(pdf_path).exists():
        print(f"[FAIL] {article_id}: PDF not found at {pdf_path}")
        fail += 1
        continue

    try:
        result = subprocess.run(
            ["magic-pdf", "-p", pdf_path, "-o", str(out_dir), "-m", "auto"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode == 0:
            print(f"[OK]   {article_id}")
            success += 1
        else:
            print(f"[FAIL] {article_id}: {result.stderr[-200:]}")
            fail += 1
    except subprocess.TimeoutExpired:
        print(f"[FAIL] {article_id}: timeout (300s)")
        fail += 1
    except Exception as e:
        print(f"[FAIL] {article_id}: {e}")
        fail += 1

print(f"\nDone: {success} success, {fail} failed")
PYEOF

echo "[$(date)] MinerU batch complete"
