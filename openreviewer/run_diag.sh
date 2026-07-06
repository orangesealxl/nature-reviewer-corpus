#!/bin/bash
# Run diagnostic model loading test on gh152
PROJ=/projects/bgjc/cjiang1/OpenReviewer
LOG="$PROJ/logs/diag_load2.log"

source /u/cjiang1/miniforge3/etc/profile.d/conda.sh
conda activate openreviewer

echo "=== Diagnostic Model Load Test ===" | tee "$LOG"
echo "Date: $(date)" | tee -a "$LOG"
echo "" | tee -a "$LOG"

/u/cjiang1/miniforge3/envs/openreviewer/bin/python3.11 \
    "$PROJ/diag_load.py" \
    >> "$LOG" 2>&1

EXIT_CODE=$?
echo "" | tee -a "$LOG"
echo "=== Exit code: $EXIT_CODE ===" | tee -a "$LOG"
echo "=== Done: $(date) ===" | tee -a "$LOG"
