#!/bin/bash
# Batch PRF URL validator for Nature Communications DOIs
# Usage: bash validate_prf.sh [start_idx] [batch_size]

WORKDIR="/opt/data/workspace/projects/ai-agents/reviewer-corpus"
CSV="$WORKDIR/nature-physics-optics_comm_source_index.csv"
RESULT="$WORKDIR/prf_validation_results.csv"
LOG="$WORKDIR/prf_validation.log"

# Create temp working dir
TMPDIR=$(mktemp -d /tmp/prf_validate.XXXXXX)
echo "Working dir: $TMPDIR"

START=${1:-1}
BATCH_SIZE=${2:-100}

# Extract DOIs and generate PRF URLs
tail -n +$START "$CSV" | head -$BATCH_SIZE | while IFS=',' read -r doi title journal volume year month day pages doi_url keywords; do
    doi=$(echo "$doi" | tr -d '"')
    title=$(echo "$title" | tr -d '"')
    
    # Nature Comm PRF URL pattern
    prf_url="https://content.nature.com/articles/${doi}/peer-review"
    
    # HEAD request with timeout
    http_code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 --retry 1 "$prf_url" 2>>$LOG)
    
    if [ "$http_code" = "200" ]; then
        echo "$doi,$title,$prf_url,$http_code,Y"
    elif [ "$http_code" = "404" ] || [ "$http_code" = "000" ]; then
        echo "$doi,$title,$prf_url,$http_code,N"
    else
        echo "$doi,$title,$prf_url,$http_code,?"
    fi
    
    sleep 0.1  # rate limiting
done
