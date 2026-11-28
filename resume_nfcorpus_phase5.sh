#!/usr/bin/env bash
set -euo pipefail

DATASET="nfcorpus"
LOG_FILE="results/${DATASET}_pipeline.log"

mkdir -p results

exec > >(tee -a "$LOG_FILE") 2>&1

echo
echo "============================================================"
echo "RESUMING NFCorpus pipeline from Phase 5"
echo "============================================================"
echo "Started: $(date)"

for K in 5 10 20; do
    echo
    echo "============================================================"
    echo "Phase 5 — Robustness prediction, k=${K}"
    echo "============================================================"

    python src/phase5_robustness_prediction.py \
        --dataset "$DATASET" \
        --k "$K"
done

echo
echo "============================================================"
echo "NFCorpus PHASE 5 COMPLETE"
echo "============================================================"
echo "Finished: $(date)"
echo
echo "Outputs:"
echo "  results/phase5/${DATASET}/k5/"
echo "  results/phase5/${DATASET}/k10/"
echo "  results/phase5/${DATASET}/k20/"
echo
echo "Full combined log:"
echo "  $LOG_FILE"
