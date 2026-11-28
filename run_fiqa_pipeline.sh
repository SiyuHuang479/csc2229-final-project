#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CSC2229 — FiQA End-to-End Pipeline
#
# Runs:
#   Phase 1A: GTR embedding generation
#   Phase 1B: clean retrieval
#   Phase 2 : query geometry
#   Phase 3 : Gaussian-noise Monte Carlo
#   Phase 5 : robustness prediction for k = 5, 10, 20
#
# All stdout/stderr is saved to:
#   results/fiqa_pipeline.log
#
# Safety:
#   Aborts before running if root filesystem has < 10 GB free.
# ============================================================

DATASET="fiqa"
LOG_FILE="results/${DATASET}_pipeline.log"
MIN_FREE_GB=10

mkdir -p results

# ------------------------------------------------------------
# Preflight: disk-space check
# ------------------------------------------------------------

FREE_KB=$(df -Pk / | awk 'NR==2 {print $4}')
FREE_GB=$((FREE_KB / 1024 / 1024))

echo "============================================================"
echo "CSC2229 FiQA pipeline preflight"
echo "============================================================"
echo "Available disk space on /: ${FREE_GB} GB"
echo "Required minimum:          ${MIN_FREE_GB} GB"

if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo
    echo "ERROR: Not enough free disk space."
    echo "Please free at least ${MIN_FREE_GB} GB before running FiQA."
    exit 1
fi

echo "Disk-space check passed."

# Start a fresh FiQA log.
: > "$LOG_FILE"

# Mirror stdout + stderr into one log file.
exec > >(tee -a "$LOG_FILE") 2>&1

echo
echo "============================================================"
echo "CSC2229 FiQA pipeline"
echo "============================================================"
echo "Dataset: $DATASET"
echo "Started: $(date)"
echo "Working directory: $(pwd)"
echo "Python: $(python --version 2>&1)"
echo "Available disk before run: ${FREE_GB} GB"

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Git commit: $(git rev-parse --short HEAD)"
fi

echo
echo "Experiment config snapshot:"
grep -E '^(DATASET_NAME|TOP_K_VALUES|PRIMARY_K|SIGMAS|DENSITY_C_VALUES|NUM_TRIALS|TRIAL_BATCH_SIZE|RANDOM_SEED)[[:space:]]*=' \
    src/experiment_config.py || true

echo
echo "============================================================"
echo "[1/7] Phase 1A — Generate FiQA GTR embeddings"
echo "============================================================"
python src/phase1_baseline.py --dataset "$DATASET"

echo
echo "Disk remaining after Phase 1A:"
df -h /

echo
echo "============================================================"
echo "[2/7] Phase 1B — Clean retrieval baseline"
echo "============================================================"
python src/phase1_retrieval.py --dataset "$DATASET"

echo
echo "Disk remaining after Phase 1B:"
df -h /

echo
echo "============================================================"
echo "[3/7] Phase 2 — Query geometry"
echo "============================================================"
python src/phase2_geometry.py --dataset "$DATASET"

echo
echo "============================================================"
echo "[4/7] Phase 3 — Gaussian-noise Monte Carlo"
echo "============================================================"
python src/phase3_noise.py --dataset "$DATASET"

echo
echo "============================================================"
echo "[5/7] Phase 5 — Robustness prediction, k=5"
echo "============================================================"
python src/phase5_robustness_prediction.py \
    --dataset "$DATASET" \
    --k 5

echo
echo "============================================================"
echo "[6/7] Phase 5 — Robustness prediction, k=10"
echo "============================================================"
python src/phase5_robustness_prediction.py \
    --dataset "$DATASET" \
    --k 10

echo
echo "============================================================"
echo "[7/7] Phase 5 — Robustness prediction, k=20"
echo "============================================================"
python src/phase5_robustness_prediction.py \
    --dataset "$DATASET" \
    --k 20

echo
echo "============================================================"
echo "FIQA PIPELINE COMPLETE"
echo "============================================================"
echo "Finished: $(date)"

echo
echo "Final disk status:"
df -h /

echo
echo "Main FiQA outputs:"
echo "  cache/${DATASET}_query_gtr_st.npy"
echo "  cache/${DATASET}_doc_gtr_st.npy"
echo "  cache/${DATASET}_query_ids.npy"
echo "  cache/${DATASET}_doc_ids.npy"
echo "  cache/${DATASET}_similarity_matrix_gtr_st.npy"
echo "  cache/${DATASET}_rankings_gtr_st.npy"
echo
echo "  results/${DATASET}_clean_metrics_gtr_st.json"
echo "  results/${DATASET}_query_retrieval_gtr_st.csv"
echo "  results/${DATASET}_query_geometry.csv"
echo "  results/${DATASET}_noise_query.csv"
echo "  results/${DATASET}_noise_metrics.csv"
echo
echo "  results/phase5/${DATASET}/k5/"
echo "  results/phase5/${DATASET}/k10/"
echo "  results/phase5/${DATASET}/k20/"
echo
echo "Full run log:"
echo "  $LOG_FILE"
