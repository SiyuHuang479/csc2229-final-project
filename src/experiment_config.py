"""
Shared experiment configuration for CSC2229.

Phase 2 and Phase 3 should import the same sigma grid and retrieval
settings from this file so that the analytical and empirical experiments
cannot silently drift apart.
"""

from pathlib import Path


# ============================================================
# Project paths
# ============================================================

# This file lives at:
#
#     project_root/src/experiment_config.py
#
# Therefore the project root is one directory above src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# Dataset configuration
# ============================================================

DATASET_NAME = "scifact"


# ============================================================
# Retrieval configuration
# ============================================================

# Retrieval cutoffs used throughout the project.
TOP_K_VALUES = (1, 5, 10, 20)

# Main robustness analysis currently focuses on Top-10.
PRIMARY_K = 10


# ============================================================
# Gaussian-noise configuration
# ============================================================

# Per-coordinate standard deviation of Gaussian noise added to
# normalized stored document embeddings:
#
#     d_noisy = d + epsilon
#
#     epsilon ~ N(0, sigma^2 I)
#
# Query embeddings remain clean.
# No post-noise re-normalization is performed.
#
# Phase 2 and Phase 3 MUST use exactly the same sigma grid.
SIGMAS = (
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
)


# ============================================================
# Phase 2 density configuration
# ============================================================

# Noise-aware local density:
#
#     D_sigma(c)
#     =
#     #{j : |s_r - s_j| < c * sigma}
#
# We use c = 2 as the main version and c = 1, 3 for
# sensitivity analysis.
DENSITY_C_VALUES = (1, 2, 3)


# ============================================================
# Phase 3 Monte Carlo configuration
# ============================================================

# Start with 100 trials for the pilot run.
#
# After checking that Phase 3 behaves correctly, this can be
# increased to 200-500 for the final experiment.
NUM_TRIALS = 500


# Trials are processed in small batches so memory usage stays
# reasonable even if NUM_TRIALS is increased later.
TRIAL_BATCH_SIZE = 50


# Fixed seed for reproducibility.
RANDOM_SEED = 42