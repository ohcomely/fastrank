"""
FastRank: Fast numerical rank estimation for large matrices.

This package provides efficient algorithms for estimating the numerical rank
of large matrices using randomized linear algebra techniques, with optional
GPU acceleration.
"""

from core import estimate_rank, estimate_singular_values, compute_rank_revealing_qr
from accelerated import FastRankEstimator
from transforms import gaussian_sketch, srht_sketch, sparse_sketch
from utils import (
    generate_low_rank_matrix,
    generate_matrix_with_decay,
    Timer,
    choose_sketch_size
)

__version__ = "0.1.0"

__all__ = [
    # Core functions
    "estimate_rank",
    "estimate_singular_values",
    "compute_rank_revealing_qr",
    # Accelerated class
    "FastRankEstimator",
    # Sketching methods
    "gaussian_sketch",
    "srht_sketch",
    "sparse_sketch",
    # Utilities
    "generate_low_rank_matrix",
    "generate_matrix_with_decay",
    "Timer",
    "choose_sketch_size",
]
