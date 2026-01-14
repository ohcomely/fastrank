"""
Utility functions for FastRank package.

This module provides helper functions for matrix generation, validation,
and performance monitoring.
"""

import numpy as np
import scipy.sparse as sp
from typing import Union, Tuple, Optional
import time


def generate_low_rank_matrix(
    m: int,
    n: int,
    rank: int,
    noise_level: float = 0.0,
    random_state: int = None
) -> np.ndarray:
    """
    Generate a low-rank matrix for testing.

    Args:
        m: Number of rows
        n: Number of columns
        rank: True rank of the matrix
        noise_level: Standard deviation of Gaussian noise to add
        random_state: Random seed for reproducibility

    Returns:
        Low-rank matrix of shape (m, n)
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Generate low-rank matrix as product of two random matrices
    U = np.random.randn(m, rank)
    V = np.random.randn(rank, n)
    A = U @ V

    # Add noise if requested
    if noise_level > 0:
        A += noise_level * np.random.randn(m, n)

    return A


def generate_matrix_with_decay(
    m: int,
    n: int,
    decay_type: str = "polynomial",
    decay_rate: float = 2.0,
    random_state: int = None
) -> np.ndarray:
    """
    Generate a matrix with specific singular value decay.

    Args:
        m: Number of rows
        n: Number of columns
        decay_type: Type of decay ("polynomial", "exponential", "step")
        decay_rate: Rate of decay (exponent for polynomial, base for exponential)
        random_state: Random seed for reproducibility

    Returns:
        Matrix with specified singular value decay
    """
    if random_state is not None:
        np.random.seed(random_state)

    k = min(m, n)

    # Generate singular values with specified decay
    if decay_type == "polynomial":
        s = 1.0 / (np.arange(1, k + 1) ** decay_rate)
    elif decay_type == "exponential":
        s = np.exp(-decay_rate * np.arange(k))
    elif decay_type == "step":
        cutoff = int(k * 0.3)
        s = np.ones(k)
        s[cutoff:] = 1e-8
    else:
        raise ValueError(f"Unknown decay type: {decay_type}")

    # Generate random orthogonal matrices
    U, _ = np.linalg.qr(np.random.randn(m, k))
    V, _ = np.linalg.qr(np.random.randn(n, k))

    # Construct matrix with specified singular values
    A = U @ np.diag(s) @ V.T

    return A


def validate_matrix(A: Union[np.ndarray, sp.spmatrix]) -> None:
    """
    Validate input matrix for rank estimation.

    Args:
        A: Input matrix to validate

    Raises:
        ValueError: If matrix is invalid
    """
    if sp.issparse(A):
        if A.shape[0] == 0 or A.shape[1] == 0:
            raise ValueError("Matrix dimensions must be positive")
    else:
        if not isinstance(A, np.ndarray):
            raise ValueError("Input must be numpy array or scipy sparse matrix")
        if A.shape[0] == 0 or A.shape[1] == 0:
            raise ValueError("Matrix dimensions must be positive")
        if not np.isfinite(A).all():
            raise ValueError("Matrix contains NaN or infinite values")


class Timer:
    """Simple context manager for timing code blocks."""

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time

    def __str__(self):
        return f"{self.name}: {self.elapsed:.4f} seconds"


def estimate_memory_usage(A: Union[np.ndarray, sp.spmatrix]) -> int:
    """
    Estimate memory usage of a matrix in bytes.

    Args:
        A: Input matrix

    Returns:
        Estimated memory usage in bytes
    """
    if sp.issparse(A):
        # For sparse matrices, count non-zeros
        return A.data.nbytes + A.indices.nbytes + A.indptr.nbytes
    else:
        return A.nbytes


def choose_sketch_size(
    m: int,
    n: int,
    target_rank: Optional[int] = None,
    oversampling: int = 10
) -> int:
    """
    Choose an appropriate sketch size based on matrix dimensions.

    Args:
        m: Number of rows
        n: Number of columns
        target_rank: Expected rank (if known)
        oversampling: Additional samples beyond target rank

    Returns:
        Recommended sketch size
    """
    if target_rank is not None:
        return min(target_rank + oversampling, min(m, n))
    else:
        # Default heuristic: sqrt of smaller dimension, capped at 100
        return min(int(np.sqrt(min(m, n))) + oversampling, 100)


def relative_error(A_true: np.ndarray, A_approx: np.ndarray) -> float:
    """
    Compute relative Frobenius norm error.

    Args:
        A_true: True matrix
        A_approx: Approximate matrix

    Returns:
        Relative error ||A_true - A_approx||_F / ||A_true||_F
    """
    diff_norm = np.linalg.norm(A_true - A_approx, 'fro')
    true_norm = np.linalg.norm(A_true, 'fro')

    if true_norm == 0:
        return 0.0 if diff_norm == 0 else np.inf

    return diff_norm / true_norm
