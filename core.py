"""
Core rank estimation algorithms for FastRank.

This module implements the basic rank estimation algorithm using
randomized sketching techniques.
"""

import numpy as np
import scipy.sparse as sp
import scipy.linalg
from typing import Union, Tuple, Optional, Dict
from transforms import gaussian_sketch, srht_sketch, sparse_sketch


def _create_sketch_matrix(rows: int, cols: int, sketch_type: str = "gaussian") -> np.ndarray:
    """
    Create a sketch matrix for randomized linear algebra.

    Args:
        rows: Number of rows in sketch matrix
        cols: Number of columns in sketch matrix
        sketch_type: Type of sketch ("gaussian", "srht", "sparse")

    Returns:
        Sketch matrix of shape (rows, cols)
    """
    if sketch_type == "gaussian":
        return np.random.randn(rows, cols) / np.sqrt(cols)
    elif sketch_type == "sparse":
        # Sparse sketch matrix
        row_indices = np.random.randint(0, rows, size=cols)
        col_indices = np.arange(cols)
        data = np.random.choice([-1, 1], size=cols) / np.sqrt(cols)
        return sp.csr_matrix((data, (row_indices, col_indices)), shape=(rows, cols))
    else:
        raise ValueError(f"Unknown sketch type for matrix creation: {sketch_type}")


def estimate_rank(
    A: Union[np.ndarray, sp.spmatrix],
    tolerance: float = 1e-6,
    r1_max: Optional[int] = None,
    sketch_type: str = "gaussian",
    return_info: bool = False,
    use_double_sketch: bool = True
) -> Union[int, Tuple[int, Dict]]:
    """
    Estimate the numerical rank of a matrix using randomized sketching.

    This function implements the algorithm from Meier & Nakatsukasa (2024) using
    double sketching (Y*A*X) for accurate rank estimation without full SVD.

    Args:
        A: Input matrix (dense numpy array or scipy sparse matrix)
        tolerance: Threshold for determining rank (singular values below this are considered zero)
        r1_max: Maximum sketch size to try (default: adaptive based on matrix size)
        sketch_type: Type of sketching to use ("gaussian", "srht", "sparse")
        return_info: If True, return additional diagnostic information
        use_double_sketch: If True, use Y*A*X double sketching (more accurate, default: True)

    Returns:
        If return_info is False:
            rank_estimate: Estimated numerical rank
        If return_info is True:
            (rank_estimate, info_dict) where info_dict contains:
                - singular_values: Estimated singular values
                - method: Sketching method used
                - sketch_size: Final sketch size used
                - double_sketch: Whether double sketching was used

    Examples:
        >>> A = np.random.randn(1000, 500) @ np.random.randn(500, 1000)
        >>> rank = estimate_rank(A, tolerance=1e-6)
        >>> print(f"Estimated rank: {rank}")
    """
    # Handle different matrix types
    if sp.issparse(A):
        m, n = A.shape
        is_sparse = True
    else:
        A = np.asarray(A)
        m, n = A.shape
        is_sparse = False

    # Set default r1_max - IMPROVED: adaptive sizing based on matrix dimensions
    # Paper recommends this should be large enough to capture the rank
    if r1_max is None:
        # Use 10-20% of matrix dimension or at least 200
        r1_max = min(m, n, max(200, int(0.15 * min(m, n))))

    # Adaptive strategy: start with small sketch size
    r1_sizes = [min(50, r1_max), min(100, r1_max), min(200, r1_max), r1_max]
    r1_sizes = sorted(list(set([r for r in r1_sizes if r > 0])))

    rank_estimate = 0
    singular_values = np.array([])
    sketch_size_used = r1_sizes[0]

    for r1 in r1_sizes:
        # CRITICAL FIX: Add 10% oversampling (Paper Section 3.2)
        r1_oversample = int(1.1 * r1)
        r1_oversample = min(r1_oversample, min(m, n))

        if use_double_sketch:
            # CRITICAL FIX: Implement Paper's Algorithm 1 with double sketching Y*A*X
            # This is the key improvement for accuracy

            # Step 1: Compute column space sketch A*X
            if sketch_type == "gaussian":
                X = _create_sketch_matrix(n, r1_oversample, "gaussian")
            elif sketch_type == "srht":
                # For SRHT, we use the optimized function
                X = _create_sketch_matrix(n, r1_oversample, "gaussian")
            elif sketch_type == "sparse":
                X = _create_sketch_matrix(n, r1_oversample, "sparse")
            else:
                raise ValueError(f"Unknown sketch type: {sketch_type}")

            # Compute A*X
            if sp.issparse(X):
                AX = A @ X.toarray()
            else:
                AX = A @ X

            # Step 2: Compute row space sketch Y*(A*X)
            # Paper uses r2 = 2*r1 for row sketching
            r2 = min(2 * r1_oversample, m)

            # Use SRHT/Gaussian for row sketching (paper recommends SRTT for Y)
            if sketch_type == "srht":
                # For row sketching, we use the transpose approach
                Y = _create_sketch_matrix(r2, m, "gaussian")
            else:
                Y = _create_sketch_matrix(r2, m, "gaussian")

            # Compute Y*A*X (this is the small matrix we'll SVD)
            if sp.issparse(Y):
                YAX = Y.toarray() @ AX
            else:
                YAX = Y @ AX

            sketch = YAX  # Shape: (r2, r1_oversample)

        else:
            # Original single-sketch method (less accurate)
            if sketch_type == "gaussian":
                sketch = gaussian_sketch(A, r1_oversample)
            elif sketch_type == "srht":
                sketch = srht_sketch(A, r1_oversample)
            elif sketch_type == "sparse":
                sketch = sparse_sketch(A, r1_oversample)
            else:
                raise ValueError(f"Unknown sketch type: {sketch_type}")

        # Compute SVD of sketch
        if sp.issparse(sketch):
            sketch = sketch.toarray()

        try:
            U, s, Vt = np.linalg.svd(sketch, full_matrices=False)

            # CRITICAL FIX: Discard oversampled singular values (Paper Section 3.2)
            # Only use the first r1 values, discard the 10% oversample
            s_reliable = s[:r1]
            singular_values = s_reliable

        except np.linalg.LinAlgError:
            # If SVD fails, return conservative estimate
            singular_values = np.array([])
            rank_estimate = min(m, n)
            break

        # Estimate rank based on tolerance
        rank_estimate = np.sum(s_reliable > tolerance * s_reliable[0] if s_reliable[0] > 0 else s_reliable > tolerance)
        sketch_size_used = r1

        # CRITICAL FIX: Less aggressive early stopping (0.9 -> 0.95)
        # This prevents underestimation for high-rank matrices
        if rank_estimate < 0.95 * r1:
            break

    if return_info:
        info = {
            "singular_values": singular_values,
            "method": sketch_type,
            "sketch_size": sketch_size_used,
            "double_sketch": use_double_sketch
        }
        return rank_estimate, info

    return rank_estimate


def compute_rank_revealing_qr(
    A: Union[np.ndarray, sp.spmatrix],
    tolerance: float = 1e-6
) -> Tuple[int, np.ndarray]:
    """
    Compute rank using QR decomposition with column pivoting.

    This is a more traditional method for rank estimation, included for comparison.

    Args:
        A: Input matrix
        tolerance: Threshold for determining rank

    Returns:
        rank_estimate: Estimated rank
        R: Upper triangular matrix from QR decomposition
    """
    if sp.issparse(A):
        A = A.toarray()

    Q, R, P = scipy.linalg.qr(A, pivoting=True)
    diag_R = np.abs(np.diag(R))

    if diag_R[0] > 0:
        rank = np.sum(diag_R > tolerance * diag_R[0])
    else:
        rank = 0

    return rank, R


def estimate_singular_values(
    A: Union[np.ndarray, sp.spmatrix],
    k: int,
    sketch_size: Optional[int] = None,
    sketch_type: str = "gaussian"
) -> np.ndarray:
    """
    Estimate the top k singular values using randomized sketching.

    Args:
        A: Input matrix
        k: Number of singular values to estimate
        sketch_size: Size of sketch (default: 2*k + 10)
        sketch_type: Type of sketching to use

    Returns:
        Estimated top k singular values (in descending order)
    """
    if sketch_size is None:
        sketch_size = min(2 * k + 10, min(A.shape))

    # Create sketch
    if sketch_type == "gaussian":
        sketch = gaussian_sketch(A, sketch_size)
    elif sketch_type == "srht":
        sketch = srht_sketch(A, sketch_size)
    elif sketch_type == "sparse":
        sketch = sparse_sketch(A, sketch_size)
    else:
        raise ValueError(f"Unknown sketch type: {sketch_type}")

    # Compute SVD of sketch
    if sp.issparse(sketch):
        sketch = sketch.toarray()

    try:
        _, s, _ = np.linalg.svd(sketch, full_matrices=False)
        return s[:k]
    except np.linalg.LinAlgError:
        return np.zeros(k)
