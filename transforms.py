"""
Fast sketching methods for randomized linear algebra.

This module implements various sketching transforms including Gaussian,
SRHT (Subsampled Randomized Hadamard Transform), and sparse sketching.
"""

import numpy as np
import scipy.sparse as sp
from scipy.fft import dct
from typing import Union


def gaussian_sketch(
    A: Union[np.ndarray, sp.spmatrix],
    sketch_size: int,
    random_state: int = None
) -> np.ndarray:
    """
    Create a Gaussian random sketch of matrix A.

    This is the baseline sketching method using dense Gaussian random matrices.

    Args:
        A: Input matrix of shape (m, n)
        sketch_size: Number of rows in the sketch (r)
        random_state: Random seed for reproducibility

    Returns:
        Sketch matrix of shape (sketch_size, n) computed as Omega^T @ A
        where Omega is (m, sketch_size) Gaussian random matrix
    """
    if random_state is not None:
        np.random.seed(random_state)

    m, n = A.shape

    # Generate Gaussian random matrix
    Omega = np.random.randn(m, sketch_size)

    # Compute sketch
    if sp.issparse(A):
        sketch = A.T @ Omega
        return sketch.T
    else:
        sketch = Omega.T @ A
        return sketch


def srht_sketch(
    A: Union[np.ndarray, sp.spmatrix],
    sketch_size: int,
    random_state: int = None
) -> np.ndarray:
    """
    Create a Subsampled Randomized Hadamard Transform (SRHT) sketch.

    SRHT is much faster than Gaussian sketching for dense matrices as it
    uses the fast Hadamard transform (implemented via DCT for efficiency).

    Args:
        A: Input matrix of shape (m, n)
        sketch_size: Number of rows in the sketch
        random_state: Random seed for reproducibility

    Returns:
        Sketch matrix of shape (sketch_size, n)
    """
    if random_state is not None:
        np.random.seed(random_state)

    m, n = A.shape

    if sp.issparse(A):
        # For sparse matrices, convert to dense for SRHT
        # (SRHT is more beneficial for dense matrices anyway)
        A_dense = A.toarray()
    else:
        A_dense = A

    # Random sign flips
    D = np.random.choice([-1, 1], size=m)

    # Apply signs
    DA = D[:, np.newaxis] * A_dense

    # Apply DCT (approximation of Hadamard transform)
    # DCT is O(m n log m) instead of O(m n) for matrix multiply
    HDA = dct(DA, axis=0, norm='ortho')

    # Random sampling of rows
    indices = np.random.choice(m, size=sketch_size, replace=False)
    sketch = HDA[indices, :]

    # Normalize
    sketch = sketch * np.sqrt(m / sketch_size)

    return sketch


def sparse_sketch(
    A: Union[np.ndarray, sp.spmatrix],
    sketch_size: int,
    sparsity: int = 8,
    random_state: int = None
) -> Union[np.ndarray, sp.spmatrix]:
    """
    Create a sparse random sketch using CountSketch or similar.

    This method is particularly efficient for sparse input matrices as it
    preserves sparsity in the sketching process.

    Args:
        A: Input matrix of shape (m, n)
        sketch_size: Number of rows in the sketch
        sparsity: Number of non-zeros per column in sketch matrix (default: 8)
        random_state: Random seed for reproducibility

    Returns:
        Sketch matrix of shape (sketch_size, n)
    """
    if random_state is not None:
        np.random.seed(random_state)

    m, n = A.shape

    # Create sparse sketching matrix
    # Each column has 'sparsity' non-zero entries with random signs
    rows = []
    cols = []
    data = []

    for i in range(m):
        # Randomly assign this row to one of sketch_size bins
        target_row = np.random.randint(0, sketch_size)
        rows.append(target_row)
        cols.append(i)
        # Random sign
        data.append(np.random.choice([-1, 1]))

    Omega = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(sketch_size, m)
    )

    # Normalize
    Omega = Omega / np.sqrt(m / sketch_size)

    # Compute sketch
    if sp.issparse(A):
        sketch = Omega @ A
        return sketch
    else:
        sketch = Omega @ A
        return sketch.toarray() if sp.issparse(sketch) else sketch


def fast_jlt_sketch(
    A: Union[np.ndarray, sp.spmatrix],
    sketch_size: int,
    random_state: int = None
) -> np.ndarray:
    """
    Fast Johnson-Lindenstrauss Transform sketch.

    Uses a combination of random signs and sparse random projections for
    efficient dimension reduction.

    Args:
        A: Input matrix of shape (m, n)
        sketch_size: Number of rows in the sketch
        random_state: Random seed for reproducibility

    Returns:
        Sketch matrix of shape (sketch_size, n)
    """
    if random_state is not None:
        np.random.seed(random_state)

    m, n = A.shape

    # Random diagonal matrix with signs
    signs = np.random.choice([-1, 1], size=m)

    if sp.issparse(A):
        # For sparse A, use sparse operations
        D = sp.diags(signs)
        DA = D @ A

        # Sparse random projection
        rows = np.random.randint(0, sketch_size, size=m)
        cols = np.arange(m)
        data = np.ones(m)
        P = sp.csr_matrix((data, (rows, cols)), shape=(sketch_size, m))
        P = P / np.sqrt(m / sketch_size)

        sketch = P @ DA
        return sketch.toarray() if sp.issparse(sketch) else sketch
    else:
        # For dense A
        DA = signs[:, np.newaxis] * A

        # Create sparse random projection
        rows = np.random.randint(0, sketch_size, size=m)
        cols = np.arange(m)
        data = np.ones(m)
        P = sp.csr_matrix((data, (rows, cols)), shape=(sketch_size, m))
        P = P / np.sqrt(m / sketch_size)

        sketch = P @ DA
        return sketch.toarray() if sp.issparse(sketch) else sketch
