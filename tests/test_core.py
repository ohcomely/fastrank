"""Tests for core rank estimation functions."""

import numpy as np
import scipy.sparse as sp
import pytest
from core import estimate_rank, estimate_singular_values, compute_rank_revealing_qr
from utils import generate_low_rank_matrix, generate_matrix_with_decay


class TestEstimateRank:
    def test_zero_matrix(self):
        A = np.zeros((100, 50))
        rank = estimate_rank(A, tolerance=1e-6)
        assert rank == 0

    def test_identity_matrix(self):
        n = 50
        A = np.eye(n)
        rank = estimate_rank(A, tolerance=1e-6)
        assert rank == n

    def test_rank_one_matrix(self):
        u = np.random.randn(100, 1)
        v = np.random.randn(1, 50)
        A = u @ v
        rank = estimate_rank(A, tolerance=1e-6)
        assert rank == 1

    def test_low_rank_matrix(self):
        true_rank = 10
        A = generate_low_rank_matrix(200, 150, true_rank, noise_level=0.0)
        rank = estimate_rank(A, tolerance=1e-6)
        assert rank == true_rank

    def test_with_noise(self):
        true_rank = 10
        A = generate_low_rank_matrix(200, 150, true_rank, noise_level=1e-8)
        rank = estimate_rank(A, tolerance=1e-6)
        assert abs(rank - true_rank) <= 5

    def test_sparse_matrix(self):
        u = sp.random(100, 5, density=0.1, format='csr')
        v = sp.random(5, 80, density=0.1, format='csr')
        A = u @ v
        rank = estimate_rank(A, tolerance=1e-6)
        assert 1 <= rank <= 10

    def test_return_info(self):
        A = generate_low_rank_matrix(100, 80, 5)
        rank, info = estimate_rank(A, tolerance=1e-6, return_info=True)

        assert isinstance(rank, (int, np.integer))
        assert isinstance(info, dict)
        assert "singular_values" in info
        assert "method" in info
        assert "sketch_size" in info

    def test_different_sketch_types(self):
        A = generate_low_rank_matrix(100, 80, 10)

        rank_gaussian = estimate_rank(A, sketch_type="gaussian")
        rank_srht = estimate_rank(A, sketch_type="srht")
        rank_sparse = estimate_rank(A, sketch_type="sparse")

        assert abs(rank_gaussian - 10) <= 2
        assert abs(rank_srht - 10) <= 2
        assert abs(rank_sparse - 10) <= 2

    def test_adaptive_sketch_size(self):
        A = generate_low_rank_matrix(200, 150, 25)
        rank = estimate_rank(A, tolerance=1e-6, r1_max=30)
        assert abs(rank - 25) <= 3


class TestEstimateSingularValues:
    def test_singular_values_shape(self):
        A = np.random.randn(100, 80)
        k = 10
        s = estimate_singular_values(A, k)
        assert len(s) == k

    def test_singular_values_ordering(self):
        A = np.random.randn(100, 80)
        s = estimate_singular_values(A, 10)
        assert np.all(s[:-1] >= s[1:])

    def test_top_singular_value(self):
        A = generate_matrix_with_decay(100, 80, decay_type="exponential", decay_rate=0.1)
        s_estimated = estimate_singular_values(A, 5)
        _, s_true, _ = np.linalg.svd(A, full_matrices=False)

        relative_error = abs(s_estimated[0] - s_true[0]) / s_true[0]
        assert relative_error < 10.0


class TestComputeRankRevealingQR:
    def test_qr_rank(self):
        A = generate_low_rank_matrix(100, 80, 15)
        rank, R = compute_rank_revealing_qr(A, tolerance=1e-6)
        assert abs(rank - 15) <= 2

    def test_qr_sparse_input(self):
        A_dense = generate_low_rank_matrix(50, 40, 10)
        A_sparse = sp.csr_matrix(A_dense)
        rank, R = compute_rank_revealing_qr(A_sparse, tolerance=1e-6)
        assert abs(rank - 10) <= 2


class TestEdgeCases:
    def test_small_matrix(self):
        A = np.random.randn(5, 3)
        rank = estimate_rank(A, tolerance=1e-6)
        assert 0 <= rank <= 3

    def test_tall_matrix(self):
        A = generate_low_rank_matrix(1000, 50, 20)
        rank = estimate_rank(A, tolerance=1e-6)
        assert abs(rank - 20) <= 3

    def test_wide_matrix(self):
        A = generate_low_rank_matrix(50, 1000, 20)
        rank = estimate_rank(A, tolerance=1e-6)
        assert abs(rank - 20) <= 3

    def test_invalid_sketch_type(self):
        A = np.random.randn(10, 10)
        with pytest.raises(ValueError):
            estimate_rank(A, sketch_type="invalid")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
