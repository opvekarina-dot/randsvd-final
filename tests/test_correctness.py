"""Check rank, accuracy, edge cases and experiment instrumentation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from experiments._access import MatrixAccess
from experiments._benchmark import benchmark, fastest_at_threshold
from randsvd import block_krylov_svd, dashsvd, dashsvd_ac, data, metrics, rsvd, rsvd_shifted


class SVDTests(unittest.TestCase):
    def check_triplets(self, shape, k, U, S, V):
        self.assertEqual((U.shape, S.shape, V.shape), ((shape[0], k), (k,), (shape[1], k)))
        self.assertTrue(np.all(np.isfinite(S)))
        self.assertTrue(np.all(np.diff(S) <= 0))
        self.assertTrue(np.all(S >= 0))
        assert_allclose(U.T @ U, np.eye(k), atol=1e-12)
        assert_allclose(V.T @ V, np.eye(k), atol=1e-12)

    def test_controlled_spectrum(self):
        A, expected = data.dense_matrix(60, 45, 24, alpha=2.0, seed=1)
        reference = np.linalg.svd(A, compute_uv=False)
        assert_allclose(reference[:len(expected)], expected, atol=1e-14)
        for matrix in (A, A.T, csr_matrix(A)):
            target = 6
            methods = (
                ("rsvd", lambda: rsvd(matrix, target, p=4, q=4, seed=9)),
                ("dashsvd", lambda: dashsvd(matrix, target, s=4, p=4, seed=9)),
                ("fixed", lambda: rsvd_shifted(matrix, target, s=4, p=4, seed=9, dynamic=False)),
                ("krylov", lambda: block_krylov_svd(matrix, target, b=8, q=3, seed=9)),
            )
            for name, solve in methods:
                with self.subTest(method=name, shape=matrix.shape):
                    triplets = solve()
                    self.check_triplets(matrix.shape, target, *triplets)
                    self.assertLess(metrics.eps_sigma(triplets[1], reference), 0.002)
                    ratio = metrics.error_bound_ratio(matrix, *triplets, reference, target)
                    self.assertGreaterEqual(ratio, 1 - 1e-11)
                    self.assertLess(ratio, 1.002)

    def test_fixed_seed_reproduces_reconstruction(self):
        A, _ = data.dense_matrix(30, 24, 16, seed=4)
        for solve in (
            lambda: dashsvd(A, 6, s=4, p=2, seed=7),
            lambda: block_krylov_svd(A, 6, b=4, q=2, omega="rademacher", seed=7),
        ):
            first, second = solve(), solve()
            assert_allclose(first[1], second[1], atol=1e-13)
            assert_allclose(metrics.reconstruct(*first), metrics.reconstruct(*second), atol=1e-13)

    def test_shifted_qr_matches_shifted_svd_subspace(self):
        A, _ = data.dense_matrix(64, 43, 30, alpha=0.5, seed=4)
        for matrix in (A, A.T, csr_matrix(A)):
            for use_shift in (False, True):
                reference = dashsvd(matrix, 8, s=4, p=4, seed=9, use_shift=use_shift)
                qr = dashsvd(matrix, 8, s=4, p=4, seed=9, use_shift=use_shift, basis="qr")
                self.check_triplets(matrix.shape, 8, *qr)
                assert_allclose(qr[1], reference[1], atol=1e-12, rtol=1e-12)
                assert_allclose(qr[0] @ qr[0].T, reference[0] @ reference[0].T, atol=1e-11)
        with self.assertRaises(ValueError):
            dashsvd(A, 8, basis="unknown")

    def test_guarded_pve_on_premature_stopping_example(self):
        spectrum = np.linspace(1.0, 0.02, 15)
        A = np.diag(spectrum)
        result = dashsvd_ac(A, 3, s=1, p_max=2, tol=0.1, seed=29, return_info=True)
        self.assertEqual(result[3], 2)
        self.assertEqual(result[4]["stop_reason"], "iteration_limit")
        self.assertGreater(metrics.pve_error(A, result[0], spectrum), 0.1)
        U, S, V, iterations, info = dashsvd_ac(A, 3, s=1, p_max=30, tol=0.1, seed=29, return_info=True)
        self.check_triplets(A.shape, 3, U, S, V)
        self.assertGreater(iterations, 2)
        self.assertEqual(info["stop_reason"], "criterion_met")
        self.assertLessEqual(metrics.pve_error(A, U, spectrum), 0.1)

    def test_pve_full_sketch_no_oversampling_and_iteration_budget(self):
        A = np.diag(np.geomspace(1.0, 0.2, 8))
        U, S, V, iterations, info = dashsvd_ac(A, 8, seed=2, return_info=True)
        self.assertEqual((iterations, info["stop_reason"]), (0, "full_sketch"))
        assert_allclose(metrics.reconstruct(U, S, V), A, atol=1e-13)
        U, S, V, iterations = dashsvd_ac(A, 3, s=0, p_max=0, seed=2)
        self.assertEqual(iterations, 0)
        self.check_triplets(A.shape, 3, U, S, V)

    def test_krylov_rank_loss_and_zero_tail(self):
        for matrix, expected in (
            (np.zeros((10, 8)), np.zeros(5)),
            (np.eye(10), np.ones(5)),
            (np.diag([2.0] + [0.0] * 9), np.array([2.0, 0, 0, 0, 0])),
        ):
            with self.subTest(shape=matrix.shape, expected=expected):
                U, S, V = block_krylov_svd(matrix, 5, b=2, q=3, seed=4)
                self.check_triplets(matrix.shape, 5, U, S, V)
                assert_allclose(S, expected, atol=1e-13)
        A = np.zeros((10, 8))
        U, S, V, iterations, info = dashsvd_ac(A, 3, s=1, p_max=4, seed=0, return_info=True)
        self.assertEqual((iterations, info["stop_reason"]), (4, "iteration_limit"))
        self.assertIsNone(info["criterion"])
        self.assertEqual(metrics.pve_error(A, U, np.zeros(8)), 0.0)
        self.assertEqual(metrics.relative_error(A, U, S, V), 0.0)

    def test_sparse_metrics_and_laplacian(self):
        for size in (1, 4):
            A = data.grid_laplacian(size)
            spectrum = data.grid_laplacian_singular_values(size)
            assert_allclose(np.linalg.svd(A.toarray(), compute_uv=False), spectrum, atol=1e-12)
        triplets = rsvd(A, 3, p=2, q=2, seed=8)
        for order in (2, "fro"):
            assert_allclose(metrics.relative_error(A, *triplets, ord=order),
                            metrics.relative_error(A.toarray(), *triplets, ord=order))
        self.assertEqual(metrics.eps_sigma(np.array([0.0]), np.array([0.0])), 0.0)
        self.assertTrue(np.isinf(metrics.eps_sigma(np.array([1.0]), np.array([0.0]))))

    def test_invalid_parameters(self):
        A = np.eye(8)
        cases = (
            lambda: rsvd(A, 0),
            lambda: rsvd(A, 9),
            lambda: rsvd(A, 2, q=-1),
            lambda: rsvd(A, 2, p=1.5),
            lambda: dashsvd(A, 2, p=-1),
            lambda: dashsvd(A, 2, s=-1),
            lambda: dashsvd(np.ones(5), 2),
            lambda: dashsvd_ac(A, 2, p_max=-1),
            lambda: dashsvd_ac(A, 2, tol=np.nan),
            lambda: block_krylov_svd(A, 5, b=2, q=1),
            lambda: block_krylov_svd(A, 5, b=0, q=3),
        )
        for index, solve in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                solve()

    def test_access_counts_include_the_final_projection(self):
        A, _ = data.dense_matrix(32, 24, 20, seed=0)
        for name in ("rsvd", "dashsvd", "krylov"):
            with self.subTest(method=name):
                traced = MatrixAccess(A)
                if name == "krylov":
                    block_krylov_svd(traced, 4, b=4, q=2, seed=0)
                    expected = [("A", 4), ("AT", 4)] * 2 + [("A", 12)]
                else:
                    if name == "rsvd":
                        rsvd(traced, 4, p=1, q=2, seed=0)
                    else:
                        dashsvd(traced, 4, s=1, p=2, seed=0)
                    expected = [("A", 5), ("AT", 5)] * 3
                self.assertEqual(traced.operations, expected)
                self.assertEqual(traced.summary()["block_columns"], sum(width for _, width in expected))

    def test_zero_shift_keeps_same_projection_and_iteration_cost(self):
        A, _ = data.dense_matrix(60, 45, 30, alpha=0.6, seed=3)
        traces = [MatrixAccess(A), MatrixAccess(A)]
        svd = dashsvd(traces[0], 6, s=4, p=3, seed=9, use_shift=False)
        qr = rsvd(traces[1], 6, p=4, q=3, seed=9)
        self.assertEqual(traces[0].operations, traces[1].operations)
        assert_allclose(svd[1], qr[1], atol=1e-13)
        assert_allclose(metrics.reconstruct(*svd), metrics.reconstruct(*qr), atol=1e-13)

    def test_benchmark_excludes_failed_seeds_and_checks_threshold(self):
        def intermittent(seed):
            if seed == 1:
                raise np.linalg.LinAlgError("iteration limit")
            return 0.002

        configs = [
            ({"method": "failure"}, intermittent),
            ({"method": "candidate"}, lambda seed: 0.009 - seed * 0.001),
        ]
        raw, summaries = benchmark(
            configs, lambda solve, seed: {"eps_sigma": solve(seed)}, seeds=(0, 1), repeats=3
        )
        self.assertEqual(sum(row["status"] == "solver_failure" for row in raw), 1)
        self.assertEqual(summaries[0]["completed"], 1)
        self.assertEqual(summaries[1]["sample_count"], 6)
        self.assertEqual(fastest_at_threshold(summaries, 0.01)["method"], "candidate")
        self.assertEqual(fastest_at_threshold(summaries, 0.005)["status"], "not_attained")
        self.assertEqual(fastest_at_threshold(summaries[:1], 0.01)["status"], "solver_failure")


if __name__ == "__main__":
    unittest.main()
