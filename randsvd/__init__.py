"""Randomized SVD library.

Implements the Halko-Martinsson-Tropp randomized SVD (with optional power
iteration), the dashSVD dynamic-shift algorithm and its PVE accuracy control
(Feng, Yu, Xie, Tang, ACM TOMS 50(2), 2024, arXiv:2404.09276), and the
randomized block-Krylov SVD.
"""

from .test_matrices import gaussian_test_matrix, rademacher_test_matrix
from .rsvd import rsvd, dashsvd, dashsvd_ac, rsvd_shifted
from .block_krylov import block_krylov_svd
from . import metrics, data

__all__ = [
    "gaussian_test_matrix",
    "rademacher_test_matrix",
    "rsvd",
    "dashsvd",
    "dashsvd_ac",
    "rsvd_shifted",
    "block_krylov_svd",
    "metrics",
    "data",
]
