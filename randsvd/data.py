"""Synthetic data generators: dense matrices with controlled spectra, and the
sparse 2D grid graph Laplacian whose singular values are known analytically.
"""

import numpy as np

from ._validation import integer_at_least


def dense_matrix(m, n, rank, decay="poly", alpha=1.0, seed=0, noise=0.0):
    """A = U diag(s) V^T with a controlled singular-value decay, plus noise."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, rank)), mode="reduced")
    V, _ = np.linalg.qr(rng.standard_normal((n, rank)), mode="reduced")
    if decay == "poly":
        s = (np.arange(rank) + 1.0) ** (-alpha)
    elif decay == "exp":
        s = np.exp(-alpha * np.arange(rank))
    else:
        raise ValueError(decay)
    A = (U * s) @ V.T
    if noise:
        A = A + noise * rng.standard_normal((m, n))
    return A, s


def grid_laplacian(N):
    """Sparse 2D Laplacian on an N x N grid (5-point stencil), shape (N^2, N^2).

    Eigenvalues are known analytically:
        lambda(i, j) = 4 sin^2(i pi / (2(N+1))) + 4 sin^2(j pi / (2(N+1))),
        i, j = 1..N,
    so the singular values are available for exact verification.
    """
    import scipy.sparse as sp

    N = integer_at_least(N, "N", 1)
    if N == 1:
        return sp.csr_matrix([[4.0]])
    d = N * N
    main = 4.0 * np.ones(d)
    off = -1.0 * np.ones(d - 1)
    off[N-1::N] = 0.0  # no wrap around between rows
    L = sp.diags([main, off, off, -np.ones(d - N), -np.ones(d - N)],
                 [0, 1, -1, N, -N], format="csr")
    return L


def grid_laplacian_singular_values(N):
    """Exact (descending) singular values of the N x N grid Laplacian."""
    N = integer_at_least(N, "N", 1)
    i = np.arange(1, N + 1)
    si = np.sin(i * np.pi / (2.0 * (N + 1))) ** 2
    vals = 4.0 * (si[:, None] + si[None, :])
    return -np.sort(-vals.ravel())  # descending
