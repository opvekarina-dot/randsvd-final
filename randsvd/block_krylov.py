"""Randomized block-Krylov SVD with an incrementally orthogonalized basis."""

import numpy as np

from ._validation import integer_at_least, matrix_shape_and_rank
from .test_matrices import test_matrix


def _project_out(block, basis):
    for _ in range(2):
        block -= basis @ (basis.T @ block)
    return block


def _random_block(n, width, basis, rng):
    draw = rng.standard_normal((n, width))
    return np.linalg.qr(_project_out(draw, basis), mode="reduced")[0]


def block_krylov_svd(A, k, b, q, omega="gaussian", seed=None):
    """Return ``k`` triplets from the right block-Krylov subspace of ``A``.

    The initial block has width ``min(b, n)`` and at most ``q`` normal-operator
    applications follow it. Reorthogonalize each new block against the basis
    and discard dependent directions. If this leaves fewer than ``k`` basis
    vectors, extend the space with orthogonal Gaussian directions. This keeps
    the requested output size even if the Krylov expansion breaks down, for
    example on a zero matrix or a matrix with repeated singular values.
    """
    _, n, k = matrix_shape_and_rank(A, k)
    b = min(integer_at_least(b, "b", 1), n)
    q = integer_at_least(q, "q", 0)
    capacity = min(n, (q + 1) * b)
    if capacity < k:
        raise ValueError("Krylov basis needs min(n, (q + 1) * b) >= k")

    rng = np.random.default_rng(seed)
    basis = np.empty((n, capacity), order="F")
    basis[:, :b] = np.linalg.qr(test_matrix(omega, (n, b), seed=rng), mode="reduced")[0]
    start, used = 0, b

    for _ in range(q):
        if used == capacity:
            break
        block = A.T @ (A @ basis[:, start:used])
        scale = np.max(np.abs(block))
        residual = _project_out(block, basis[:, :used])
        directions, values, _ = np.linalg.svd(residual, full_matrices=False)
        tol = np.finfo(values.dtype).eps * max(residual.shape) * max(scale, values[0])
        added = min(np.count_nonzero(values > tol), capacity - used)
        if added == 0:
            break
        # Rescaling the residual can amplify roundoff along the existing basis.
        # Project again before normalizing the retained block.
        independent = _project_out(directions[:, :added].copy(), basis[:, :used])
        basis[:, used:used + added] = np.linalg.qr(independent, mode="reduced")[0]
        start, used = used, used + added

    if used < k:
        basis[:, used:k] = _random_block(n, k - used, basis[:, :used], rng)
        used = k
    Q = basis[:, :used]
    B = A @ Q
    U, S, Vh = np.linalg.svd(B, full_matrices=False)
    V = Q @ Vh[:k, :].T
    return U[:, :k], S[:k], V
