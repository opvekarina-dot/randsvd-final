"""Core randomized SVD routines (dense and sparse aware).

All routines return the rank-``k`` approximation ``U diag(S) V^T`` with
``U`` of shape ``(m, k)``, ``S`` of shape ``(k,)`` and ``V`` of shape
``(n, k)`` (columns of V are right singular vectors).
"""

from numbers import Real

import numpy as np

from ._validation import integer_at_least, matrix_shape_and_rank
from .test_matrices import test_matrix


def _orth(X):
    Q, _ = np.linalg.qr(X, mode="reduced")
    return Q


def _projected_svd(A, Q, k):
    B = (A.T @ Q).T  # Q.T @ A, including for sparse inputs
    Uhat, S, Vh = np.linalg.svd(B, full_matrices=False)
    return Q @ Uhat[:, :k], S[:k], Vh[:k, :].T


def _shifted_block(A, Q, shift):
    Y = A @ (A.T @ Q)
    if shift:
        Y -= shift * Q
    return Y


def _shifted_step(A, Q, shift):
    Y = _shifted_block(A, Q, shift)
    Q, S, _ = np.linalg.svd(Y, full_matrices=False)
    return Q, S


def _update_shift(shift, smallest):
    if smallest > shift:
        return (smallest + shift) / 2.0
    return shift


def rsvd(A, k, p=10, q=0, omega="gaussian", seed=None, reorthogonalize=True):
    """Halko-Martinsson-Tropp randomized SVD with a one-sided QR variant.

    ``A`` may be a dense ndarray or a scipy.sparse matrix. The sketch dimension
    is ``min(k + p, *A.shape)``. With ``reorthogonalize=True``, apply QR on
    the left side between power steps.
    """
    m, n, k = matrix_shape_and_rank(A, k)
    p = integer_at_least(p, "p", 0)
    q = integer_at_least(q, "q", 0)
    l = min(k + p, m, n)
    Omega = test_matrix(omega, (n, l), seed=seed)
    Y = A @ Omega

    if q > 0 and reorthogonalize:
        for _ in range(q):
            Q, _ = np.linalg.qr(Y, mode="reduced")
            Y = A @ (A.T @ Q)
    elif q > 0:
        for _ in range(q):
            Y = A @ (A.T @ Y)

    return _projected_svd(A, _orth(Y), k)


def _qr_shifted_step(A, Q, shift):
    Q, R = np.linalg.qr(_shifted_block(A, Q, shift), mode="reduced")
    smallest = np.linalg.svdvals(R)[-1]
    return Q, smallest


def dashsvd(A, k, s=10, p=1, seed=None, *, use_shift=True, basis="svd"):
    """Randomized SVD with dynamic shifts (dashSVD, Algorithm 2).

    Feng, Yu, Xie, Tang, "Algorithm 1043: Faster Randomized SVD with Dynamic
    Shifts", ACM TOMS 50(2), 2024, arXiv:2404.09276.

    Setting use_shift=False keeps the shift at zero while using the same
    initialization, per-step SVD, and final projection as dashSVD.
    With basis="qr", the reduced QR basis replaces the left singular vectors.
    The dynamic rule then obtains the smallest singular value from the
    square triangular factor R, whose singular values equal those of Y.
    """
    m, n, k = matrix_shape_and_rank(A, k)
    s = integer_at_least(s, "s", 0)
    p = integer_at_least(p, "p", 0)
    if basis not in ("svd", "qr"):
        raise ValueError("basis must be 'svd' or 'qr'")
    if basis == "qr" and not use_shift:
        return rsvd(A, k, p=s, q=p, seed=seed)
    l = min(k + s, m, n)
    Omega = test_matrix("gaussian", (n, l), seed=seed)
    Q = _orth(A @ Omega)

    alpha = 0.0
    for _ in range(p):
        if basis == "qr":
            Q, smallest = _qr_shifted_step(A, Q, alpha)
        else:
            Q, Shat = _shifted_step(A, Q, alpha)
            smallest = Shat[-1]
        if use_shift:
            alpha = _update_shift(alpha, smallest)

    return _projected_svd(A, Q, k)


def dashsvd_ac(A, k, s=10, p_max=20, tol=1e-2, seed=None, *, return_info=False):
    """dashSVD with a guarded, PVE-inspired early stopping rule.

    Compare consecutive estimates of the squared singular values, using the
    shift that produced each estimate. Require two consecutive comparisons
    below ``tol`` and a resolvable estimate of the squared tail singular value.
    The condition monitors convergence. Actual PVE needs a reference spectrum.

    Reserve at least one extra sketch column when available. A full-width
    sketch skips the power loop. Return ``(U, S, V, n_iter)`` as before.
    With ``return_info=True``, append a dict containing ``stop_reason``
    (``criterion_met``, ``iteration_limit`` or ``full_sketch``) and the last
    iteration's ``criterion`` value, or ``None`` when unavailable.
    """
    m, n, k = matrix_shape_and_rank(A, k)
    s = integer_at_least(s, "s", 0)
    p_max = integer_at_least(p_max, "p_max", 0)
    if isinstance(tol, bool) or not isinstance(tol, Real) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive number")
    l = min(k + max(s, 1), m, n)
    Omega = test_matrix("gaussian", (n, l), seed=seed)
    Q = _orth(A @ Omega)

    full_sketch = l == min(m, n)
    stop_reason = "full_sketch" if full_sketch else "iteration_limit"
    alpha = 0.0
    previous = None
    criterion = None
    consecutive = 0
    n_iter = 0

    for n_iter in range(1, (0 if full_sketch else p_max) + 1):
        Q, Shat = _shifted_step(A, Q, alpha)
        estimate = Shat + alpha
        tail = estimate[k]
        resolution = np.finfo(Shat.dtype).eps * max(m, n) * estimate[0]
        criterion = None
        if previous is not None and tail > resolution:
            criterion = float(np.max(np.abs(previous[:k] - estimate[:k])) / tail)

        consecutive = consecutive + 1 if criterion is not None and criterion <= tol else 0
        if consecutive == 2:
            stop_reason = "criterion_met"
            break

        previous = estimate
        alpha = _update_shift(alpha, Shat[-1])

    result = (*_projected_svd(A, Q, k), n_iter)
    if return_info:
        return (*result, {"stop_reason": stop_reason, "criterion": criterion})
    return result


def rsvd_shifted(A, k, s=10, p=1, seed=None, dynamic=True):
    """Shifted-power randomized SVD with a fixed or dynamic shift.

    ``dynamic=False`` fixes the shift once at the first step (the comparison
    scheme in Section 4.1 of the dashSVD paper); ``dynamic=True`` is the
    dynamic shift of Algorithm 2.
    """
    m, n, k = matrix_shape_and_rank(A, k)
    s = integer_at_least(s, "s", 0)
    p = integer_at_least(p, "p", 0)
    l = min(k + s, m, n)
    Omega = test_matrix("gaussian", (n, l), seed=seed)
    Q = _orth(A @ Omega)

    alpha = 0.0
    for j in range(p):
        Q, Shat = _shifted_step(A, Q, alpha)
        if dynamic or j == 0:
            alpha = _update_shift(alpha, Shat[-1])

    return _projected_svd(A, Q, k)
