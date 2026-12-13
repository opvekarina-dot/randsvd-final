"""Error metrics for low-rank approximations."""

import numpy as np


def _normalized_error(error, scale):
    """Return zero for an exact match at zero scale, infinity otherwise."""
    error, scale = np.broadcast_arrays(error, scale)
    result = np.where(error == 0, 0.0, np.inf)
    np.divide(error, scale, out=result, where=scale != 0)
    return result[()] if result.ndim == 0 else result


def reconstruct(U, S, V):
    return (U * S) @ V.T


def spectral_norm_error(A, U, S, V):
    return np.linalg.norm(A - reconstruct(U, S, V), 2)


def frobenius_norm_error(A, U, S, V):
    return np.linalg.norm(A - reconstruct(U, S, V), "fro")


def relative_error(A, U, S, V, ord=2):
    """Exact relative error. Densifies sparse inputs for the norms."""
    from scipy.sparse import issparse

    dense = A.toarray() if issparse(A) else A
    err = np.linalg.norm(dense - reconstruct(U, S, V), ord)
    return _normalized_error(err, np.linalg.norm(dense, ord))


def singular_value_errors(S_approx, S_true):
    S_true = S_true[: len(S_approx)]
    abs_err = np.abs(S_approx - S_true)
    rel_err = _normalized_error(abs_err, S_true)
    return abs_err, rel_err


def principal_angles(Ua, Ub):
    C = Ua.T @ Ub
    _, s, _ = np.linalg.svd(C)
    s = np.clip(s, 0.0, 1.0)
    return np.arccos(s)


def max_subspace_angle(Ua, Ub):
    return float(principal_angles(Ua, Ub)[-1])


def error_bound_ratio(A, U, S, V, S_true, k):
    optimal = _tail_singular_value(A, S_true, k)
    return _normalized_error(spectral_norm_error(A, U, S, V), optimal)


def eps_spec(A, U, S, V, S_true, k):
    optimal = _tail_singular_value(A, S_true, k)
    return _normalized_error(spectral_norm_error(A, U, S, V) - optimal, optimal)


def eps_sigma(S_approx, S_true):
    _, rel_err = singular_value_errors(S_approx, S_true)
    return float(np.max(rel_err))


def _tail_singular_value(A, S_true, k):
    if k == min(A.shape):
        return 0.0
    if len(S_true) <= k:
        raise ValueError("S_true must include the (k+1)th reference singular value")
    return S_true[k]


def pve_error(A, U, S_true):
    """epsilon_PVE = max_i |u_i^T AA^T u_i - uhat_i^T AA^T uhat_i| / sigma_{k+1}^2.

    Here u_i are the true left singular vectors (Rayleigh quotient sigma_i^2)
    and uhat_i are the columns of the computed U.
    """
    k = U.shape[1]
    denom = _tail_singular_value(A, S_true, k) ** 2
    AT_U = A.T @ U
    rayleigh = np.sum(AT_U * AT_U, axis=0)
    worst = np.max(np.abs(S_true[:k] ** 2 - rayleigh))
    return _normalized_error(worst, denom)


def psnr(A, U, S, V):
    Ak = reconstruct(U, S, V)
    mse = np.mean((A - Ak) ** 2)
    if mse == 0:
        return np.inf
    peak = float(np.max(A)) - float(np.min(A))
    return 10.0 * np.log10(peak ** 2 / mse)
