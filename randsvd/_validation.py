"""Shared argument checks for the real-valued SVD routines."""

from numbers import Integral

import numpy as np


def integer_at_least(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def matrix_shape_and_rank(A, k):
    shape = getattr(A, "shape", ())
    if len(shape) != 2 or min(shape) == 0:
        raise ValueError("A must be a nonempty two-dimensional matrix")
    if np.issubdtype(getattr(A, "dtype", float), np.complexfloating):
        raise ValueError("A must be real-valued")
    k = integer_at_least(k, "k", 1)
    if k > min(shape):
        raise ValueError("k must be <= min(A.shape)")
    m, n = shape
    return m, n, k
