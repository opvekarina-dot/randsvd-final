"""Random test matrices used as sketching operators."""

import numpy as np


def gaussian_test_matrix(shape, seed=None, dtype=np.float64):
    """Independent standard normal entries."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(dtype)


def rademacher_test_matrix(shape, seed=None, dtype=np.float64):
    """Independent entries uniform on {-1, +1}."""
    rng = np.random.default_rng(seed)
    return (2 * rng.integers(0, 2, size=shape) - 1).astype(dtype)


def test_matrix(kind, shape, seed=None, dtype=np.float64):
    """Factory for test matrices."""
    if kind == "gaussian":
        return gaussian_test_matrix(shape, seed=seed, dtype=dtype)
    if kind == "rademacher":
        return rademacher_test_matrix(shape, seed=seed, dtype=dtype)
    raise ValueError(f"unknown test matrix kind: {kind!r}")
