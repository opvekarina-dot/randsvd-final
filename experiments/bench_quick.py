"""Quick benchmark: same pass budget, basic vs shifted vs dynamic-shift rSVD.

The count includes the initial sketch and final projected matrix.
Run from the project root with ``python -m experiments.bench_quick``.
"""

import time

import numpy as np

from randsvd import rsvd, dashsvd, rsvd_shifted
from randsvd import data, metrics
from experiments._access import MatrixAccess


def timed(fn, *args, repeats=5):
    fn(*args)  # warm-up / JIT-agnostic
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run_case(m, n, rank, alpha, k=30, s=10, power=2, seed=0):
    A, spectrum = data.dense_matrix(m, n, rank, alpha=alpha, seed=seed)
    optimal = spectrum[k]

    row = {"shape": f"{m}x{n}", "alpha": alpha}
    for name, fn in [
        ("rsvd", lambda matrix: rsvd(matrix, k, p=s, q=power, seed=seed)),
        ("shifted_fixed", lambda matrix: rsvd_shifted(matrix, k, s=s, p=power, seed=seed, dynamic=False)),
        ("dashsvd", lambda matrix: dashsvd(matrix, k, s=s, p=power, seed=seed)),
    ]:
        traced = MatrixAccess(A)
        U, S, V = fn(traced)
        err = metrics.spectral_norm_error(A, U, S, V)
        t = timed(fn, A)
        row[name] = f"{err/optimal:6.3f} ({t*1e3:5.1f}ms, {traced.summary()['passes']} passes)"
    return row


def main():
    k, s, power = 30, 10, 2
    print(f"target rank k={k}, oversampling s={s}, power iterations={power}\n")
    print("ratio_to_opt = computed spectral error / optimal (Eckart-Young) error; "
          "closer to 1.000 is better.\n")

    header = f"{'shape':>12s} {'alpha':>6s} | " + " | ".join(
        f"{n:>30s}" for n in ["rsvd", "shifted_fixed", "dashsvd"])
    print(header)
    print("-" * len(header))

    for alpha in (0.5, 0.8, 1.0, 1.5):
        r = run_case(1500, 1200, 200, alpha, k=k, s=s, power=power)
        print(f"{r['shape']:>12s} {r['alpha']:>6.1f} | " + " | ".join(
              f"{r[n]:>30s}" for n in ["rsvd", "shifted_fixed", "dashsvd"]))


if __name__ == "__main__":
    main()
