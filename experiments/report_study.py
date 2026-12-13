"""Reproduce the factorial timing, intervals and kernel measurements in report.pdf."""

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for variable in THREAD_VARS:
    os.environ[variable] = "1"

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from experiments._benchmark import benchmark
from randsvd import dashsvd, dashsvd_ac, data, metrics
from randsvd.rsvd import _orth, _projected_svd, _shifted_step, _qr_shifted_step, _update_shift
from randsvd.test_matrices import gaussian_test_matrix

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
MATRIX_SEEDS = (12, 13, 14, 15, 16)
ALGORITHM_SEEDS = tuple(range(5))
K, S, MAX_ROUNDS, REPEATS, TARGET = 30, 10, 14, 5, 0.01
FACTORS = {"qr": ("qr", False), "svd": ("svd", False),
           "qr_shift": ("qr", True), "dash": ("svd", True)}
CASES = ((600, 500, 150, 0.4), (600, 500, 150, 1.2),
         (1200, 900, 220, 0.4), (1200, 900, 220, 1.2))
CONTRASTS = {"basis_penalty": (0, 1), "shift_on_qr": (0, 2),
             "shift_on_svd": (1, 3), "dash_vs_qr": (0, 3)}


def save_rows(path, rows):
    """Write rows with method-specific fields to one inspectable CSV."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def measure(operations, repeats=25, seed=721):
    """Warm and interleave independent kernels or short reference runs."""
    rng = np.random.default_rng(seed)
    labels = tuple(operations)
    for operation in operations.values():
        operation()
    timings = {label: [] for label in labels}
    for _ in range(repeats):
        for label in rng.permutation(labels):
            start = perf_counter()
            result = operations[label]()
            elapsed = 1000 * (perf_counter() - start)
            del result
            timings[label].append(elapsed)
    return timings


def configurations_for(A):
    yield from (
        (
            dict(method=method, power=power),
            lambda seed, b=basis, shifted=shift, q=power:
                dashsvd(A, K, S, q, seed, use_shift=shifted, basis=b),
        )
        for method, (basis, shift) in FACTORS.items()
        for power in range(MAX_ROUNDS + 1)
    )
    yield (
        dict(method="auto", power=-1),
        lambda seed: dashsvd_ac(A, K, S, 20, 0.01, seed, return_info=True),
    )


def sample_case(m, n, rank, decay):
    rows = []
    for matrix_seed in MATRIX_SEEDS:
        A, sigma = data.dense_matrix(m, n, rank, alpha=decay, seed=matrix_seed)

        def evaluate(solve, seed):
            result = solve(seed)
            scores = {"eps_sigma": metrics.eps_sigma(result[1], sigma)}
            if len(result) == 5:
                scores.update(power_used=result[3], stop_reason=result[4]["stop_reason"],
                              pve=metrics.pve_error(A, result[0], sigma))
            return scores

        samples, _ = benchmark(list(configurations_for(A)), evaluate,
                               seeds=ALGORITHM_SEEDS, repeats=REPEATS)
        if any(row["status"] != "ok" for row in samples):
            raise RuntimeError(f"Incomplete factorial design for {m}x{n}, gamma={decay}, seed={matrix_seed}")
        for row in samples:
            row.update(m=m, n=n, rank=rank, decay=decay, matrix_seed=matrix_seed)
        rows.extend(samples)
        print(f"{m}x{n}, gamma={decay}, matrix seed {matrix_seed} complete", flush=True)
    return rows


def factor_arrays(rows):
    shape = (len(FACTORS), MAX_ROUNDS + 1, len(MATRIX_SEEDS), len(ALGORITHM_SEEDS))
    errors = np.full(shape, np.nan)
    durations = np.full((*shape, REPEATS), np.nan)
    for row in rows:
        if row["method"] == "auto":
            continue
        ix = (tuple(FACTORS).index(row["method"]), row["power"],
              MATRIX_SEEDS.index(row["matrix_seed"]), ALGORITHM_SEEDS.index(row["seed"]))
        errors[ix] = row["eps_sigma"]
        durations[(*ix, row["repeat"] - 1)] = row["elapsed_ms"]
    if not (np.isfinite(errors).all() and np.isfinite(durations).all()):
        raise ValueError("Factorial timing records are incomplete")
    return errors, durations


def select(errors, durations):
    worst = errors.max(axis=(-1, -2))
    times = np.median(durations, axis=(-1, -2, -3))
    passing = np.where(worst <= TARGET, times, np.inf)
    rounds = passing.argmin(axis=1)
    selected = np.take_along_axis(passing, rounds[:, None], axis=1).ravel()
    return rounds, selected


def contrast_values(selected):
    values = {name: selected[end] - selected[start] for name, (start, end) in CONTRASTS.items()}
    return dict(values, interaction=values["shift_on_svd"] - values["shift_on_qr"])


def bootstrap(errors, durations, count=2000):
    """Pair methods, resample matrices and seeds, and redo the gate and selection."""
    rng = np.random.default_rng(731)
    nm, na = errors.shape[-2:]
    contrasts = []
    for _ in range(count):
        matrices = rng.integers(nm, size=(nm, 1))
        seeds = rng.integers(na, size=(nm, na))
        _, selected = select(errors[..., matrices, seeds], durations[..., matrices, seeds, :])
        if np.isfinite(selected).all():
            contrasts.append(contrast_values(selected))
    point = contrast_values(select(errors, durations)[1])
    return {name: dict(delta=float(value), interval=np.quantile(
        [row[name] for row in contrasts], [.025, .975]).tolist())
        for name, value in point.items()}, len(contrasts)


def summarize_case(rows):
    errors, durations = factor_arrays(rows)
    rounds, times = select(errors, durations)
    if not np.isfinite(times).all():
        raise ValueError("The 1% gate was unreachable in the recorded round budget")
    selected = {}
    for index, method in enumerate(FACTORS):
        q = int(rounds[index])
        selected[method] = dict(rounds=q, ms=times[index],
                                error=errors[index, q].max())
    heldout = {name: {"rounds": [], "pass": 0, "time": []} for name in FACTORS}
    for held in range(len(MATRIX_SEEDS)):
        train = np.arange(len(MATRIX_SEEDS)) != held
        qs, estimates = select(errors[:, :, train], durations[:, :, train])
        if not np.isfinite(estimates).all():
            raise ValueError("Training fold did not attain the specified gate")
        for index, method in enumerate(FACTORS):
            q = int(qs[index])
            profile = heldout[method]
            profile["rounds"].append(q)
            profile["pass"] += int(np.all(errors[index, q, held] <= TARGET))
            profile["time"].extend(durations[index, q, held].ravel().tolist())
    for summary in heldout.values():
        summary["pass"] = int(summary["pass"])
        summary["ms"] = float(np.median(summary.pop("time")))

    auto = [row for row in rows if row["method"] == "auto"]
    auto_once = [row for row in auto if row["repeat"] == 1]
    automatic = dict(
        ms=float(np.median([row["elapsed_ms"] for row in auto])),
        rounds=float(np.median([row["power_used"] for row in auto_once])),
        pass_sigma=int(sum(row["eps_sigma"] <= TARGET for row in auto_once)),
        pass_pve=int(sum(row["pve"] <= 0.01 for row in auto_once)),
        triggered=sum(row["stop_reason"] == "criterion_met" for row in auto_once),
        runs=len(auto_once),
        worst_sigma=float(max(row["eps_sigma"] for row in auto_once)),
    )
    intervals, valid = bootstrap(errors, durations)
    return dict(selected=selected, heldout=heldout, automatic=automatic,
                contrasts=intervals, bootstrap_valid=valid,
                time_by_round=np.median(durations, axis=(-1, -2, -3)).tolist(),
                worst_by_round=errors.max(axis=(-1, -2)).tolist())


def kernel_case(m, n, rank, decay):
    A, _ = data.dense_matrix(m, n, rank, alpha=decay, seed=MATRIX_SEEDS[0])
    width = K + S
    omega = gaussian_test_matrix((n, width), seed=0)
    Q = _orth(A @ omega)
    Y = A @ (A.T @ Q)
    alpha = float(np.linalg.svdvals(Y)[-1] / 2)
    matrices = tuple(gaussian_test_matrix((n, width), seed=seed) for seed in ALGORITHM_SEEDS)

    def separate_sketches():
        return tuple(A @ matrix for matrix in matrices)

    def batch_sketches():
        return np.split(A @ np.column_stack(matrices), len(matrices), axis=1)

    np.testing.assert_allclose(batch_sketches(), separate_sketches(), rtol=1e-10, atol=1e-12)
    operations = {
        "init": lambda: _orth(A @ gaussian_test_matrix((n, width), seed=0)),
        "multiply": lambda: A @ (A.T @ Q),
        "qr": lambda: _orth(Y),
        "svd": lambda: np.linalg.svd(Y, full_matrices=False),
        "shift_qr": lambda: _qr_shift_update(Y - alpha * Q, alpha),
        "shift_svd": lambda: _svd_shift_update(Y - alpha * Q, alpha),
        "project": lambda: _projected_svd(A, Q, K),
        "separate_sketches": separate_sketches,
        "batch_sketches": batch_sketches,
    }
    return measure(operations)


def _qr_shift_update(Y, shift):
    Q, R = np.linalg.qr(Y, mode="reduced")
    return Q, _update_shift(shift, np.linalg.svdvals(R)[-1])


def _svd_shift_update(Y, shift):
    Q, values, _ = np.linalg.svd(Y, full_matrices=False)
    return Q, _update_shift(shift, values[-1])


def compare_subspaces(m, n, rank, decay):
    A, _ = data.dense_matrix(m, n, rank, alpha=decay, seed=MATRIX_SEEDS[0])
    Q0 = _orth(A @ gaussian_test_matrix((n, K + S), seed=0))
    angle = {"zero": [], "dynamic": []}
    for shifted, label in ((False, "zero"), (True, "dynamic")):
        Q_qr = Q_svd = Q0
        mu_qr = mu_svd = 0.0
        for _ in range(MAX_ROUNDS):
            if shifted:
                Q_qr, smallest = _qr_shifted_step(A, Q_qr, mu_qr)
                mu_qr = _update_shift(mu_qr, smallest)
            else:
                Q_qr = _orth(A @ (A.T @ Q_qr))
            Q_svd, s = _shifted_step(A, Q_svd, mu_svd)
            if shifted:
                mu_svd = _update_shift(mu_svd, s[-1])
            # Compute sin(theta) by projection for accuracy at small angles.
            angle[label].append(float(np.linalg.norm(Q_svd - Q_qr @ (Q_qr.T @ Q_svd), ord=2)))
    return {key: max(values) for key, values in angle.items()}


def write_summary(raw, kernels, elapsed=None):
    summaries = []
    for m, n, rank, decay in CASES:
        key = (m, n, decay)
        samples = [row for row in raw if (row["m"], row["n"], row["decay"]) == key]
        summary = summarize_case(samples)
        summary.update(m=m, n=n, rank=rank, decay=decay,
                       angles=compare_subspaces(m, n, rank, decay))
        component = {}
        for row in kernels:
            if (row["m"], row["n"], row["decay"]) == key:
                component.setdefault(row["kernel"], []).append(row["ms"])
        summary["kernel_ms"] = {key: float(np.median(vals)) for key, vals in component.items()}
        summaries.append(summary)
    environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                       platform=platform.platform(), blas=np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
                       threads={key: os.environ[key] for key in THREAD_VARS}, seconds=elapsed,
                       timed_seconds=sum(float(row["elapsed_ms"]) for row in raw) / 1000)
    (RAW / "study_factorial.json").write_text(
        json.dumps(dict(cases=summaries, environment=environment), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run():
    start = perf_counter()
    raw, kernels = [], []
    for m, n, rank, decay in CASES:
        raw.extend(sample_case(m, n, rank, decay))
        component = kernel_case(m, n, rank, decay)
        kernels.extend(dict(m=m, n=n, decay=decay, kernel=key, repeat=rep, ms=val)
                       for key, values in component.items() for rep, val in enumerate(values, 1))
    elapsed = perf_counter() - start
    save_rows(RAW / "study_factorial_timings.csv", raw)
    save_rows(RAW / "study_kernel_timings.csv", kernels)
    write_summary(raw, kernels, elapsed)
    print(f"Report study completed in {perf_counter() - start:.1f} s", flush=True)


def summarize_saved():
    converters = {"m": int, "n": int, "decay": float, "matrix_seed": int, "power": int,
                  "seed": int, "repeat": int, "eps_sigma": float, "elapsed_ms": float,
                  "ms": float, "pve": float, "power_used": int}

    def load(name):
        with (RAW / name).open(encoding="utf-8", newline="") as f:
            return [{key: converters[key](value) if value and key in converters else value
                     for key, value in row.items()} for row in csv.DictReader(f)]

    write_summary(load("study_factorial_timings.csv"), load("study_kernel_timings.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true", help="Regenerate the summary from saved timings")
    if parser.parse_args().summarize:
        summarize_saved()
    else:
        run()
