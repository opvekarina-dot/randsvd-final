"""Reproduce the supplemental library, memory and numerical stress tests."""

from experiments.report_study import RAW, TARGET, measure

import argparse
import csv
import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import svds

from randsvd import dashsvd, data, metrics
from randsvd.rsvd import _orth, _projected_svd, _shifted_step, _update_shift
from randsvd.test_matrices import gaussian_test_matrix

COMPARISON_SEEDS = (0, 1, 2)


def median_time(operations, repeats=5):
    return {name: float(np.median(values)) for name, values in measure(operations, repeats).items()}


def solver(A, k, mode, rounds, seed):
    if mode == "full":
        U, s, Vh = np.linalg.svd(A, full_matrices=False)
        return U[:, :k], s[:k], Vh[:k].T
    if mode == "arpack":
        U, s, Vh = svds(A, k=k, tol=0.001, solver="arpack", rng=seed)
        order = np.argsort(s)[::-1]
        return U[:, order], s[order], Vh[order].T
    if mode == "sklearn":
        from sklearn.utils.extmath import randomized_svd
        U, s, Vh = randomized_svd(A, n_components=k, n_oversamples=10, n_iter=rounds,
                                  random_state=seed)
        return U, s, Vh.T
    return dashsvd(A, k, s=10, p=rounds, seed=seed, basis="qr", use_shift=mode == "qr_shift")


def first_pass(A, sigma, k, mode, budget=14):
    for rounds in range(budget + 1):
        error = max(metrics.eps_sigma(solver(A, k, mode, rounds, seed)[1], sigma)
                    for seed in COMPARISON_SEEDS)
        if error <= TARGET:
            return dict(rounds=rounds, error=error)
    return dict(rounds=None, error=error)


def libraries_and_rank():
    import sklearn

    A, sigma = data.dense_matrix(1200, 900, 220, alpha=0.4, seed=12)
    full_error = metrics.eps_sigma(solver(A, 30, "full", None, 0)[1], sigma)
    scan = []
    for k in (5, 15, 30, 50, 90, 120, 150):
        cells = {mode: first_pass(A, sigma, k, mode) for mode in ("qr", "qr_shift")}
        times = median_time({
            mode: lambda meth=mode, q=cell["rounds"]: solver(A, k, meth, q, 0)
            for mode, cell in cells.items() if cell["rounds"] is not None
        })
        for mode, cell in cells.items():
            cell["ms"] = times.get(mode)
        scan.append(dict(k=k, **cells))
    library = {
        "full": dict(error=full_error, rounds=None),
        "sklearn": first_pass(A, sigma, 30, "sklearn"),
        "arpack": dict(rounds=None, error=max(metrics.eps_sigma(
            solver(A, 30, "arpack", None, seed)[1], sigma) for seed in COMPARISON_SEEDS)),
    }
    k30 = next(row for row in scan if row["k"] == 30)
    all_methods = dict(library, qr=k30["qr"], qr_shift=k30["qr_shift"])
    timings = measure({
        mode: lambda meth=mode, q=cell["rounds"]: solver(A, 30, meth, q, 0)
        for mode, cell in all_methods.items()
        if cell["rounds"] is not None or mode in ("full", "arpack")
    }, repeats=5)
    for mode, cell in all_methods.items():
        samples = timings.get(mode)
        cell["ms"] = float(np.median(samples)) if samples is not None else None
    return dict(full_ms=library["full"]["ms"], rank_scan=scan, library=library,
                benchmark_ms=timings, sklearn=sklearn.__version__)


def peak_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS uses bytes; Linux uses KiB.
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def memory_worker(mode, rounds):
    A, sigma = data.dense_matrix(5000, 3000, 220, alpha=0.4, seed=12)
    before = peak_mib()
    operation = lambda: solver(A, 50, mode, rounds, 0)
    U, values, V = operation()
    error_seed0 = metrics.eps_sigma(values, sigma)
    del U, values, V
    timing = []
    for _ in range(3):
        begin = perf_counter()
        result = operation()
        timing.append(1000 * (perf_counter() - begin))
        del result
    return dict(ms=float(np.median(timing)), samples_ms=timing, peak_mib=peak_mib(), input_peak_mib=before,
                rounds=rounds, error_seed0=error_seed0)


def large_matrix():
    A, sigma = data.dense_matrix(5000, 3000, 220, alpha=0.4, seed=12)
    selected = {mode: first_pass(A, sigma, 50, mode, budget=12) for mode in ("qr", "qr_shift")}
    del A
    selected["full"] = dict(rounds=None)
    for mode, summary in selected.items():
        if summary["rounds"] is not None or mode == "full":
            command = [sys.executable, "-m", "experiments.report_extensions", "--memory-worker", mode]
            if summary["rounds"] is not None:
                command.extend(("--rounds", str(summary["rounds"])))
            output = subprocess.check_output(command, text=True)
            summary.update(json.loads(output))
        print(f"Large matrix {mode} complete", flush=True)
    return selected


def clusters():
    rng = np.random.default_rng(12)
    U = _orth(rng.standard_normal((600, 150)))
    V = _orth(rng.standard_normal((500, 150)))
    k = 30
    sigma = np.arange(1, 151, dtype=float) ** -0.4
    sigma[25:35] = sigma[k - 1] * (1 + np.linspace(4.5e-6, -4.5e-6, 10))
    A = (U * sigma) @ V.T
    reference = U[:, :k]
    results = {}
    for mode in ("qr", "qr_shift"):
        selected = first_pass(A, sigma, k, mode, budget=12)
        q = selected["rounds"]
        if q is not None:
            estimated, values, right = solver(A, k, mode, q, 0)
            normal = estimated - reference @ (reference.T @ estimated)
            sine = min(1., np.linalg.norm(normal, ord=2))
            selected["angle_deg"] = float(np.degrees(np.arcsin(sine)))
            selected["residual_ratio"] = float(np.linalg.norm(A - (estimated * values) @ right.T, ord=2) / sigma[k])
            selected["angle_seed"] = 0
        results[mode] = selected
    return dict(relative_gap=float((sigma[k-1]-sigma[k])/sigma[k-1]), results=results)


def update_at_rate(shift, smallest, weight):
    return shift + weight * (smallest - shift) if smallest > shift else shift


def guarded_path(A, sigma, seed, weight, rounds=8):
    def estimate(basis):
        return np.linalg.svdvals(A.T @ basis)[29]

    Q = _orth(A @ gaussian_test_matrix((A.shape[1], 40), seed=seed))
    safe = proposed = 0.
    score = estimate(Q) if weight > .5 else None
    errors, fallback = [], 0
    for iteration in range(rounds + 1):
        errors.append(metrics.eps_sigma(_projected_svd(A, Q, 30)[1], sigma))
        if iteration == rounds:
            break
        updated, values = _shifted_step(A, Q, proposed)
        if weight > .5:
            trial = estimate(updated)
            if proposed != safe and trial <= score * (1. + 1e-12):
                proposed = safe
                updated, values = _shifted_step(A, Q, proposed)
                trial = estimate(updated)
                fallback += 1
            score = trial
        Q = updated
        safe = _update_shift(proposed, values[-1])
        proposed = update_at_rate(proposed, values[-1], weight)
    return errors, fallback


def shift_sensitivity():
    A, sigma = data.dense_matrix(1200, 900, 220, alpha=0.4, seed=12)
    rows = []
    for weight in (0.5, 0.75, 0.9):
        paths = [guarded_path(A, sigma, seed, weight) for seed in range(5)]
        worst = np.max([errors for errors, _ in paths], axis=0)
        indices = np.flatnonzero(worst <= TARGET)
        rows.append(dict(weight=weight, first_round=int(indices[0]) if indices.size else None,
                         worst_by_round=worst.tolist(), fallbacks=sum(count for _, count in paths)))
    return rows


def trace_failed_stop():
    with (RAW / "E9_accuracy_control.csv").open(encoding="utf-8", newline="") as f:
        miss = next(row for row in csv.DictReader(f)
                    if row["attained"] == "0" and row["stop_reason"] == "criterion_met")
    gamma, tolerance = float(miss["alpha"]), float(miss["tol"])
    k, s, seed, stop = (int(miss[key]) for key in ("k", "s", "seed", "n_iter"))
    A, sigma = data.dense_matrix(500, 400, 120, alpha=gamma, seed=int(miss["matrix_seed"]))
    Q = _orth(A @ gaussian_test_matrix((A.shape[1], k+s), seed=seed))
    shift = 0.
    trace = []
    previous = None
    for iteration in range(1, stop + 2):
        Q, values = _shifted_step(A, Q, shift)
        estimate = values + shift
        tail = estimate[k]
        resolution = np.finfo(values.dtype).eps * max(A.shape) * estimate[0]
        criterion = np.max(np.abs(previous[:k] - estimate[:k])) / tail if previous is not None else None
        U, approx, _ = _projected_svd(A, Q, k)
        trace.append(dict(iteration=iteration, shift=shift, tail=tail, resolution=resolution,
                          criterion=criterion, pve=metrics.pve_error(A, U, sigma),
                          sigma_error=metrics.eps_sigma(approx, sigma)))
        previous = estimate
        shift = _update_shift(shift, values[-1])
    np.testing.assert_allclose(trace[stop-1]["pve"], float(miss["pve"]), rtol=1e-8)
    return dict(decay=gamma, seed=seed, tol=tolerance, stop=stop, trace=trace)


def run():
    start = perf_counter()
    results = {"libraries": libraries_and_rank()}
    print("Dense library baselines and rank scan complete", flush=True)
    results["memory"] = large_matrix()
    results["clusters"] = clusters()
    results["shift_sensitivity"] = shift_sensitivity()
    results["missed_stop"] = trace_failed_stop()
    results["seconds"] = perf_counter() - start
    path = RAW / "study_extensions.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Supplementary experiments completed in {results['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-worker", choices=("qr", "qr_shift", "full"))
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    if args.memory_worker:
        print(json.dumps(memory_worker(args.memory_worker, args.rounds)))
    else:
        run()
