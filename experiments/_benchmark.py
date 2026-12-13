"""Common timing and selection protocol for the matched-accuracy experiments."""

import time

import numpy as np
from scipy.sparse.linalg import ArpackError


def benchmark(configurations, evaluate, *, seeds, repeats=5, schedule_seed=721):
    """Warm each configuration through evaluation, then interleave timed runs.

    Each configuration consists of a settings dict and a callable of the
    algorithm seed. Evaluation is untimed and returns the measured metrics.
    A numerical failure is recorded and rules out that seed for selection.
    """
    rng = np.random.default_rng(schedule_seed)
    raw, summaries = [], []
    scores_by_config = [[] for _ in configurations]
    for seed in seeds:
        active = {}
        samples_by_config = [[] for _ in configurations]
        for idx in rng.permutation(len(configurations)):
            settings, solve = configurations[idx]
            try:
                active[idx] = evaluate(solve, seed)
            except (ArpackError, np.linalg.LinAlgError) as error:
                raw.append(dict(**settings, seed=seed, repeat=None, position=None,
                                status="solver_failure", detail=str(error), elapsed_ms=None))

        for repeat in range(1, repeats + 1):
            for position, idx in enumerate(rng.permutation(list(active)), start=1):
                settings, solve = configurations[idx]
                status, detail, elapsed = "ok", "", None
                try:
                    t0 = time.perf_counter()
                    result = solve(seed)
                    elapsed = (time.perf_counter() - t0) * 1000
                    del result
                    samples_by_config[idx].append(elapsed)
                except (ArpackError, np.linalg.LinAlgError) as error:
                    status, detail = "solver_failure", str(error)
                raw.append(dict(**settings, **active[idx], seed=seed, repeat=repeat,
                                position=position, status=status, detail=detail, elapsed_ms=elapsed))

        for idx, scores in active.items():
            samples = samples_by_config[idx]
            if len(samples) == repeats:
                scores_by_config[idx].append((scores, samples))

    for (settings, _), group in zip(configurations, scores_by_config, strict=True):
        samples = [ms for _, timings in group for ms in timings]
        q1, median, q3 = np.quantile(samples, [0.25, 0.5, 0.75]) if samples else (None,) * 3
        worst = {
            f"worst_{name}": max(scores[name] for scores, _ in group)
            for name in ("eps_sigma", "pve", "residual")
            if group and name in group[0][0]
        }
        summaries.append(dict(**settings, **worst, seeds=len(seeds), completed=len(group),
                              sample_count=len(samples), median_ms=median, q1_ms=q1, q3_ms=q3))
    return raw, summaries


def fastest_at_threshold(configurations, target):
    """Select the fastest complete configuration within the worst-seed threshold."""
    complete = [row for row in configurations if row["completed"] == row["seeds"]]
    passing = [row for row in complete if row["worst_eps_sigma"] <= target]
    if passing:
        selected = min(passing, key=lambda row: row["median_ms"])
        return dict(status="attained", target=target, **selected)
    if complete:
        selected = min(complete, key=lambda row: row["worst_eps_sigma"])
        return dict(status="not_attained", target=target, **selected)
    selected = max(configurations, key=lambda row: row["completed"])
    return dict(status="solver_failure", target=target, **selected)
