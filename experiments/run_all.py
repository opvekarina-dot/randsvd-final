"""Run the main experiments and save figures and raw records.

From the project root: ``python -m experiments.run_all``.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import scipy
from scipy.io import mmread
import scipy.sparse.linalg as spla

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments._access import MatrixAccess
from experiments._benchmark import benchmark, fastest_at_threshold
from randsvd import rsvd, dashsvd, dashsvd_ac, rsvd_shifted, block_krylov_svd
from randsvd import plotstyle
plotstyle.apply()
from randsvd import metrics, data

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "results", "figures")
RAW = os.path.join(ROOT, "results", "raw")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RAW, exist_ok=True)


def savefig(fig, name):
    for ax in fig.get_axes():
        plotstyle.decorate(ax)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("  figure:", name)


def save_csv(rows, name):
    import csv
    path = os.path.join(RAW, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("  raw:", name)


def timeit(fn, repeats=5):
    fn()  # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    return ts


def record_timings(rows, method, samples, **config):
    for repeat, elapsed in enumerate(samples, start=1):
        rows.append(dict(method=method, **config, repeat=repeat, elapsed_ms=elapsed))
    return float(np.median(samples))


# ----------------------------------------------------------------------
def E1_correctness():
    print("[E1] correctness: singular values & error vs power parameter")
    m, n, rank = 500, 400, 100
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=2.0, seed=1)
    U_ref, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    S_true = S_full[:k]
    opt = S_full[k]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(np.arange(1, k + 1), S_true, "k-o", ms=4, label="真实奇异值")
    U, S, V = dashsvd(A, k, s=s, p=2, seed=0)
    ax[0].plot(np.arange(1, k + 1), S, "r--s", ms=3, label="dashSVD p=2")
    U, S, V = dashsvd(A, k, s=s, p=0, seed=0)
    ax[0].plot(np.arange(1, k + 1), S, "b--^", ms=3, label="dashSVD p=0")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("奇异值序号 i")
    ax[0].set_ylabel(r"$\sigma_i$")
    ax[0].legend()
    ax[0].set_title("奇异值对比")

    ps = [0, 1, 2, 3, 4]
    r_rsvd, r_dash = [], []
    for p in ps:
        U, S, V = rsvd(A, k, p=s, q=p, seed=0)
        r_rsvd.append(metrics.spectral_norm_error(A, U, S, V) / opt)
        U, S, V = dashsvd(A, k, s=s, p=p, seed=0)
        r_dash.append(metrics.spectral_norm_error(A, U, S, V) / opt)
    ax[1].plot(ps, r_rsvd, "o-", label="rsvd (幂迭代)")
    ax[1].plot(ps, r_dash, "s-", label="dashSVD (动态移位)")
    ax[1].axhline(1.0, color="gray", ls=":", lw=1)
    ax[1].set_xlabel("幂迭代次数 q / p")
    ax[1].set_ylabel("误差 / 最优误差 (Eckart-Young)")
    ax[1].set_yscale("log")
    ax[1].legend()
    ax[1].set_title("误差随迭代次数的收敛")
    savefig(fig, "E1_correctness.png")

    rows = []
    for p in ps:
        U, S, V = rsvd(A, k, p=s, q=p, seed=0)
        rows.append(dict(method="rsvd", q=p, ratio=metrics.spectral_norm_error(A, U, S, V) / opt,
                         eps_sigma=metrics.eps_sigma(S, S_true)))
        U, S, V = dashsvd(A, k, s=s, p=p, seed=0)
        rows.append(dict(method="dashsvd", q=p, ratio=metrics.spectral_norm_error(A, U, S, V) / opt,
                         eps_sigma=metrics.eps_sigma(S, S_true)))
    save_csv(rows, "E1_correctness.csv")


def E2_reorth():
    print("[E2] effect of reorthogonalization in the power iteration")
    m, n, rank = 600, 500, 100
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=1.0, seed=2)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 30, 10
    opt = S_full[k]
    qs = [0, 1, 2, 3, 4, 5]
    naive, sub = [], []
    for q in qs:
        U, S, V = rsvd(A, k, p=s, q=q, seed=0, reorthogonalize=False)
        naive.append(metrics.spectral_norm_error(A, U, S, V) / opt)
        U, S, V = rsvd(A, k, p=s, q=q, seed=0, reorthogonalize=True)
        sub.append(metrics.spectral_norm_error(A, U, S, V) / opt)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(qs, naive, "o-", label="不重正交化")
    ax.plot(qs, sub, "s-", label="每步重正交化 (子空间迭代)")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("幂迭代次数 q")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("重正交化对数值稳定性的影响")
    savefig(fig, "E2_reorth.png")
    save_csv([dict(q=q, naive=na, subspace=su) for q, na, su in zip(qs, naive, sub)],
             "E2_reorth.csv")


def E3_fixed_dynamic():
    print("[E3] fixed vs dynamic shift (slow spectrum)")
    m, n, rank = 1500, 1200, 300
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.5, seed=3)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    opt = S_full[k]
    ps = [1, 2, 3, 4, 5]
    fixed, dyn, base, zero = [], [], [], []
    for p in ps:
        U, S, V = rsvd_shifted(A, k, s=s, p=p, seed=0, dynamic=False)
        fixed.append(metrics.spectral_norm_error(A, U, S, V) / opt)
        U, S, V = rsvd_shifted(A, k, s=s, p=p, seed=0, dynamic=True)
        dyn.append(metrics.spectral_norm_error(A, U, S, V) / opt)
        U, S, V = rsvd(A, k, p=s, q=p, seed=0)
        base.append(metrics.spectral_norm_error(A, U, S, V) / opt)
        U, S, V = dashsvd(A, k, s=s, p=p, seed=0, use_shift=False)
        zero.append(metrics.spectral_norm_error(A, U, S, V) / opt)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ps, base, "o-", label="rsvd 幂迭代")
    ax.plot(ps, fixed, "s-", label="固定移位")
    ax.plot(ps, dyn, "^-", label="动态移位 (dashSVD)")
    ax.plot(ps, zero, "d--", label="零移位 SVD")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("幂迭代次数")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("慢衰减谱上移位策略对比 (α=0.5)")
    savefig(fig, "E3_fixed_dynamic.png")
    save_csv([dict(p=p, rsvd=b, fixed=f, dynamic=d, svd_zero=z)
              for p, b, f, d, z in zip(ps, base, fixed, dyn, zero)],
             "E3_fixed_dynamic.csv")


def E4_error_vs_passes():
    print("[E4] error vs passes: rsvd / dashSVD / block-Krylov")
    m, n, rank = 2000, 1500, 400
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.6, seed=4)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    opt = S_full[k]
    qs = [0, 1, 2, 3, 4]
    methods = {
        "rsvd": lambda matrix, q: rsvd(matrix, k, p=s, q=q, seed=0),
        "dashsvd": lambda matrix, q: dashsvd(matrix, k, s=s, p=q, seed=0),
        "block_krylov": lambda matrix, q: block_krylov_svd(matrix, k, b=k+s, q=q, seed=0),
    }
    rows = []
    for name, run in methods.items():
        for q in qs:
            traced = MatrixAccess(A)
            U, S, V = run(traced, q)
            ratio = metrics.spectral_norm_error(A, U, S, V) / opt
            rows.append(dict(method=name, q=q, k=k, block_width=k+s, ratio=ratio,
                             **traced.summary()))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.75), sharey=True, layout="constrained")
    for ax, cost, label in zip(axes, ("passes", "block_columns"),
                               (r"$A$ 或 $A^\mathrm{T}$ 的块乘次数", "参与矩阵乘法的块列总数")):
        for name, legend, marker in (("rsvd", "rSVD", "o-"), ("dashsvd", "dashSVD", "s-"),
                                     ("block_krylov", "块 Krylov", "^-")):
            selected = [row for row in rows if row["method"] == name]
            ax.plot([row[cost] for row in selected], [row["ratio"] - 1 for row in selected],
                    marker, label=legend)
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xlabel(label)
        ax.axhline(0.0, color="gray", ls=":", lw=1)
    axes[0].set_ylabel("谱误差比 − 1")
    axes[1].legend()
    savefig(fig, "E4_error_vs_passes.png")
    save_csv(rows, "E4_error_vs_passes.csv")


def E5_scaling():
    print("[E5] scaling of running time with matrix size")
    k, s = 30, 10
    ns = [500, 1000, 2000, 4000]
    rows, timings = [], []
    for n in ns:
        m = n + 200
        A, _ = data.dense_matrix(m, n, 200, decay="poly", alpha=1.0, seed=5)
        config = dict(m=m, n=n, k=k, sketch_width=k+s, power=2, seed=0)
        t_rsvd = record_timings(timings, "rsvd", timeit(lambda: rsvd(A, k, p=s, q=2, seed=0)), **config)
        t_dash = record_timings(timings, "dashsvd", timeit(lambda: dashsvd(A, k, s=s, p=2, seed=0)), **config)
        rows.append(dict(n=n, rsvd_ms=t_rsvd, dashsvd_ms=t_dash))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ns, [r["rsvd_ms"] for r in rows], "o-", label="rsvd q=2")
    ax.plot(ns, [r["dashsvd_ms"] for r in rows], "s-", label="dashSVD p=2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("矩阵列数 n")
    ax.set_ylabel("运行时间中位数 (ms)")
    ax.legend()
    ax.set_title("运行时间随规模增长 (k=30)")
    savefig(fig, "E5_scaling.png")
    save_csv(rows, "E5_scaling.csv")
    save_csv(timings, "E5_timing_samples.csv")


def E6_oversampling():
    print("[E6] effect of oversampling s")
    m, n, rank = 1200, 1000, 200
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=1.0, seed=6)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k = 40
    opt = S_full[k]
    ss = [0, 5, 10, 20, 40]
    rows = []
    for s in ss:
        U, S, V = rsvd(A, k, p=s, q=1, seed=0)
        r1 = metrics.spectral_norm_error(A, U, S, V) / opt
        U, S, V = dashsvd(A, k, s=s, p=1, seed=0)
        r2 = metrics.spectral_norm_error(A, U, S, V) / opt
        rows.append(dict(s=s, rsvd=r1, dashsvd=r2))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ss, [r["rsvd"] for r in rows], "o-", label="rsvd q=1")
    ax.plot(ss, [r["dashsvd"] for r in rows], "s-", label="dashSVD p=1")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("过采样参数 s")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("过采样参数的影响 (k=40)")
    savefig(fig, "E6_oversampling.png")
    save_csv(rows, "E6_oversampling.csv")


def E7_test_matrix():
    print("[E7] Gaussian vs Rademacher test matrix")
    m, n, rank = 1500, 1200, 300
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.7, seed=7)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    opt = S_full[k]
    ps = [0, 1, 2, 3]
    rows = []
    for om in ("gaussian", "rademacher"):
        for p in ps:
            U, S, V = rsvd(A, k, p=s, q=p, omega=om, seed=0)
            rows.append(dict(omega=om, q=p, ratio=metrics.spectral_norm_error(A, U, S, V) / opt))
    fig, ax = plt.subplots(figsize=(6, 4))
    for om, mk in (("gaussian", "o-"), ("rademacher", "s-")):
        rr = [r["ratio"] for r in rows if r["omega"] == om]
        ax.plot(ps, rr, mk, label=om)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("幂迭代次数 q")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("测试矩阵分布对比")
    savefig(fig, "E7_test_matrix.png")
    save_csv(rows, "E7_test_matrix.csv")


def E8_seeds():
    print("[E8] run-to-run variability over seeds")
    m, n, rank = 1200, 1000, 200
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.7, seed=8)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    opt = S_full[k]
    seeds = list(range(10))
    rows = []
    for sd in seeds:
        U, S, V = rsvd(A, k, p=s, q=2, seed=sd)
        r1 = metrics.spectral_norm_error(A, U, S, V) / opt
        U, S, V = dashsvd(A, k, s=s, p=2, seed=sd)
        r2 = metrics.spectral_norm_error(A, U, S, V) / opt
        rows.append(dict(seed=sd, rsvd=r1, dashsvd=r2))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(seeds, [r["rsvd"] for r in rows], "o", label="rsvd q=2")
    ax.plot(seeds, [r["dashsvd"] for r in rows], "s", label="dashSVD p=2")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_ylabel("误差 / 最优误差")
    ax.set_xlabel("随机种子")
    ax.legend()
    ax.set_title("多次独立运行的波动 (10 个种子)")
    savefig(fig, "E8_seeds.png")
    save_csv(rows, "E8_seeds.csv")


def E9_accuracy_control():
    print("[E9] PVE accuracy control")
    m, n, rank = 500, 400, 120
    k, s, p_max = 30, 8, 20
    matrix_seed = 9
    tols = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
    rows = []
    for alpha in (0.3, 0.6, 1.5):
        A, S_true = data.dense_matrix(m, n, rank, alpha=alpha, seed=matrix_seed)
        for seed in range(10):
            for tol in tols:
                U, S, _, n_iter, info = dashsvd_ac(
                    A, k, s=s, p_max=p_max, tol=tol, seed=seed, return_info=True
                )
                pve = metrics.pve_error(A, U, S_true)
                rows.append(dict(alpha=alpha, matrix_seed=matrix_seed, seed=seed, k=k, s=s,
                                 p_max=p_max, tol=tol, n_iter=n_iter, **info, pve=pve,
                                 eps_sigma=metrics.eps_sigma(S, S_true), attained=int(pve <= tol)))
    summary = []
    for tol in tols:
        group = [row for row in rows if row["tol"] == tol]
        trigger = [row for row in group if row["stop_reason"] == "criterion_met"]
        summary.append(dict(tol=tol, runs=len(group),
                            median_iter=np.median([row["n_iter"] for row in group]),
                            criterion_met=len(trigger), iteration_limit=len(group) - len(trigger),
                            attained=sum(row["attained"] for row in group),
                            criterion_misses=sum(1 - row["attained"] for row in trigger)))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.75), layout="constrained")
    ax[0].plot(tols, [row["median_iter"] for row in summary], "o-")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("容差 tol")
    ax[0].set_ylabel("迭代次数中位数")
    ax[0].axhline(p_max, linestyle=":", color="gray", label="迭代上限")
    ax[0].legend()
    ax[1].semilogx(tols, [row["attained"] / row["runs"] for row in summary], "s-", label="实测 PVE 达标")
    ax[1].semilogx(tols, [row["criterion_met"] / row["runs"] for row in summary], "o-", label="在线判据满足")
    ax[1].set_xlabel("容差 tol")
    ax[1].set_ylabel("占运行次数的比例")
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].legend()
    savefig(fig, "E9_accuracy_control.png")
    save_csv(rows, "E9_accuracy_control.csv")
    save_csv(summary, "E9_accuracy_control_summary.csv")


def E10_sparse():
    print("[E10] sparse grid Laplacian: dashSVD vs ARPACK svds")
    k, s = 30, 10
    rows, timings = [], []
    for N in (40, 60, 80):
        L = data.grid_laplacian(N)
        sv_true = data.grid_laplacian_singular_values(N)
        def dash():
            return dashsvd(L, k, s=s, p=3, seed=0)

        def arpack():
            return spla.svds(L, k=k, which="LM", solver="arpack", rng=0)

        config = dict(N=N, dim=N*N, k=k, seed=0)
        t_dash = record_timings(timings, "dashsvd", timeit(dash), **config, settings="s=10,p=3")
        t_arpack = record_timings(timings, "arpack", timeit(arpack), **config, settings="tol=0")
        _, S, _ = dash()
        e_sig = metrics.eps_sigma(S, sv_true)
        _, Su, _ = arpack()
        e_sig_arp = float(np.max(np.abs(np.sort(Su)[::-1] - sv_true[:k]) / sv_true[:k]))
        rows.append(dict(N=N, dim=N * N, dashsvd_ms=t_dash, arpack_ms=t_arpack,
                         eps_sigma_dash=e_sig, eps_sigma_arpack=e_sig_arp))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    dims = [r["dim"] for r in rows]
    ax[0].plot(dims, [r["dashsvd_ms"] for r in rows], "o-", label="dashSVD")
    ax[0].plot(dims, [r["arpack_ms"] for r in rows], "s-", label="svds (ARPACK)")
    ax[0].set_xlabel("矩阵规模 (N^2)")
    ax[0].set_ylabel("运行时间中位数 (ms)")
    ax[0].legend()
    ax[0].set_title("稀疏矩阵运行时间")
    ax[1].plot(dims, [r["eps_sigma_dash"] for r in rows], "o-", label="dashSVD")
    ax[1].plot(dims, [r["eps_sigma_arpack"] for r in rows], "s-", label="svds (ARPACK)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("矩阵规模 (N^2)")
    ax[1].set_ylabel("奇异值相对误差 ε_σ")
    ax[1].legend()
    ax[1].set_title("稀疏矩阵奇异值精度")
    savefig(fig, "E10_sparse.png")
    save_csv(rows, "E10_sparse.csv")
    save_csv(timings, "E10_timing_samples.csv")


def E11_image():
    print("[E11] image compression demo")
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 512)
    X, Y = np.meshgrid(x, x)
    img = np.sin(30 * X) * np.cos(25 * Y) + 0.5 * np.sin(80 * X * Y)
    img = img + 0.05 * rng.standard_normal(img.shape)
    ks = [5, 10, 20, 40, 80, 160]
    psnr_dash, psnr_full = [], []
    for k in ks:
        U, S, V = dashsvd(img, k, s=5, p=1, seed=0)
        psnr_dash.append(metrics.psnr(img, U, S, V))
        Uf, Sf, Vhf = np.linalg.svd(img, full_matrices=False)
        psnr_full.append(metrics.psnr(img, Uf[:, :k], Sf[:k], Vhf[:k, :].T))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("原图")
    U, S, V = dashsvd(img, 40, s=5, p=1, seed=0)
    ax[1].imshow(metrics.reconstruct(U, S, V), cmap="gray")
    ax[1].set_title("dashSVD 秩 40 重构")
    ax[2].plot(ks, psnr_dash, "o-", label="dashSVD")
    ax[2].plot(ks, psnr_full, "s-", label="精确截断 SVD")
    ax[2].set_xlabel("秩 k")
    ax[2].set_ylabel("PSNR (dB)")
    ax[2].legend()
    ax[2].set_title("重构质量")
    savefig(fig, "E11_image.png")
    save_csv([dict(k=k, psnr_dash=d, psnr_full=f) for k, d, f in zip(ks, psnr_dash, psnr_full)],
             "E11_image.csv")


def _spectrum_scores(A, k, reference, triplets, *, vectors=False):
    U, S, V = triplets
    if S.shape != (k,) or U.shape != (A.shape[0], k) or V.shape != (A.shape[1], k):
        raise np.linalg.LinAlgError("solver returned an incomplete decomposition")
    if not all(np.isfinite(factor).all() for factor in triplets):
        raise np.linalg.LinAlgError("solver returned non-finite factors")
    order = np.argsort(S)[::-1]
    S = S[order]
    scores = dict(eps_sigma=metrics.eps_sigma(S, reference))
    if vectors:
        U, V = U[:, order], V[:, order]
        left = np.linalg.norm(A @ V - U * S, axis=0)
        right = np.linalg.norm(A.T @ U - V * S, axis=0)
        scores["pve"] = metrics.pve_error(A, U, reference)
        scores["residual"] = float(np.max(np.hypot(left, right) / reference[:k]))
    return scores


DENSE_METHODS = (
    ("rsvd", "rSVD（QR）", "o"),
    ("svd_zero", "零移位 SVD", "D"),
    ("dashsvd", "dashSVD", "s"),
)
SPARSE_METHODS = (
    ("dashsvd", "dashSVD", "s"),
    ("arpack", "ARPACK", "o"),
    ("propack", "PROPACK", "^"),
)


def E12_matched_accuracy():
    """Compare wall times at a shared rank and measured error threshold."""
    print("[E12] matched-accuracy benchmark on dense matrices")
    k, s, target, matrix_seed = 30, 10, 0.01, 12
    sizes = ((600, 500, 150), (1200, 900, 220))
    alphas = (0.4, 1.2)
    raw, configurations, best = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.9), sharey=True, layout="constrained")
    for (m, n, rank), row_axes in zip(sizes, axes):
        for alpha, ax in zip(alphas, row_axes):
            A, reference = data.dense_matrix(m, n, rank, alpha=alpha, seed=matrix_seed)

            def evaluate(solve, seed):
                traced = MatrixAccess(A)
                result = solve(seed, matrix=traced)
                return dict(**_spectrum_scores(A, k, reference, result), **traced.summary())

            def qr_solve(power, seed, matrix=A):
                return rsvd(matrix, k, p=s, q=power, seed=seed)

            def svd_solve(use_shift, power, seed, matrix=A):
                return dashsvd(matrix, k, s=s, p=power, seed=seed, use_shift=use_shift)

            solvers = {"rsvd": qr_solve, "svd_zero": partial(svd_solve, False),
                       "dashsvd": partial(svd_solve, True)}
            settings = dict(m=m, n=n, rank=rank, alpha=alpha, matrix_seed=matrix_seed, k=k, s=s)
            configs = [(dict(**settings, method=method, power=power), partial(solver, power))
                       for method, solver in solvers.items() for power in range(9)]
            samples, summaries = benchmark(configs, evaluate, seeds=range(5))
            raw.extend(samples)
            configurations.extend(summaries)
            ax.axhline(target, color="gray", ls=":", label="1% 误差门槛")
            for method, label, marker in DENSE_METHODS:
                group = [row for row in summaries if row["method"] == method]
                best.append(fastest_at_threshold(group, target))
                complete = [row for row in group if row["completed"] == row["seeds"]]
                ax.plot([entry["median_ms"] for entry in complete],
                        [entry["worst_eps_sigma"] for entry in complete], marker+"-", label=label)
            ax.set_yscale("log")
            ax.set_title(f"{m} × {n}，α={alpha}")
    for ax in axes[-1]:
        ax.set_xlabel("分解用时中位数 (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("五个种子中最差的误差")
    axes[0, 1].legend(fontsize=7)
    savefig(fig, "E12_matched_accuracy.png")
    save_csv(raw, "E12_accuracy_timing_samples.csv")
    save_csv(configurations, "E12_accuracy_configurations.csv")
    save_csv(best, "E12_matched_accuracy.csv")


def _well1850(path):
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    A = mmread(path, spmatrix=True).tocsr().astype(np.float64)
    A.sum_duplicates()
    A.eliminate_zeros()
    if A.shape != (1850, 712) or A.nnz != 8755:
        raise ValueError(f"WELL1850 expects shape (1850, 712) and 8755 nonzeros, got {A.shape}, {A.nnz}")
    S = np.linalg.svd(A.toarray(), compute_uv=False)
    return A, S, digest


def E13_sparse_matched_accuracy(well1850_path=None):
    """Compare sparse solvers by observed singular-value error, with vector diagnostics."""
    print("[E13] matched-accuracy benchmark on sparse matrices")
    k, targets = 30, (0.05, 0.02, 0.01, 0.005)
    matrices = [
        (f"grid{N*N}", f"网格 {N}×{N}", data.grid_laplacian(N),
         data.grid_laplacian_singular_values(N), "analytic", "")
        for N in (40, 80)
    ]
    if well1850_path is not None:
        A, S, digest = _well1850(well1850_path)
        matrices.append(("well1850", "WELL1850", A, S, "dense_svd", digest))

    raw, configurations, best = [], [], []
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.1 * len(matrices), 4.1),
                             layout="constrained", squeeze=False)
    for ax, (name, title, A, reference, reference_kind, checksum) in zip(axes[0], matrices, strict=True):
        print("  comparing", name, flush=True)
        base = dict(matrix=name, m=A.shape[0], n=A.shape[1], nnz=A.nnz, k=k,
                    reference=reference_kind, source_sha256=checksum)

        def solve_dash(power, oversample, seed):
            return dashsvd(A, k, s=oversample, p=power, seed=seed)

        def solve_scipy(solver, tolerance, ncv, iterations, seed):
            U, S, Vh = spla.svds(A, k=k, solver=solver, tol=tolerance, ncv=ncv,
                                maxiter=iterations, rng=seed, return_singular_vectors=True)
            return U, S, Vh.T

        def evaluate(solve, seed):
            return _spectrum_scores(A, k, reference, solve(seed), vectors=True)

        configs = []
        for power in (2, 4, 8, 12, 16, 24):
            for s in (10, 25):
                configs.append((dict(**base, method="dashsvd", power=power, s=s, tol=None, ncv=None,
                                     maxiter=None), partial(solve_dash, power, s)))
        for solver, spaces in (("arpack", (None, 90)), ("propack", (None,))):
            for tol in (0.2, 0.1, 0.03, 0.01, 0.0):
                for ncv in spaces:
                    configs.append((dict(**base, method=solver, power=None, s=None, tol=tol, ncv=ncv,
                                         maxiter=500), partial(solve_scipy, solver, tol, ncv, 500)))
        samples, summaries = benchmark(configs, evaluate, seeds=range(5))
        raw.extend(samples)
        configurations.extend(summaries)

        for method, label, marker in SPARSE_METHODS:
            group = [row for row in summaries if row["method"] == method]
            picks = [fastest_at_threshold(group, target) for target in targets]
            best.extend(picks)
            passed = [row for row in picks if row["status"] == "attained"]
            if passed:
                y = np.array([row["median_ms"] for row in passed])
                q1 = np.array([row["q1_ms"] for row in passed])
                q3 = np.array([row["q3_ms"] for row in passed])
                ax.errorbar([targets.index(row["target"]) for row in passed], y, yerr=[y-q1, q3-y],
                            fmt=marker+"-", capsize=3, label=label)
        ax.set_yscale("log")
        ax.set_xticks(range(len(targets)), [f"{target:.1%}" for target in targets])
        ax.set_title(title)
        ax.set_xlabel("最大相对奇异值误差门槛")
    axes[0, 0].set_ylabel("最快达标用时 (ms)")
    axes[0, -1].legend(fontsize=8)
    savefig(fig, "E13_sparse_matched_accuracy.png")
    save_csv(raw, "E13_sparse_timing_samples.csv")
    save_csv(configurations, "E13_sparse_configurations.csv")
    save_csv(best, "E13_sparse_matched_accuracy.csv")


def main(well1850_path=None):
    t0 = time.perf_counter()
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            result = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"],
                                    capture_output=True, text=True, check=True, timeout=5)
            hardware = json.loads(result.stdout).get("SPHardwareDataType", [{}])
            cpu = hardware[0].get("chip_type") or hardware[0].get("cpu_type") or cpu
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass
    info = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        cpu=cpu,
        logical_cpus=os.cpu_count(),
        well1850_included=well1850_path is not None,
        blas={"numpy": np.show_config(mode="dicts")["Build Dependencies"]["blas"],
              "scipy": scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]},
        thread_environment={name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
        )},
    )
    print("environment:", info, "\n")

    E1_correctness()
    E2_reorth()
    E3_fixed_dynamic()
    E4_error_vs_passes()
    E5_scaling()
    E6_oversampling()
    E7_test_matrix()
    E8_seeds()
    E9_accuracy_control()
    E10_sparse()
    E11_image()
    E12_matched_accuracy()
    E13_sparse_matched_accuracy(well1850_path)
    info["main_elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(RAW, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\nall experiments done in {info['main_elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--well1850", type=Path, help="optional local NIST WELL1850 .mtx.gz file")
    main(parser.parse_args().well1850)
