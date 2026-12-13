"""Supplementary experiments: error-bound verification, memory, decay sweep,
convergence rate, block-size effect, noise robustness."""

import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments._access import MatrixAccess
from randsvd import rsvd, dashsvd, block_krylov_svd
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
    with open(os.path.join(RAW, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  raw:", name)


# X1: error bound verification (oversampling p)
def X1_error_bound():
    print("[X1] HMT expected spectral projection error")
    m, n, rank = 480, 360, 150
    A, spectrum = data.dense_matrix(m, n, rank, decay="poly", alpha=1.0, seed=1)
    k = 40
    opt = spectrum[k]
    ps = [5, 10, 20, 40]
    rows, summary = [], []
    for p in ps:
        bound = (1 + 4 * np.sqrt(k + p) / (p - 1) * np.sqrt(min(m, n))) * opt
        errors = []
        for seed in range(10):
            omega = np.random.default_rng(seed).standard_normal((n, k + p))
            Q, _ = np.linalg.qr(A @ omega, mode="reduced")
            err = np.linalg.norm(A - Q @ (Q.T @ A), 2)
            errors.append(err)
            rows.append(dict(p=p, seed=seed, projection_error=err, hmt_expectation_bound=bound))
        summary.append(dict(p=p, mean=np.mean(errors), std=np.std(errors, ddof=1), bound=bound))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(ps, [r["mean"] for r in summary], yerr=[r["std"] for r in summary],
                fmt="o-", capsize=3, label="10 个种子的均值与标准差")
    ax.plot(ps, [r["bound"] for r in summary], "s--", label="HMT 期望上界")
    ax.set_yscale("log")
    ax.set_xlabel("过采样参数 p")
    ax.set_ylabel(r"谱投影误差 $\|A-QQ^\mathrm{T}A\|_2$")
    ax.legend()
    ax.set_title("谱投影误差与 HMT 期望上界")
    savefig(fig, "X1_error_bound.png")
    save_csv(rows, "X1_error_bound.csv")


# X2: memory (theoretical peak working set) vs n
def X2_memory():
    print("[X2] estimated array storage vs n")
    k, s = 40, 10
    ns = [500, 1000, 2000, 4000, 8000]
    rows = []
    for n in ns:
        m = n + 200
        l = k + s
        # full SVD dense factors: U(m x min), S, Vt; estimate as A + U + S + Vt
        r_full = m * n + m * min(m, n) + min(m, n) + min(m, n) * n
        r_rsvd = m * n + n * l + m * l + l * n  # A + Omega + Y/Q + B
        r_dash = m * n + n * l + m * l + l * n
        rows.append(dict(n=n, full_svd_mb=r_full * 8 / 1e6, rsvd_mb=r_rsvd * 8 / 1e6,
                         dashsvd_mb=r_dash * 8 / 1e6))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(ns, [r["full_svd_mb"] for r in rows], "s-", label="完整 SVD")
    ax.plot(ns, [r["rsvd_mb"] for r in rows], "o-", label="rsvd / dashSVD")
    ax.set_xlabel("矩阵规模 n")
    ax.set_ylabel("代表性数组估算 (MB)")
    ax.legend()
    ax.set_title("算法主要数组的存储估算")
    savefig(fig, "X2_memory.png")
    save_csv(rows, "X2_memory.csv")


# X3: spectrum decay sweep
def X3_decay_sweep():
    print("[X3] decay exponent sweep (fixed passes)")
    m, n, rank = 1500, 1200, 300
    k, s = 40, 10
    alphas = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    rows = []
    for a in alphas:
        A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=a, seed=2)
        _, S_full, _ = np.linalg.svd(A, full_matrices=False)
        opt = S_full[k]
        U, S, V = rsvd(A, k, p=s, q=2, seed=0)
        r1 = metrics.spectral_norm_error(A, U, S, V) / opt
        U, S, V = dashsvd(A, k, s=s, p=2, seed=0)
        r2 = metrics.spectral_norm_error(A, U, S, V) / opt
        rows.append(dict(alpha=a, rsvd=r1, dashsvd=r2))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(alphas, [r["rsvd"] for r in rows], "o-", label="rsvd q=2")
    ax.plot(alphas, [r["dashsvd"] for r in rows], "s-", label="dashSVD p=2")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("谱衰减指数 α（越小衰减越慢）")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("谱衰减越慢，动态移位优势越大")
    savefig(fig, "X3_decay_sweep.png")
    save_csv(rows, "X3_decay_sweep.csv")


# X4: convergence rate (excess error vs passes, log-log slope)
def X4_convergence():
    print("[X4] excess error versus measured matrix accesses")
    m, n, rank = 2000, 1500, 400
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.6, seed=3)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k, s = 40, 10
    opt = S_full[k]
    qs = [1, 2, 3, 4, 5, 6]
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4))
    methods = (
        ("rSVD", "o-", lambda matrix, q: rsvd(matrix, k, p=s, q=q, seed=0)),
        ("dashSVD", "s-", lambda matrix, q: dashsvd(matrix, k, s=s, p=q, seed=0)),
    )
    for name, marker, method in methods:
        group = []
        for q in qs:
            traced = MatrixAccess(A)
            U, S, V = method(traced, q)
            excess = metrics.spectral_norm_error(A, U, S, V) / opt - 1
            group.append(dict(method=name, q=q, excess=excess, **traced.summary()))
        ax.plot([row["passes"] for row in group], [row["excess"] for row in group], marker, label=name)
        rows.extend(group)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_xlabel("矩阵访问次数（含最终投影）")
    ax.set_ylabel("超额误差 (比值 − 1)")
    ax.legend()
    ax.set_title("超额误差随矩阵访问次数下降")
    savefig(fig, "X4_convergence.png")
    save_csv(rows, "X4_convergence.csv")


# X5: block size effect for block-Krylov
def X5_block_size():
    print("[X5] block-Krylov block size effect")
    m, n, rank = 1500, 1200, 300
    A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=0.7, seed=4)
    _, S_full, _ = np.linalg.svd(A, full_matrices=False)
    k = 40
    opt = S_full[k]
    bs = [15, 20, 30, 40, 50, 60]
    rows = []
    for b in bs:
        traced = MatrixAccess(A)
        U, S, V = block_krylov_svd(traced, k, b=b, q=2, seed=0)
        rows.append(dict(b=b, k=k, returned=len(S), ratio=metrics.spectral_norm_error(A, U, S, V) / opt,
                         subspace=traced.operations[-1][1], **traced.summary()))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(bs, [r["ratio"] for r in rows], "o-")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("块宽 b")
    ax.set_ylabel("误差 / 最优误差")
    ax.set_title("块 Krylov：块宽对精度的影响（q=2）")
    savefig(fig, "X5_block_size.png")
    save_csv(rows, "X5_block_size.csv")


# X6: noise robustness
def X6_noise():
    print("[X6] noise robustness")
    m, n, rank = 1200, 1000, 200
    k, s = 40, 10
    noises = [0, 0.001, 0.003, 0.01, 0.03, 0.1]
    rows = []
    for ns_ in noises:
        A, _ = data.dense_matrix(m, n, rank, decay="poly", alpha=1.0, seed=5, noise=ns_)
        _, S_full, _ = np.linalg.svd(A, full_matrices=False)
        opt = S_full[k]
        U, S, V = rsvd(A, k, p=s, q=2, seed=0)
        r1 = metrics.spectral_norm_error(A, U, S, V) / opt
        U, S, V = dashsvd(A, k, s=s, p=2, seed=0)
        r2 = metrics.spectral_norm_error(A, U, S, V) / opt
        rows.append(dict(noise=ns_, rsvd=r1, dashsvd=r2))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot([r["noise"] for r in rows], [r["rsvd"] for r in rows], "o-", label="rsvd q=2")
    ax.plot([r["noise"] for r in rows], [r["dashsvd"] for r in rows], "s-", label="dashSVD p=2")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("加性噪声标准差")
    ax.set_ylabel("误差 / 最优误差")
    ax.legend()
    ax.set_title("噪声鲁棒性：近似仍接近最优")
    savefig(fig, "X6_noise.png")
    save_csv(rows, "X6_noise.csv")


def main():
    X1_error_bound()
    X2_memory()
    X3_decay_sweep()
    X4_convergence()
    X5_block_size()
    X6_noise()
    print("extra experiments done")


if __name__ == "__main__":
    main()
