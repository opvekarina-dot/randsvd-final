# 随机矩阵分解的计算效率与近似误差研究

数据科学中的计算机技能 · 期末项目

> **仓库链接**：<https://github.com/opvekarina-dot/randsvd-final>
>
> **最终提交 commit ID**：`52430051f23401de47b73e35e038c31a3cb62325`（随包 README 中已由 `git archive` 展开为归档提交号）

## 成员与分工

| 成员 | 学号 | 分工 |
|---|---|---|
| 韩稼宗 | 2026001417 | 块 Krylov 与稀疏数据处理，稀疏同误差实验、库基线与求解器对照，第 7 节扩展实验与图表 |
| 谢家璐 | 2026001427 | rSVD / dashSVD / PVE 停机的实现与边界验证，稠密同误差实验、零移位与 QR+移位对照，第 4–6 节结果讲解 |

两位成员共同核对数值结果、复现命令与提交材料，并能逐段解释核心实现与实验结果。

## 研究问题

在相同目标秩与实测误差门槛下，dashSVD 的动态移位在什么情况下真正节省时间？

随机化 SVD 内部有两个彼此独立的选择：每轮用经济 QR 还是窄块 SVD 更新基（决定单轮成本），以及幂迭代是否减去动态移位（决定迭代轮数）。项目把这两个因素拆成 2×2 四格对照（含零移位 SVD 与 QR+移位两个补齐格），以“达到同一精度所需的总时间”为唯一指标，并给出判据 `(q−p)(M+C_QR) > pD`。

## 目录结构

```
randsvd/            核心实现（本人编写）
  rsvd.py             rsvd / dashsvd / rsvd_shifted / dashsvd_ac
  block_krylov.py     块 Krylov 子空间方法
  metrics.py          谱误差、PVE、PSNR 等指标
  data.py             受控谱合成矩阵、稀疏网格拉普拉斯
  test_matrices.py    高斯 / Rademacher 测试矩阵
  _validation.py      内部校验工具
experiments/        实验入口（生成全部图表与原始记录）
tests/              与完整 SVD、解析谱对拍的单元测试
scripts/            打包脚本
results/figures/    报告与幻灯片使用的图
results/raw/        原始实验记录（CSV / JSON）
report.pdf          报告
slides.pdf          展示用幻灯片
```

## 依赖与版本

`requirements.txt` 固定主依赖：NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、Pillow、pypdf。
报告修订版中的库基线另需 scikit-learn 1.9.1 与 joblib，命令见下节。Python 3.12。

## 安装、测试与复现

```bash
python -m pip install -r requirements.txt

# 单元测试（与完整 SVD、稀疏解析谱对拍）
python -m unittest discover -s tests -v        # 11 项，约 1 秒

# 主实验：生成 results/figures 与 results/raw（约 2–3 分钟）
python -m experiments.bench_quick              # 先跑通的最小规模冒烟测试
python -m experiments.run_all                  # E1–E11
python -m experiments.run_extra                # X1–X6 补充实验
python -m pip install scikit-learn==1.9.1 joblib==1.6.0   # 库基线对照与秩扫描需要

# 报告修订版的四格实验、库基线、秩扫描、聚簇谱
python -m experiments.report_study
python -m experiments.report_extensions
python -m experiments.report_study --summarize # 从原始计时重算达标配置与 bootstrap 区间
```

计时前请把 BLAS 线程数固定为 1：`OMP_NUM_THREADS=1`（OpenBLAS 用 `OPENBLAS_NUM_THREADS=1`，MKL 用 `MKL_NUM_THREADS=1`，macOS Accelerate 用 `VECLIB_MAXIMUM_THREADS=1`）。脚本在运行时已自行设置这些变量。

**耗时与硬件**：完整主实验约 95 秒，补充实验约 8 秒；建议 8 GB 内存，实际用时依赖硬件与线性代数后端。运行环境见 `results/raw/environment.json`。

## 小规模示例

```python
from randsvd import dashsvd, data, metrics, rsvd

A, spectrum = data.dense_matrix(120, 90, rank=45, alpha=0.6, seed=4)
for name, solve in {
    "rSVD":    lambda q: rsvd(A, k=10, p=5, q=q, seed=0),
    "dashSVD": lambda q: dashsvd(A, k=10, s=5, p=q, seed=0),
}.items():
    for q in range(9):
        _, values, _ = solve(q)
        if metrics.eps_sigma(values, spectrum) <= 0.01:
            print(f"{name}: {q} 轮达标，误差 {metrics.eps_sigma(values, spectrum):.2%}")
            break
```

输出为 `rSVD: 4 轮达标，误差 0.42%` 与 `dashSVD: 3 轮达标，误差 0.67%`——同一门槛下动态移位少一轮。

## 实验记录

| 记录 | 内容 |
|---|---|
| `E12_matched_accuracy.csv`、`E12_accuracy_timing_samples.csv` | 稠密同误差主表：QR 基线、零移位 SVD、dashSVD 的达标配置与逐次计时 |
| `E13_sparse_*.csv` | 稀疏同误差：dashSVD、ARPACK、PROPACK 在 5% / 2% / 1% / 0.5% 门槛下的配置与计时 |
| `study_factorial_timings.csv`、`study_kernel_timings.csv` | 修订版四格实验的原始计时与核函数微基准 |
| `study_extensions.json` | 库基线、秩扫描、峰值 RSS、聚簇谱、提前停机诊断 |
| `E4_error_vs_passes.csv`、`X4_convergence.csv` | 误差随轮数的收敛曲线 |
| `E9_accuracy_control*.csv` | PVE 在线停机判据与实际误差 |
| `E2_reorth.csv`、`X1_error_bound.csv` | 重正交化对照与误差界校验 |

每次实验的数值结果与图分别保存在 `results/raw/` 与 `results/figures/`。构造输入、计算参考谱、验收误差与绘图均在计时之外；计时先预热再重复，保留全部样本。

## 数据说明

- 受控谱合成矩阵、离散网格拉普拉斯与灰度图均由脚本现场生成，仓库不含外部数据。
- 稀疏对照中的真实矩阵 WELL1850 由 NIST Matrix Market 提供，因体量与许可未随包分发，按下列方式获取（脚本会核对 SHA-256）：

```bash
mkdir -p data
curl -fL https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/lsq/well1850.mtx.gz -o data/well1850.mtx.gz
python -m experiments.run_all --well1850 data/well1850.mtx.gz
```

不提供该文件时，脚本自动改用两个可解析的网格矩阵，其余实验不受影响。

## 实现来源与复用

- **本人实现**：`randsvd/` 下的全部算法与 `experiments/` 下的实验、绘图脚本。代码按下列论文的伪代码编写，未调用现成的随机化 SVD 库。
- **复用**：矩阵乘法、QR、SVD、CSR 运算由 NumPy 提供；ARPACK / PROPACK 与 `svds` 来自 SciPy；库基线对照调用 scikit-learn 的 `randomized_svd` 与 NumPy 的完整分解。这些仅作基准，不参与本文方法。
- **许可**：项目自有代码采用 MIT 许可（见 `LICENSE`）；WELL1850 由 NIST 提供，通过官方链接获取。

参考：

1. Halko, Martinsson, Tropp. *Finding Structure with Randomness*. SIAM Review, 2011.
2. Feng, Yu, Xie, Tang. *Algorithm 1043: Faster Randomized SVD with Dynamic Shifts*. ACM TOMS, 2024.
3. Musco & Musco. *Randomized Block Krylov Methods*. NeurIPS, 2015.

## AI 工具使用说明

开发过程中使用 AI 编程助手（Codex）辅助：算法实现初稿与调试、实验脚本与绘图、报告与幻灯片的排版。

验证方式：算法按论文伪代码逐条对照；单元测试与 NumPy 完整 SVD、稀疏解析谱对拍（`python -m unittest discover -s tests`）；全部图表由 `experiments/` 下的脚本重新生成后逐项核对；涉及数值结论的修改均以脚本全量重跑为准。两位作者对提交的核心代码与实验结果负责，并能逐段解释。
