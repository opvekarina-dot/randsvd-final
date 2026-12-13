"""Shared academic plotting style for all figures."""

import os
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib import font_manager

# 学术会议常用、色盲友好的配色（蓝/橙/绿/红/紫/灰）
COLORS = ["#2E75B6", "#E97132", "#5F9E6E", "#C0504D", "#8064A2", "#8C8C8C"]
NAVY = "#1F3864"


@lru_cache(maxsize=1)
def chinese_font_path():
    """Use a configured font or locate a Chinese font on the host system."""
    override = os.environ.get("RANDSVD_CJK_FONT")
    if override:
        path = os.path.abspath(os.path.expanduser(override))
        font_manager.fontManager.addfont(path)
        return path

    families = (
        "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
        "Microsoft YaHei", "SimHei", "Heiti SC", "Arial Unicode MS",
        "Noto Sans CJK JP", "WenQuanYi Zen Hei",
    )
    available = {font.name: font.fname for font in font_manager.fontManager.ttflist}
    for family in families:
        if family in available:
            return available[family]
    raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC or set RANDSVD_CJK_FONT.")


def apply():
    family = font_manager.FontProperties(fname=chinese_font_path()).get_name()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "text.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "axes.edgecolor": "#b0b0b0",
        "axes.linewidth": 0.8,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.titlesize": 11.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "figure.autolayout": False,
    })


def decorate(ax):
    """Minimal spines + subtle y-grid: a clean paper look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b0b0b0")
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.7)
    ax.set_axisbelow(True)
