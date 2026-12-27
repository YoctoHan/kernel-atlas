#!/usr/bin/env python3
"""由评测与调参 CSV 一键生成 SVG 图。需要 matplotlib。

用法: python3 tools/plot.py --samples samples.csv --out figures/ [--tuning tuning.csv] [--small samples_small.csv]
图内只用英文，避免依赖中文字体；标题与解读写在教程里。
"""
import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from stats import BASE, shape_name, summarize

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MAIN = ["k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10"]
ABLATION = ["k05", "k06_none", "k06_t", "k06_v", "k06_tv", "k06"]
ABLATION_NAMES = {"k05": "K5", "k06_none": "K6 all off", "k06_t": "transpose A", "k06_v": "float4 load",
                  "k06_tv": "transpose + float4 load", "k06": "K6 all on"}

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "svg.hashsalt": "cuda-lab", "svg.fonttype": "none",
                     "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(out / name)


def bars(rows, ids, out, name, names=None):
    """横向柱：中位数，细线为 p10 到 p90，虚线为 cuBLAS 中位数。"""
    by = {r["variant"]: r for r in rows}
    ids = [i for i in ids if i in by]
    if not ids:
        return
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(ids) + 1.1))
    for y, i in enumerate(ids):
        r = by[i]
        ax.barh(y, r["median_gflops"], height=0.6, color=BLUE)
        ax.plot([r["p10_gflops"], r["p90_gflops"]], [y, y], color=INK, lw=1.5)
        ax.annotate(f'{r["median_gflops"]:,.0f}', (r["p90_gflops"], y), xytext=(5, 0), textcoords="offset points", va="center",
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    if BASE in by:
        b = by[BASE]["median_gflops"]
        ax.axvline(b, color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
        ax.annotate(f"cuBLAS {b:,.0f}", (b, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=MUTED)
    ax.set_yticks(range(len(ids)), [(names or {}).get(i, i.upper()) for i in ids])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel(f"GFLOP/s, M×N×K = {shape_name(rows[0])}; bar = median, line = p10 to p90")
    save(fig, out, name)


def heatmap(rows, out, name):
    """行是变体，列是尺寸，数字为相对同尺寸 cuBLAS 的百分比。"""
    shapes = list(dict.fromkeys(shape_name(r) for r in rows))
    ids = [v for v in dict.fromkeys(r["variant"] for r in rows) if v != BASE]
    ids.sort()
    val = {(r["variant"], shape_name(r)): (r["ratio_to_cublas"], r["path"]) for r in rows}
    if not ids or all(v[0] is None for v in val.values()):
        return
    fig, ax = plt.subplots(figsize=(1.6 + 0.95 * len(shapes), 0.8 + 0.3 * len(ids)))
    grid = [[(val.get((i, s)) or (None, ""))[0] for s in shapes] for i in ids]
    top = max(1.0, max(v for row in grid for v in row if v is not None))
    ax.pcolormesh([[float("nan") if v is None else v for v in row] for row in grid], cmap=RAMP, vmin=0, vmax=top,
                  edgecolors="white", linewidth=2)
    for y, row in enumerate(grid):
        for x, v in enumerate(row):
            if v is not None:
                edge = "*" if val[(ids[y], shapes[x])][1] == "edge" else ""
                ax.text(x + 0.5, y + 0.5, f"{v:.0%}{edge}", ha="center", va="center", color="white" if v / top > 0.5 else INK)
    ax.set_yticks([y + 0.5 for y in range(len(ids))], ids)
    ax.set_xticks([x + 0.5 for x in range(len(shapes))], shapes)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("median GFLOP/s relative to cuBLAS at the same size; * = edge path")
    save(fig, out, name)


def tuning(path, out):
    """每个内核一格：候选按初筛得分排序，橙色为复测后选中的一个。"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["screen_score"]]
    kernels = sorted({r["kernel"] for r in rows})
    if not kernels:
        return
    fig, axes = plt.subplots(1, len(kernels), figsize=(4.6 * len(kernels), 3.2), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], kernels):
        rs = sorted((r for r in rows if r["kernel"] == k), key=lambda r: -float(r["screen_score"]))
        ys = [float(r["screen_score"]) for r in rs]
        ax.scatter(range(1, len(rs) + 1), ys, s=20, color=BLUE, linewidths=0, label="candidate")
        for x, r in enumerate(rs, 1):
            if r["status"] == "selected":
                ax.scatter([x], [ys[x - 1]], s=70, color=ORANGE, edgecolors="white", linewidths=1.5, label="selected after retest", zorder=3)
        ax.set_title(k.upper(), loc="left", fontsize=10)
        ax.set_xlabel("rank in screening")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0][0].set_ylabel("score, relative to cuBLAS")
    axes[0][-1].legend(frameon=False, loc="lower left")
    save(fig, out, "tuning.svg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tuning")
    ap.add_argument("--small")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, _ = summarize(a.samples)
    if not rows:
        raise SystemExit("没有任何计时样本")
    big = max((r["m"] * r["n"] * r["k"], r["m"], r["n"], r["k"]) for r in rows)[1:]
    at = [r for r in rows if (r["m"], r["n"], r["k"]) == big]
    bars(at, MAIN, out, "main_largest.svg")
    bars(at, ABLATION, out, "k06_ablation.svg", ABLATION_NAMES)
    heatmap(rows, out, "ratio_by_size.svg")
    if a.tuning:
        tuning(a.tuning, out)
    if a.small:
        heatmap(summarize(a.small)[0], out, "small_and_splitk.svg")


if __name__ == "__main__":
    main()
