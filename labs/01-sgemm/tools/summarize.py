#!/usr/bin/env python3
"""由逐样本 CSV 生成汇总 CSV 与 Markdown 表。

用法: python3 tools/summarize.py samples.csv --csv summary.csv --md summary.md
"""
import argparse
import csv

from stats import shape_name, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    rows, checks = summarize(a.samples)
    if not rows:
        raise SystemExit("没有任何计时样本")
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    with open(a.md, "w", encoding="utf-8") as f:
        f.write("| 尺寸 M×N×K | 变体 | 路径 | 样本 | p10 | 中位 GFLOP/s | p90 | 相对 cuBLAS |\n|---|---|---|--:|--:|--:|--:|--:|\n")
        for r in rows:
            ratio = "" if r["ratio_to_cublas"] is None else f'{r["ratio_to_cublas"]:.1%}'
            f.write(f'| {shape_name(r)} | {r["variant"]} | {r["path"]} | {r["samples"]} | {r["p10_gflops"]:.1f} | '
                    f'{r["median_gflops"]:.1f} | {r["p90_gflops"]:.1f} | {ratio} |\n')
        bad = [c for c in checks if c[1] in ("FAILED", "REJECTED")]
        if bad:
            f.write("\n未计时的组合：\n\n")
            for (v, p, m, n, k), status, note in bad:
                f.write(f"- {v} {p} {m}x{n}x{k}：{status} {note}\n")
    print(f"{len(rows)} 组，{sum(r['samples'] for r in rows)} 个样本")


if __name__ == "__main__":
    main()
