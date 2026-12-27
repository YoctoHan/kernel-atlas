"""读取 sgemm_bench 的逐样本 CSV，供 summarize、tune_select、plot 共用。只依赖标准库。"""
import csv
import statistics
from collections import defaultdict

BASE = "k00"


def quantile(xs, q):
    """线性插值分位数，与 numpy 默认方法一致。"""
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def load(path):
    """返回 (samples, checks)。samples[(variant, path, m, n, k)] 是该组全部 GFLOP/s。"""
    samples, checks = defaultdict(list), []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["variant"], r["path"], int(r["m"]), int(r["n"]), int(r["k"]))
            if r["status"] == "SAMPLE":
                samples[key].append(float(r["gflops"]))
            else:
                checks.append((key, r["status"], r["note"]))
    return samples, checks


def summarize(path):
    """每组一行：样本数、p10/中位/p90 吞吐、与同尺寸 cuBLAS 中位数之比。"""
    samples, checks = load(path)
    base = {k[2:]: statistics.median(v) for k, v in samples.items() if k[0] == BASE}
    rows = []
    for (variant, p, m, n, k), xs in samples.items():
        med = statistics.median(xs)
        ref = base.get((m, n, k))
        rows.append(dict(variant=variant, path=p, m=m, n=n, k=k, samples=len(xs), p10_gflops=quantile(xs, 0.1),
                         median_gflops=med, p90_gflops=quantile(xs, 0.9), ratio_to_cublas=med / ref if ref else None))
    return rows, checks


def shape_name(r):
    return str(r["m"]) if r["m"] == r["n"] == r["k"] else f'{r["m"]}x{r["n"]}x{r["k"]}'
