#!/usr/bin/env python3
"""由 A800 归档 CSV 生成教材里的数字表，避免手抄。

用法（归档目录含 main/、replay/、extra/、tuning/）：
  python3 fill_tables.py <results/a800-20261227 目录>           改写文档中标记之间的表
  python3 fill_tables.py <results/a800-20261227 目录> --check   只核对，不一致时返回 1
"""
import csv
import re
import sys
from pathlib import Path

SIZES = (128, 256, 512, 1024, 2048, 4096)
DOCS = Path(__file__).resolve().parent


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.main, self.replay = self.summary("main/summary.csv"), self.summary("replay/summary.csv")
        self.small, self.rect = self.summary("extra/summary_small.csv"), self.summary("extra/summary_rect.csv")
        self.info = {r["variant"]: r for r in self.rows("main/kernel_info.csv") if r["path"] == "fast"}

    def rows(self, name):
        with (self.root / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def summary(self, name):
        return {(r["variant"], int(r["m"]), int(r["n"]), int(r["k"])): r for r in self.rows(name)}


def num(x):
    return f"{float(x):,.1f}"


def pct(x):
    return f"{100 * float(x):.2f}%"


def table(head, body):
    lines = ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])


def median(d, v, n):
    return float(d[v, n, n, n]["median_gflops"])


def both(d, f):
    """同一个量在首次与复跑中的值。"""
    return f"{f(d.main)} / {f(d.replay)}"


def change(a, b):
    """a 相对 b 的吞吐变化；* 表示两者的 p10 到 p90 区间重叠。"""
    def run(d, n):
        x, y = d[a, n, n, n], d[b, n, n, n]
        lap = (float(x["p10_gflops"]) <= float(y["p90_gflops"]) and float(y["p10_gflops"]) <= float(x["p90_gflops"]))
        return f"{100 * (median(d, a, n) / median(d, b, n) - 1):+.1f}%{'*' if lap else ''}"
    return run


def changes(d, pairs):
    return table(["方阵"] + [f"{a} 对 {b}" for a, b in pairs],
                 [[str(n)] + [both(d, lambda s: change(a, b)(s, n)) for a, b in pairs] for n in SIZES])


def ladder(d):
    name = {"k00": "cuBLAS"}
    body = []
    for v in [f"k{i:02d}" for i in range(11)]:
        r, q = d.main[v, 4096, 4096, 4096], d.replay[v, 4096, 4096, 4096]
        body.append([f"K{int(v[1:])} {name.get(v, '')}".strip(), num(r["p10_gflops"]), num(r["median_gflops"]),
                     num(r["p90_gflops"]), pct(r["ratio_to_cublas"]), num(q["median_gflops"]), pct(q["ratio_to_cublas"])])
    return table(["内核", "p10", "中位", "p90", "相对 K0", "复跑中位", "复跑相对 K0"], body)


def by_size(d):
    vs = [f"k{i:02d}" for i in range(11)]
    return table(["内核"] + [str(n) for n in SIZES], [[f"K{int(v[1:])}"] + [num(median(d.main, v, n)) for n in SIZES] for v in vs])


def extension(d):
    vs = ("k09_a6000", "k10_a6000", "k11")
    return table(["变体"] + [str(n) for n in SIZES],
                 [[f"`{v}`"] + [both(d, lambda s: pct(s[v, n, n, n]["ratio_to_cublas"])) for n in SIZES] for v in vs])


def static(d):
    sass = d.rows("main/sass_count.csv")
    def find(*keys):
        hit = [r for r in sass if r["kernel"].endswith("fast>") and all(k in r["kernel"].replace("(int)", "").replace("(bool)", "") for k in keys)]
        assert len(hit) == 1, keys
        return hit[0]
    where = {"k03": ("k03",), "k04": ("k04",), "k05": ("k05",), "k06": ("k06", "1, 1, 1"), "k07": ("LayoutLinearize",),
             "k08": ("LayoutExtraCols",), "k09": ("k09", "<64"), "k09_a6000": ("k09", "<128"),
             "k10": ("k10_warptile", "<64"), "k10_a6000": ("k10_warptile", "<128")}
    body = []
    for v, keys in where.items():
        i, s = d.info[v], find(*keys)
        body.append([f"`{v}`", i["threads_per_block"], i["registers"], i["shared_bytes"], i["local_bytes"],
                     i["max_blocks_per_sm"], i["max_threads_per_sm"], s["LDS"], s["LDS.128"]])
    return table(["变体", "线程/块", "寄存器", "共享内存 B", "local B", "块/SM 上限", "线程/SM 上限", "标量 LDS", "LDS.128"], body)


def ablation(d):
    def one(s, n):
        base, t, v, tv, full = (median(s, "k06" + x, n) for x in ("_none", "_t", "_v", "_tv", ""))
        inter = tv * base / (t * v)
        return [f"{100 * (x - 1):+.1f}%" for x in (t / base, v / base, tv / base, inter, full / tv)]
    body = []
    for n in SIZES:
        body.append([str(n)] + [f"{a} / {b}" for a, b in zip(one(d.main, n), one(d.replay, n))])
    return table(["方阵", "只加 T", "只加 V", "T+V", "交互", "再加 S"], body)


def tuning(d):
    keep = [r for r in d.rows("tuning/tuning.csv") if r["retest_score"]]
    keep.sort(key=lambda r: (r["kernel"], -float(r["retest_score"])))
    fields = {"k09": ("BM", "BN", "BK", "TM", "TN"), "k10": ("BM", "BN", "BK", "WM", "WN", "ITN", "TM", "TN")}
    return table(["内核与参数", "初筛", "复测", "结果"],
                 [[f"{r['kernel'].upper().replace('K0', 'K')} " + ",".join(r[f] for f in fields[r["kernel"]]),
                   pct(r["screen_score"]), pct(r["retest_score"]), "选定" if r["status"] == "selected" else "落选"] for r in keep])


def split(d):
    shapes = [(64, 128, 64), (64, 128, 1024), (64, 128, 4096), (128, 128, 1024), (128, 128, 8192), (256, 256, 4096), (512, 512, 4096)]
    vs = ("k10", "k10_split2", "k10_split4", "k10_split8")
    return table(["M×N×K", "cuBLAS"] + [f"`{v}`" for v in vs],
                 [["×".join(map(str, s)), num(d.small[("k00",) + s]["median_gflops"])]
                  + [f"{num(d.small[(v,) + s]['median_gflops'])}（{pct(d.small[(v,) + s]['ratio_to_cublas'])}）" for v in vs] for s in shapes])


def edge(d):
    pairs = ((1024, (1023, 1025, 1021)), (2048, (2047, 2049, 2045)))
    vs = ("k00", "k01", "k02", "k05", "k06", "k09", "k10")
    body = []
    for v in vs:
        row = [f"K{int(v[1:])}"]
        for n, s in pairs:
            a, r = median(d.main, v, n), d.rect[(v,) + s]
            b = float(r["median_gflops"])
            row += [num(a), f"{num(b)}（{r['path']}）", f"{100 * (b / a - 1):+.1f}%"]
        body.append(row)
    return table(["内核", "1024³", "1023×1025×1021", "变化", "2048³", "2047×2049×2045", "变化"], body)


def early(d):
    return changes(d, (("k02", "k01"), ("k03", "k02"), ("k04", "k03"), ("k05", "k04")))


TABLES = {
    "ladder": ladder, "by-size": by_size, "extension": extension, "static": static, "ablation": ablation,
    "tuning": tuning, "split": split, "edge": edge, "early": early,
    "banks": lambda d: changes(d, (("k07", "k06"), ("k08", "k06"), ("k08", "k07"))),
    "warp": lambda d: changes(d, (("k10", "k09"), ("k10_a6000", "k09_a6000"), ("k10_a6000", "k10"))),
    "swizzle": lambda d: changes(d, tuple((f"k10_sw{i}", "k10") for i in (1, 2, 4, 8))),
    "noise": lambda d: changes(d, (("k05", "k06_none"),)),
    "double": lambda d: changes(d, (("k11", "k10"),)),
}


def main():
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--check"):
        raise SystemExit(__doc__)
    data, check, used, stale = Data(sys.argv[1]), len(sys.argv) == 3, set(), []
    for page in sorted(DOCS.glob("*.md")):
        old = page.read_text(encoding="utf-8")

        def fill(m):
            used.add(m[1])
            return f"<!-- 表 {m[1]} -->\n{TABLES[m[1]](data)}\n<!-- 表尾 -->"
        new = re.sub(r"<!-- 表 ([\w-]+) -->\n.*?<!-- 表尾 -->", fill, old, flags=re.S)
        if new != old:
            stale.append(page.name)
            if not check:
                page.write_text(new, encoding="utf-8")
    if set(TABLES) - used:
        raise SystemExit(f"没有文档使用这些表：{sorted(set(TABLES) - used)}")
    print(f"{len(used)} 张表，{'不一致' if check else '已改写'}：{stale or '无'}")
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
