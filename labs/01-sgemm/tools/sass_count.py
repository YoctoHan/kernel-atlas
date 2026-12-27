#!/usr/bin/env python3
"""统计每个内核 SASS 里的访存与乘加指令条数（静态条数，不是执行次数）。

用法: python3 tools/sass_count.py build/sgemm_bench --out sass_count.csv   需要 cuobjdump，以及 cu++filt 或 c++filt
"""
import argparse
import csv
import re
import shutil
import subprocess
from collections import Counter

GROUPS = ["LDG", "LDG.64", "LDG.128", "STG", "STG.64", "STG.128", "LDS", "LDS.64", "LDS.128", "STS", "STS.64",
          "STS.128", "LDGSTS", "LDL", "STL", "FFMA", "BAR"]
OP = re.compile(r"\*/\s+(?:@!?U?P\w+\s+)?((?:LDGSTS|LDG|STG|LDS|STS|LDL|STL|FFMA|BAR)\b[\w.]*)")


def parse(text):
    kernels, cur = {}, None
    for line in text.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = kernels.setdefault(m[1], Counter())
            continue
        m = OP.search(line)
        if m and cur is not None:
            base, *mods = m[1].split(".")
            width = next((w for w in ("128", "64") if w in mods), None)
            cur[f"{base}.{width}" if width and base in ("LDG", "STG", "LDS", "STS") else base] += 1
    return kernels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--arch", default="sm_80")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = lambda cmd, **kw: subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout
    kernels = parse(run(["cuobjdump", "-sass", "-arch", a.arch, a.binary]))
    if not kernels:
        raise SystemExit("没有解析到任何内核")
    demangle = shutil.which("cu++filt") or shutil.which("c++filt")
    if not demangle:
        raise SystemExit("需要 cu++filt 或 c++filt")
    names = run([demangle], input="\n".join(kernels) + "\n").splitlines()
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kernel"] + GROUPS)
        for name, c in sorted(zip(names, kernels.values()), key=lambda t: t[0]):
            short = re.sub(r"\(int, .*|^void ", "", name).replace("(Path)0", "fast").replace("(Path)1", "edge")
            w.writerow([short] + [c[g] for g in GROUPS])


if __name__ == "__main__":
    main()
