#!/usr/bin/env python3
"""调参筛选与独立复测的汇总。

  shortlist  由初筛样本选出每个内核的前几名，输出逗号分隔的变体名
  final      合并候选清单、初筛与独立复测，写出每个候选的去留原因和最终选择
  apply      把 final 的结果写回 src/selected_params.hpp

得分是各尺寸“相对同尺寸 cuBLAS 比例”的几何平均，避免大尺寸独占权重。
"""
import argparse
import csv
import json
import math
import pathlib
from collections import defaultdict

from stats import summarize

ROOT = pathlib.Path(__file__).resolve().parent.parent
CANDS = ROOT / "src" / "tune" / "candidates.csv"
PARAMS = {"k09": ["BM", "BN", "BK", "TM", "TN"], "k10": ["BM", "BN", "BK", "WM", "WN", "ITN", "TM", "TN", "threads"]}
# 上游 A100 参数，无论初筛名次如何都进入复测，作为对照。
CONTROL = {"k09": "k09_bm64_bn64_bk16_tm4_tn4", "k10": "k10_bm64_bn128_bk16_wm32_wn64_itn1_tm4_tn4_t128"}


def scores(path):
    """只保留在所有尺寸上都有样本的变体。"""
    rows, checks = summarize(path)
    by = defaultdict(list)
    for r in rows:
        if r["ratio_to_cublas"]:
            by[r["variant"]].append(r["ratio_to_cublas"])
    sizes = max((len(v) for v in by.values()), default=0)
    failed = {c[0][0] for c in checks if c[1] == "FAILED"}
    return ({k: math.exp(sum(map(math.log, v)) / len(v)) for k, v in by.items() if len(v) == sizes and k not in failed}, failed)


def shortlist(screen, top):
    s, _ = scores(screen)
    ids = []
    for kernel in PARAMS:
        ranked = sorted((k for k in s if k.startswith(kernel + "_")), key=lambda k: -s[k])
        ids += ranked[:top]
        if CONTROL[kernel] in s and CONTROL[kernel] not in ids:
            ids.append(CONTROL[kernel])
    return ids


def final(args):
    screen, failed = scores(args.screen)
    retest, failed2 = scores(args.retest)
    failed |= failed2
    with open(args.candidates, newline="", encoding="utf-8") as f:
        cands = list(csv.DictReader(f))
    chosen = {}
    for kernel in PARAMS:
        pool = [k for k in retest if k.startswith(kernel + "_")]
        if pool:
            chosen[kernel] = max(pool, key=lambda k: retest[k])
    out = []
    for c in cands:
        cid = c["id"]
        win = chosen.get(c["kernel"])
        if c["status"] == "rejected_static":
            status, reason = c["status"], c["reason"]
        elif cid in failed:
            status, reason = "rejected_incorrect", "结果核对未通过"
        elif cid not in screen:
            status, reason = "not_measured", "初筛没有完整样本"
        elif cid not in retest:
            status, reason = "rejected_screen", "初筛得分未进入复测名单"
        elif cid == win:
            status, reason = "selected", "独立复测得分最高"
        else:
            status = "rejected_retest"
            reason = f"独立复测得分为第一名的 {retest[cid] / retest[win]:.1%}"
        out.append(dict(c, status=status, reason=reason, screen_score=f"{screen[cid]:.4f}" if cid in screen else "",
                        retest_score=f"{retest[cid]:.4f}" if cid in retest else ""))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    byid = {c["id"]: c for c in cands}
    sel = {k: dict(id=v, retest_score=round(retest[v], 4), params={p: int(byid[v][p]) for p in PARAMS[k]})
           for k, v in chosen.items()}
    pathlib.Path(args.json).write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sel))


def apply(args):
    sel = json.loads(pathlib.Path(args.json).read_text(encoding="utf-8"))
    missing = [k for k in PARAMS if k not in sel]
    if missing:
        raise SystemExit(f"缺少 {missing} 的调参结果，不改写参数")
    text = ("// 主榜 K9、K10 使用的分块参数，由 tools/tune_select.py apply 根据独立复测写入。\n#pragma once\n"
            f"// K9: {', '.join(PARAMS['k09'])}\n#define K09_SELECTED {', '.join(str(sel['k09']['params'][p]) for p in PARAMS['k09'])}\n"
            f"// K10: {', '.join(PARAMS['k10'])}\n#define K10_SELECTED {', '.join(str(sel['k10']['params'][p]) for p in PARAMS['k10'])}\n")
    pathlib.Path(args.header).write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shortlist")
    p.add_argument("screen")
    p.add_argument("--top", type=int, default=5)
    p = sub.add_parser("final")
    p.add_argument("screen")
    p.add_argument("retest")
    p.add_argument("--candidates", default=str(CANDS))
    p.add_argument("--out", required=True)
    p.add_argument("--json", required=True)
    p = sub.add_parser("apply")
    p.add_argument("json")
    p.add_argument("--header", default=str(ROOT / "src" / "selected_params.hpp"))
    a = ap.parse_args()
    if a.cmd == "shortlist":
        print(",".join(shortlist(a.screen, a.top)))
    elif a.cmd == "final":
        final(a)
    else:
        apply(a)


if __name__ == "__main__":
    main()
