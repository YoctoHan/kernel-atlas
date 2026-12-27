#!/usr/bin/env python3
"""枚举 K9、K10 调参候选，生成 src/tune/ 下的编译单元和候选清单。

被静态规则拒绝的组合也写进 candidates.csv，并注明原因。
用法: python3 tools/gen_candidates.py [--check]   --check 只核对已提交文件是否最新
"""
import argparse
import csv
import io
import itertools
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "tune"
SHARDS = 8
SMEM_LIMIT = 48 * 1024  # 静态共享内存上限，字节
REG_LIMIT = 255  # 单线程寄存器上限

COLUMNS = ["id", "kernel", "BM", "BN", "BK", "WM", "WN", "ITN", "TM", "TN", "threads",
           "smem_bytes", "min_registers", "status", "reason"]


def common_reasons(bm, bn, bk, threads, results, regs_ab):
    r = []
    for name, v in (("BK", bk), ("BN", bn)):
        if threads * 4 % v:
            r.append(f"每轮搬运 {threads * 4} 个 float 不是 {name}={v} 的整数倍")
    if not r:
        step_a, step_b = threads * 4 // bk, threads * 4 // bn
        if bm % step_a:
            r.append(f"BM={bm} 不能被每轮搬运的 {step_a} 行整除")
        if bk % step_b:
            r.append(f"BK={bk} 不能被每轮搬运的 {step_b} 行整除")
    smem = (bm + bn) * bk * 4
    if smem > SMEM_LIMIT:
        r.append(f"共享内存 {smem} 字节超过 {SMEM_LIMIT}")
    if results + regs_ab > REG_LIMIT:
        r.append(f"至少需要 {results + regs_ab} 个寄存器，超过 {REG_LIMIT}，必然溢出到显存")
    return r, smem


def k09():
    threads = 256
    for bm, bn, bk, tm, tn in itertools.product((64, 128, 256), (64, 128, 256), (8, 16, 32), (4, 8), (4, 8)):
        results = bm * bn // threads
        reasons, smem = common_reasons(bm, bn, bk, threads, results, tm + tn)
        if bm % (16 * tm):
            reasons.append(f"BM={bm} 不是 16*TM={16 * tm} 的倍数")
        if bn % (16 * tn):
            reasons.append(f"BN={bn} 不是 16*TN={16 * tn} 的倍数")
        yield dict(id=f"k09_bm{bm}_bn{bn}_bk{bk}_tm{tm}_tn{tn}", kernel="k09", BM=bm, BN=bn, BK=bk, TM=tm, TN=tn,
                   threads=threads, smem_bytes=smem, min_registers=results + tm + tn, reasons=reasons)


def k10():
    space = itertools.product((64, 128), (64, 128, 256), (16, 32), (32, 64), (32, 64), (1, 2, 4), (4, 8), (4, 8),
                              (128, 256))
    for bm, bn, bk, wm, wn, itn, tm, tn, threads in space:
        results = wm * wn // 32
        # 线程数必须恰好等于 warp 块个数乘 32。这不是性能取舍而是定义，不列入候选。
        if (bm // wm) * (bn // wn) * 32 != threads:
            continue
        reasons, smem = common_reasons(bm, bn, bk, threads, results, 0)
        per = 32 * tm * tn * itn
        if wm * wn % per:
            reasons.append(f"WM*WN={wm * wn} 不是 32*TM*TN*ITN={per} 的倍数")
        else:
            itm = wm * wn // per
            sm, sn = (wm // itm if wm % itm == 0 else 0), (wn // itn if wn % itn == 0 else 0)
            if not sm or not sn or sm % tm or sn % tn or (sm // tm) * (sn // tn) != 32:
                reasons.append("32 个 lane 不能恰好铺满 warp 子块")
            elif results + itm * tm + itn * tn > REG_LIMIT:
                reasons.append(f"至少需要 {results + itm * tm + itn * tn} 个寄存器，超过 {REG_LIMIT}")
        yield dict(id=f"k10_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}_itn{itn}_tm{tm}_tn{tn}_t{threads}", kernel="k10", BM=bm,
                   BN=bn, BK=bk, WM=wm, WN=wn, ITN=itn, TM=tm, TN=tn, threads=threads, smem_bytes=smem,
                   min_registers=results, reasons=reasons)


def render():
    files = {}
    cands = list(k09()) + list(k10())
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, restval="", lineterminator="\n")
    w.writeheader()
    for c in cands:
        row = {k: v for k, v in c.items() if k != "reasons"}
        w.writerow(dict(row, status="rejected_static" if c["reasons"] else "candidate", reason="；".join(c["reasons"])))
    files["candidates.csv"] = buf.getvalue()
    good = [c for c in cands if not c["reasons"]]
    for s in range(SHARDS):
        lines = ["// 由 tools/gen_candidates.py 生成，请勿手改。", '#include "tune_common.hpp"',
                 f"void addTuneShard{s}(std::vector<Variant> &v) {{"]
        for c in good[s::SHARDS]:
            keys = ["BM", "BN", "BK", "TM", "TN"] if c["kernel"] == "k09" else \
                   ["BM", "BN", "BK", "WM", "WN", "ITN", "TM", "TN", "threads"]
            lines.append(f'  v.push_back({c["kernel"]}Candidate<{", ".join(str(c[k]) for k in keys)}>("{c["id"]}"));')
        lines.append("}")
        files[f"shard_{s}.cu"] = "\n".join(lines) + "\n"
    return files, cands, good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files, cands, good = render()
    stale = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    if args.check:
        if stale:
            sys.exit("候选文件过期，请重新运行 gen_candidates.py: " + ", ".join(stale))
    else:
        for n, t in files.items():
            (OUT / n).write_text(t, encoding="utf-8")
    for k in ("k09", "k10"):
        print(k, "枚举", sum(c["kernel"] == k for c in cands), "可编译", sum(c["kernel"] == k for c in good))


if __name__ == "__main__":
    main()
