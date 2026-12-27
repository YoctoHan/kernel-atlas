#!/usr/bin/env python3
"""SGEMM 索引模型：不需要 GPU，用纯 Python 枚举一个 warp 的访问地址。

下标公式依照 siboehm/SGEMM_CUDA（MIT，Copyright (c) 2023 Simon Boehm）的内核重写，
许可全文见 ../../docs/LICENSE-SGEMM_CUDA.txt。

用途是检查练习答案，以及复算教材里的表格。模型只描述"源码写了哪些地址"，
不描述编译器会不会合并指令，也不预测耗时。生成了哪些指令，以反汇编为准。

用法：python3 index_model.py            打印全部表格
      python3 -m unittest test_index_model.py   在本目录运行自检
"""
from collections import defaultdict
from math import ceil

WARP = 32   # 每个 warp 的 lane 数
BANKS = 32  # 共享内存 bank 数，32 位字按地址轮流落入各 bank
SECTOR = 32  # 全局内存事务粒度（字节）


def sectors(byte_addresses):
    """一次 warp 级全局内存访问触及多少个 32 字节段。"""
    return len({a // SECTOR for a in byte_addresses})


def conflict_degree(word_addresses):
    """同一 bank 上不同字地址的最大个数。1 表示没有冲突，相同地址算广播。"""
    per_bank = defaultdict(set)
    for a in word_addresses:
        per_bank[a % BANKS].add(a)
    return max(len(s) for s in per_bank.values())


# ---- 全局内存 ----------------------------------------------------------
def naive_warp_A(K, i=0):
    """K1，blockDim=(32,32)：x 随 threadIdx.x 变化，A 的地址相隔一整行。"""
    return [4 * (x * K + i) for x in range(WARP)]


def coalesced_warp_B(N, i=0):
    """K2：lane 对应连续的列，B 的地址相邻。"""
    return [4 * (i * N + c) for c in range(WARP)]


# ---- 共享内存（字地址）-------------------------------------------------
def tile_coords(BN, TN, warp=0):
    """K5 到 K9 的线程排布：按行铺开 BN/TN 列。"""
    cols = BN // TN
    return [((warp * WARP + l) // cols, (warp * WARP + l) % cols) for l in range(WARP)]


def reads(kind, BM=128, BN=128, BK=8, TM=8, TN=8, k=0, i=0, extra=5):
    pos = tile_coords(BN, TN)
    return {
        "K5 As": [(r * TM + i) * BK + k for r, _ in pos],
        "K6 As": [k * BM + r * TM + i for r, _ in pos],
        "K5/K6 Bs": [k * BN + c * TN + i for _, c in pos],
        "K7 Bs": [(k * TN + i) * (BN // TN) + c for _, c in pos],
        "K8 Bs": [k * (BN + extra) + c * TN + i for _, c in pos],
    }[kind]


def warp_tile_positions(lane, TM, TN, WN, ITN):
    """K10：lane 在 warp 子块里的（行，列）。"""
    cols = (WN // ITN) // TN
    return lane // cols, lane % cols


def k10_reads(which, BM, BN, WM, WN, ITN, TM, TN, k=0, i=0, sub=0, warp_row=0, warp_col=0):
    itm = (WM * WN) // (WARP * TM * TN * ITN)
    out = []
    for lane in range(WARP):
        r, c = warp_tile_positions(lane, TM, TN, WN, ITN)
        if which == "As":
            out.append(k * BM + warp_row * WM + sub * (WM // itm) + r * TM + i)
        else:
            out.append(k * BN + warp_col * WN + sub * (WN // ITN) + c * TN + i)
    return out


def k10_output_cells(BM, BN, WM, WN, ITN, TM, TN, threads):
    """枚举 K10 每个线程写哪些 C 元素，返回 {(行, 列): 次数}。"""
    itm = (WM * WN) // (WARP * TM * TN * ITN)
    wsubm, wsubn = WM // itm, WN // ITN
    cells = defaultdict(int)
    for t in range(threads):
        warp, lane = divmod(t, WARP)
        wr, wc = divmod(warp, BN // WN)
        r, c = warp_tile_positions(lane, TM, TN, WN, ITN)
        for sr in range(itm):
            for sc in range(ITN):
                for m in range(TM):
                    for n in range(TN):
                        cells[(wr * WM + sr * wsubm + r * TM + m,
                               wc * WN + sc * wsubn + c * TN + n)] += 1
    return cells


def covers_exactly(cells, BM, BN):
    """坐标集合等于合法矩形，且每个坐标恰好写一次。只数个数会放过整体偏移。"""
    legal = {(r, c) for r in range(BM) for c in range(BN)}
    return set(cells) == legal and all(n == 1 for n in cells.values())


def k10_as_staggered(BM, WM, WN, ITN, TM, TN, k=0, i=0):
    """练习 8.1：后一半行的 lane 错开 TM/2 个读取位置。"""
    out = []
    for lane in range(WARP):
        r, _ = warp_tile_positions(lane, TM, TN, WN, ITN)
        rows = WARP // ((WN // ITN) // TN)
        shift = TM // 2 if r >= rows // 2 else 0
        out.append(k * BM + r * TM + (i + shift) % TM)
    return out


def swizzle_tile(idx, rows, cols, sw):
    """线程块编号到输出块坐标：按 sw 列一条带，先走完一条再走下一条。"""
    strip, in_strip = divmod(idx, rows * sw)
    width = min(cols - strip * sw, sw)
    return in_strip // width, strip * sw + in_strip % width


# ---- 搬运循环 ----------------------------------------------------------
def rows_loaded(form, BM, BK, threads):
    """三种搬运写法各访问哪些行，返回 {行: 每列被搬的次数}，取第 0 列统计。"""
    step = threads // BK
    rows = defaultdict(int)
    for t in range(0, threads, BK):
        inner = t // BK
        if form == "offset < BM":
            hit = [inner + o for o in range(0, BM, step)]
        elif form == "offset + step <= BM":
            hit = [inner + o for o in range(0, BM - step + 1, step)]
        elif form == "r < BM":
            hit = list(range(inner, BM, step))
        else:
            raise ValueError(form)
        for r in hit:
            rows[r] += 1
    return rows


def elements_loaded(size, threads):
    """练习 3.4 的装载：for (e = tid; e < size; e += threads)。"""
    count = defaultdict(int)
    for t in range(threads):
        for e in range(t, size, threads):
            count[e] += 1
    return count


# ---- 资源估算 ----------------------------------------------------------
def smem_bytes(BM, BN, BK, buffers=1):
    return 4 * buffers * (BM * BK + BK * BN)


def intensity(BM, BN):
    """每搬入 1 字节全局数据完成的浮点运算数，忽略读写 C。"""
    return BM * BN / (2 * (BM + BN))


# Ampere 调优指南 1.4.2.3：每个 SM 的共享内存、单个线程块的上限，以及每块预留的 1 KB。
CC80 = dict(sm_smem=164 * 1024, block_smem=163 * 1024, sm_warps=64, sm_blocks=32)
CC86 = dict(sm_smem=100 * 1024, block_smem=99 * 1024, sm_warps=48, sm_blocks=16)
SMEM_RESERVED = 1024


def occupancy(threads, smem, regs_per_thread, sm_smem, block_smem, sm_warps, sm_blocks,
              sm_regs=65536, reg_unit=8):
    """每个 SM 可同时驻留的 block 数，以及各项限制。用 **CC80 或 **CC86 传入硬件参数。

    smem 是内核申请的字节数，不含预留。超过单块上限时一块也放不下，返回 0。

    寄存器按每线程 8 个为单位向上取整，这是常见的估算办法，最终以工具报告为准。
    """
    regs = ceil(regs_per_thread / reg_unit) * reg_unit * threads
    limits = {
        "warp": sm_warps // ceil(threads / WARP),
        "smem": sm_smem // (smem + SMEM_RESERVED) if smem <= block_smem else 0,
        "reg": sm_regs // regs,
        "block": sm_blocks,
    }
    return min(limits.values()), limits


def blocks_in_grid(M, N, BM, BN):
    return ceil(M / BM) * ceil(N / BN)


# ---- 调参候选 ----------------------------------------------------------
def k9_reject_reason(BM, BN, BK, TM, TN, NT, static_smem=48 * 1024):
    """K9 的编译前检查。返回 None 表示可以进入编译和实测。"""
    if (NT * 4) % BK:
        return "NT*4 不能被 BK 整除，A 的一轮搬运凑不成整行"
    if (NT * 4) % BN:
        return "NT*4 不能被 BN 整除，B 的一轮搬运凑不成整行"
    if BM % (16 * TM) or BN % (16 * TN):
        return "16x16 线程排布铺不满线程块"
    if (BM * BK) % (4 * NT) or (BN * BK) % (4 * NT):
        return "搬运次数不是整数"
    if smem_bytes(BM, BN, BK) > static_smem:
        return "超过静态共享内存上限"
    return None


def k9_candidates(NT=256):
    for BK in (8, 16, 32, 64):
        for TM in (4, 8, 16, 32):
            for TN in (4, 8, 16, 32):
                for BM in (64, 128, 256):
                    for BN in (64, 128, 256):
                        p = dict(BM=BM, BN=BN, BK=BK, TM=TM, TN=TN, NT=NT)
                        yield p, k9_reject_reason(**p)


def main():
    print("全局内存：一个 warp 的一次读取触及的 32 字节段数")
    print("  K1 读 A:", sectors(naive_warp_A(4096)), " K2 读 B:", sectors(coalesced_warp_B(4096)))
    print("共享内存：读取时同一 bank 上不同地址的最大个数")
    for k in ("K5 As", "K6 As", "K5/K6 Bs", "K7 Bs", "K8 Bs"):
        a = reads(k)
        print(f"  {k:9s} 不同地址 {len(set(a)):2d}  冲突度 {conflict_degree(a)}")
    big = dict(BM=128, BN=128, WM=64, WN=64, ITN=4, TM=8, TN=4)
    small = dict(BM=64, BN=128, WM=32, WN=64, ITN=1, TM=4, TN=4)
    chosen = dict(BM=64, BN=64, WM=32, WN=32, ITN=1, TM=4, TN=4)  # src/selected_params.hpp
    for name, p in (("K10 大块", big), ("K10 小块", small), ("K10 默认", chosen)):
        for w in ("As", "Bs"):
            a = k10_reads(w, **p)
            print(f"  {name} {w} 不同地址 {len(set(a)):2d}  冲突度 {conflict_degree(a)}")
    print("分块与强度")
    for bm, bn, bk, t in ((32, 32, 32, 1024), (256, 64, 16, 256), (64, 64, 8, 512), (128, 128, 8, 256),
                          (128, 128, 16, 256), (128, 128, 16, 128), (64, 128, 16, 128)):
        s = smem_bytes(bm, bn, bk)
        print(f"  {bm}x{bn}x{bk} 线程 {t}: 共享内存 {s} B, 强度 {intensity(bm, bn):.2f}, "
              f"占用（8.0，假设 40 寄存器）{occupancy(t, s, 40, **CC80)}")
    print("网格里的 block 数（128x128 分块）")
    print(" ", {n: blocks_in_grid(n, n, 128, 128) for n in (128, 256, 512, 1024, 2048, 4096)})

    tally = defaultdict(int)
    for _, reason in k9_candidates():
        tally[reason or "可编译"] += 1
    print("K9 候选（NT=256）共", sum(tally.values()))
    for reason, n in tally.items():
        print(f"  {n:3d}  {reason}")


if __name__ == "__main__":
    main()
