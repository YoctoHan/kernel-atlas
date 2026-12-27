#!/usr/bin/env python3
"""推算 K6、K7、K8 计算阶段读 Bs 的共享内存 bank conflict。

这是纸面模型，不是测量。假设：32 个 bank、按 4 字节交错；同一 warp 的 32 个 lane 执行同一条
读指令；同一 bank 上每多一个不同地址就多一轮。width 是一条读指令取几个连续 float，
编译器实际选了多宽要看 SASS（cuobjdump -sass），不能由源码推断。
用法: python3 tools/bank_model.py
"""
from collections import defaultdict

BN, BK, TN, LANES, BANKS = 128, 8, 8, 32, 32
LAYOUTS = {
    "K6 原始": lambda k, col: k * BN + col,
    "K7 线性化": lambda k, col: (k * TN + col % TN) * (BN // TN) + col // TN,
    "K8 垫 5 列": lambda k, col: k * (BN + 5) + col,
}


def passes(layout, width):
    """返回 (最坏轮数, 理论下限)，下限按本条指令的不同地址数除以 32 向上取整。"""
    worst = floor = 0
    for warp in range(BN * BN // (TN * TN) // LANES):
        for k in range(BK):
            for j in range(0, TN, width):
                banks = defaultdict(set)
                for lane in range(LANES):
                    tc = (warp * LANES + lane) % (BN // TN)
                    for w in range(width):
                        addr = layout(k, tc * TN + j + w)
                        banks[addr % BANKS].add(addr)
                worst = max(worst, max(map(len, banks.values())))
                floor = max(floor, -(-sum(map(len, banks.values())) // BANKS))
    return worst, floor


def contiguous(layout, width):
    return all(layout(k, tc * TN + j + w) == layout(k, tc * TN + j) + w
               for k in range(BK) for tc in range(BN // TN) for j in range(0, TN, width) for w in range(width))


def main():
    print("模型推算，不是实测\n\n| 布局 | 每条读取宽度 | 最坏轮数 | 理论下限 |\n|---|--:|--:|--:|")
    for name, layout in LAYOUTS.items():
        for width in (1, 2, 4):
            if not contiguous(layout, width):
                print(f"| {name} | {width} | 地址不连续，不能合并 | |")
                continue
            print("| {} | {} | {} | {} |".format(name, width, *passes(layout, width)))


if __name__ == "__main__":
    main()
