# 03 寄存器分块（K4、K5）

## 假设

> K3 的瓶颈从全局内存移到了共享内存。让每个线程一次负责多个 C 元素，可以把读出来的值多用几次，减少每次乘加对应的共享内存读取。

## 数一数读了多少

一个线程负责 TM×TN 个 C 元素。对固定的 k，它读 TM 个 A 值和 TN 个 B 值，做 TM·TN 次乘加：

$$ \frac{\text{共享内存读取}}{\text{乘加}} = \frac{TM + TN}{TM \cdot TN} = \frac{1}{TN} + \frac{1}{TM} $$

| 内核 | TM×TN | 读取 / 乘加 |
|---|---|---|
| K3 | 1×1 | 2 |
| K4 | 8×1 | 1.125 |
| K5 | 8×8 | 0.25 |

【推导】一维分块再怎么加长，比值也不会低于 1，因为分母里总有一个 1。这就是必须走到二维的理由。

![寄存器分块](figures/register-tiles.svg)

## K4：一维

把点积循环放到外层，B 的值读一次、用 TM 次。本章片段都是节选，省略了坐标计算、边界和写回：

```cpp
float acc[TM] = {};
for (int k = 0; k < BK; ++k) {
    const float b = Bs[k * BN + tc];
    for (int i = 0; i < TM; ++i)
        acc[i] += As[(tr * TM + i) * BK + k] * b;
}
```

如果把次序换成 i 在外、k 在内，源码里的 `b` 就要读 TM 遍。这不一定更慢：【来源】原文作者对照汇编，发现编译器展开两个循环后消掉了重复读取，性能没有差别。所以源码里的读取次数只是上界，要看反汇编才知道真正发出了几条。

K4 同时改了分块：64×64 的 C 块、BK=8、512 个线程。于是相对 K3，强度从 8 升到 16，共享内存从 8192 降到 4096 字节，线程数减半。**这是四处变化，不是一处。** 只看 K3 到 K4 的总提升，不能把功劳全归给寄存器分块。

## K5：二维

```cpp
float acc[TM * TN] = {};
for (int k = 0; k < BK; ++k) {
    float a[TM], b[TN];
    for (int i = 0; i < TM; ++i) a[i] = As[(tr * TM + i) * BK + k];
    for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tc * TN + j];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
}
```

128×128 的块用 8×8 的线程子块，只要 256 个线程。但是 As 有 128×8 = 1024 个元素，256 个线程每人搬一个不够，所以搬运也要循环四次：

```cpp
constexpr int stepA = kThreads / BK;                 // 每轮搬 32 行
for (int r = loadRowA; r < BM; r += stepA)
    As[r * BK + loadColA] = A[(row0 + r) * K + k0 + loadColA];
```

这里默认 kThreads 能被 BK 整除、BM 能被 stepA 整除。除不尽时会出什么错，取决于循环怎么写。【推导】以 BM=128、BK=8、192 个线程为例，每轮搬 24 行：

| 写法 | 结果 |
|---|---|
| `offset < BM`，下标用 `innerRow + offset`（上游 K5） | 最后一轮访问第 120 到 143 行，**A 和 As 都越界** 16 行 |
| `offset + step <= BM`（上游 K9 到 K12） | 只搬到第 119 行，**漏掉**最后 8 行 |
| `r = loadRowA; r < BM`（本仓库） | 不漏也不越界，但最后一轮有线程空转 |

漏搬不会报错，只会算错。越界也不一定报错，可能悄悄改坏相邻数据。所以不论用哪种写法，都要用 `static_assert` 挡住。

## 代价

每线程要同时留住 TM·TN 个累加值，再加 TM+TN 个输入。【推导】8×8 时仅这些就是 80 个 32 位寄存器，还没算下标和指针。按上一章的公式，256 个线程、每线程 96 个寄存器时：

65536 / (96 × 256) = 2.67，只能驻留 2 块，即 16 个 warp，而 warp 数上限是 64。

换来的是每个线程有更多不需要等待内存的工作。值不值得，只能测。

## `__launch_bounds__` 不会凭空提高占用率

`__launch_bounds__(maxThreads, minBlocks)` 告诉编译器最大线程数，以及希望每个 SM **至少**驻留几块。编译器据此限制寄存器数。要求太高时，放不下的值会溢出到 local memory。占用率上去了，访存也多了。若使用第二个参数，要一起检查寄存器数和溢出量。

## 该测什么

- K3、K4、K5 的中位数，以及[练习 3.4](../exercises/README.md#第-3-组寄存器分块) 在 32×32 块上取 TM=1、2、4、8 的曲线。
- 编译报告里的寄存器数、local memory 字节数。
- 反汇编中循环体内的共享内存读取指令数（`cuobjdump -sass`），检验 2、1.125、0.25 是否出现在指令里。编译器若合并了读取，指令数会更低，这正是下一章的主题。

【实测】待回填，见 [09](09-results.md)。

练习见 [第 3 组](../exercises/README.md#第-3-组寄存器分块)。

> 本章片段改写自 [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 的 K4、K5，Copyright (c) 2023 Simon Boehm，MIT 许可，[全文](LICENSE-SGEMM_CUDA.txt)。改动见 [sources.md](sources.md#教材片段的改动)。
