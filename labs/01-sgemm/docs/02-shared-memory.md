# 02 共享内存与占用率（K3）

## 假设

> 把 A 和 B 的小块先搬进共享内存，让整个线程块反复使用，可以大幅减少全局内存流量。

## 复用从哪里来

算 C 的一个 32×32 块，每个线程都要用到 A 的一整行和 B 的一整列。同一行的 32 个线程需要相同的 A 元素，同一列的 32 个线程需要相同的 B 元素。K3 把 K 方向切成厚度为 BLOCK 的片，每片只搬一次。以下是节选，省略了坐标计算、边界和写回：

```cpp
for (int k0 = 0; k0 < K; k0 += BLOCK) {
    // 1024 个线程，每人搬 A、B 各 1 个
    As[tr * BLOCK + tc] = A[(row0 + tr) * K + k0 + tc];
    Bs[tr * BLOCK + tc] = B[(k0 + tr) * N + col0 + tc];
    __syncthreads();                    // ①
    for (int k = 0; k < BLOCK; ++k)
        acc += As[tr * BLOCK + k] * Bs[k * BLOCK + tc];
    __syncthreads();                    // ②
}
```

【推导】忽略 C，每片搬入 `4·(BM·BK + BK·BN)` 字节，做 `2·BM·BN·BK` 次运算。两者相除：

$$ I = \frac{BM \cdot BN}{2\,(BM + BN)}\ \text{FLOP/byte} $$

BK 被消掉了：**厚度不影响这个比值**。剩下的由 BM 和 BN **共同**决定，不能只看面积。换个写法更清楚：

$$ \frac{1}{I} = 2\left(\frac{1}{BM} + \frac{1}{BN}\right) $$

较短的一边限制了强度。面积同为 16384 时，128×128 是 32，256×64 是 25.6，512×32 只有 15.1。

| BM×BN | I（FLOP/byte） |
|---|---|
| K2，无复用 | 0.25 |
| 32×32 | 8 |
| 64×64 | 16 |
| 64×128 | 21.3 |
| 128×128 | 32 |

## 两次同步各防什么

- **①** 防止读得太早：线程要用的数据大多是别的线程搬的。
- **②** 防止写得太早：快线程进入下一轮会覆盖 As、Bs，而慢线程可能还在读旧值。

漏掉任何一个都是数据竞争。它不一定每次都出错，测试通过不能证明同步正确。要用 Compute Sanitizer 的 racecheck 和 synccheck 检查，并从依赖关系上说清楚。两个工具查的东西不同，一个通过不能代替另一个，[第 08 章](08-open-questions.md)的 K12 就是例子。

![两次同步](figures/sync.svg)

## 占用率：一个 SM 能同时放几个线程块

访存要等，SM 靠切换到其他就绪的 warp 来填满等待时间。能驻留多少 warp，由最紧的一项资源决定：

$$ \text{blocks} = \min\left(
\left\lfloor\frac{W_{max}}{\lceil T/32\rceil}\right\rfloor,
\left\lfloor\frac{S_{SM}}{S + 1\,\text{KB}}\right\rfloor,
\left\lfloor\frac{R_{max}}{R\cdot T}\right\rfloor,
B_{max}\right) $$

T 是块内线程数，S 是每块申请的共享内存，S_SM 是每个 SM 的共享内存总量，R 是每线程寄存器数（按分配粒度取整）。

【来源】计算能力 8.0 与 8.6 不同，不能照抄原文 A6000 的数：

| 每个 SM | 8.0（A800、A100） | 8.6（A6000） |
|---|---|---|
| 最多驻留 warp | 64 | 48 |
| 最多驻留线程块 | 32 | 16 |
| 每个 SM 的共享内存 | 164 KB | 100 KB |
| 单个线程块最多可用 | 163 KB | 99 KB |
| 32 位寄存器 | 65536 | 65536 |

数据来自 [Ampere 调优指南](https://docs.nvidia.com/cuda/archive/12.9.2/ampere-tuning-guide/index.html) 1.4.2.3 节，1 KB 按 1024 字节算。同一节说明，CUDA 为**每个线程块**另外预留 1 KB，所以分母是 S + 1 KB。两组容量数字用途不同：164 和 100 用来算能放几块，163 和 99 用来判断一个线程块是否合法。

【推导】K3 用 1024 个线程、8192 字节共享内存，在 8.0 上：

- warp：64 / 32 = 2 块
- 共享内存：164 / (8 + 1) 取整为 18 块
- 寄存器：每线程 32 个时是 2 块，40 个时只剩 1 块

所以 K3 有一道悬崖：**每线程多用几个寄存器，驻留 warp 就会减半**。实际寄存器数要看编译输出，不要假定。

占用率高只是说明有更多 warp 可供调度，不等于更快。如果计算单元已经满了，再多 warp 也没用。

## 该测什么

| 量 | 用途 |
|---|---|
| K2、K3 的中位数 | 检验复用是否带来收益，不能直接证明流量减少了多少 |
| 编译报告的寄存器数和共享内存 | 代入上式算占用率的**上限** |
| 删去 ② 后的 racecheck 输出 | 确认工具能发现这个错误，只在练习分支做 |

编译报告来自 `nvcc -Xptxas -v`。公式给出的是理论上限，实际驻留多少要靠硬件计数器，本卷测不到。

【实测】待回填，见 [09](09-results.md)。

练习见 [第 2 组](../exercises/README.md#第-2-组共享内存与占用率)。

> 本章片段改写自 [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 的 K3，Copyright (c) 2023 Simon Boehm，MIT 许可，[全文](LICENSE-SGEMM_CUDA.txt)。改动见 [sources.md](sources.md#教材片段的改动)。
