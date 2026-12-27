# 01 合并全局访问（K1 到 K2）

## 假设

> K1 慢，主要因为一个 warp 每次读 A 时，32 个线程落在 32 个不同的内存段。只改线程编号方式、不改算式，就会明显变快。

## K1：最直接的写法

每个线程算 C 的一个元素，自己走完整个 K。线程块取 32×32，线程坐标直接当作行列：

```cpp
const int row = blockIdx.x * blockDim.x + threadIdx.x;
const int col = blockIdx.y * blockDim.y + threadIdx.y;
if (row >= M || col >= N) return;          // 边界：最后一块可能超出 C

float acc = 0.0f;
for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];

float &c = C[row * N + col];               // 写回：beta == 0 时不读旧的 C
c = beta == 0.0f ? alpha * acc : alpha * acc + beta * c;
```

这是完整的函数体。边界判断不能省：M、N 不是 32 的倍数时，网格向上取整，多出来的线程会越界。源文件把写回放在 `common.cuh` 的 `update1` 里，算式相同。

线程不写同一个元素，所以没有竞争，也不需要同步。它是对的。

## 问题藏在第一行

线程块内的线程按 `threadIdx.x` 变化最快的次序编号，每 32 个连续编号组成一个 warp。K1 让 `threadIdx.x` 对应**行**，于是同一个 warp 的 32 个线程在第 k 步读取：

- `A[(r0+0)*K+k]`、`A[(r0+1)*K+k]`……两两相隔 K 个 float；
- `B[k*N+col]`，全部是同一个地址。

全局内存以 32 字节为一段访问（【来源】[CUDA 编程指南](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/02-basics/writing-cuda-kernels.html)）。【推导】当 K ≥ 8 时，这 32 次对 A 的读取落在 32 个不同的段，传输 1024 字节，只用到 128 字节，利用率 12.5%。

![K1 与 K2 的访问地址](figures/coalescing.svg)

## K2：只换编号

下面只列出改动的两行，边界判断、累加和写回与 K1 相同。

```diff
-const int row = blockIdx.x * blockDim.x + threadIdx.x;
-const int col = blockIdx.y * blockDim.y + threadIdx.y;
+const int row = blockIdx.x * BLOCK + threadIdx.x / BLOCK;
+const int col = blockIdx.y * BLOCK + threadIdx.x % BLOCK;
```

线程块改为一维的 `BLOCK*BLOCK` 个线程。现在同一个 warp 共享行号，列号连续：

| | 读 A | 读 B |
|---|---|---|
| K1 | 32 个段 | 1 个地址，广播 |
| K2 | 1 个地址，广播 | 128 字节连续，对齐时 4 个段 |

【推导】每个 warp 每步触及的段数从 33 降到 5。浮点运算数一点没变。

## 不要过度解读

段数少了约 6.6 倍，不等于时间也少 6.6 倍。相邻 warp、相邻步之间还有缓存命中：K1 的一个线程沿 K 走时，连续 8 步其实都在同一个 32 字节段里，只要这一段还留在缓存里就不必重新取。所以"利用率 12.5%"描述的是单次 warp 访问，不是整个内核从显存搬了多少数据。

【来源】上游仓库在 A6000 上记录的 4096 方阵结果是 K1 309.0、K2 1986.5 GFLOP/s（[上游 README](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d)）。这是另一块卡上的历史数字。

## 该测什么

| 量 | 若假设成立 | 若假设不成立 |
|---|---|---|
| K1、K2 的中位数 | K2 明显更快 | 差距在 p10 到 p90 的波动内 |
| K1 交换 row 与 col 的取值后的中位数 | 接近 K2 | 仍接近 K1，说明变快另有原因 |

第二行是关键的对照：它不改线程块形状，只改编号。没有硬件计数器，所以"少读了多少段"始终是推导，时间只能说明与它相符或不相符。

## 实测

【实测】"K2 明显快于 K1"在六档方阵上都成立，两次运行一致：

| 方阵 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|---:|
| K2 / K1，首次 | 9.7 | 10.9 | 12.4 | 12.9 | 11.9 | 10.7 |

倍数大于段数之比 6.6，所以段数不能直接换算成时间。第二行的对照（只交换 K1 的行列角色）还没有测，留作练习。

**一个没料到的现象。** 把形状从 1024³ 换成 1023×1025×1021，几乎一样大，K1 却从 276.8 升到 868.8 GFLOP/s，约为原来的 3.1 倍。2048 附近也是如此。K2 则几乎不变（见 [09](09-results.md#不整除的尺寸)）。

【假设】K1 沿行跨步读 A，行宽是 2 的幂时，许多地址可能挤在缓存或显存的少数几个位置上，换成奇数行宽就散开了。这个解释目前没有直接证据。形状的三个维度同时变了，要先做只改 K 的对照（[练习 1.5](../exercises/README.md#第-1-组合并访问)）。不论原因是什么，它说明 K1 的慢不全是"没有合并访问"造成的。

## 剩下的问题

K2 每算 1 次乘加仍要从全局内存拿 2 个 float，即每字节 0.25 次运算，远低于[第 00 章](00-rules-and-baseline.md#上限在哪里)的平衡点 10。

【推导】若每个 float 都真的从显存读，1935 GB/s 最多支撑约 484 GFLOP/s。【实测】K2 在 4096 上是 3,105.9，超过这个数的 6 倍。所以大部分读取必定由片上缓存满足，"每字节 0.25 次"只描述源码，不描述显存流量。具体命中率没有计数器可看。下一步是把这种复用从"碰巧在缓存里"变成"由程序保证"。

练习见 [第 1 组](../exercises/README.md#第-1-组合并访问)。

> 本章片段改写自 [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 的 K1、K2，Copyright (c) 2023 Simon Boehm，MIT 许可，[全文](LICENSE-SGEMM_CUDA.txt)。改动见 [sources.md](sources.md#教材片段的改动)。
