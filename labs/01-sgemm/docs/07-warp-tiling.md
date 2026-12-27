# 07 warp 分块（K10）

## 假设

> 让每个 warp 负责一块连续的 C 子矩阵，并把这块需要的 A、B 值一次读进寄存器后反复使用，可以进一步减少共享内存读取。

## 从线程块到线程的四层

![warp 分块的层级](figures/warp-tile.svg)

以上游为 A6000 选的参数为例：BM=BN=128，WM=WN=64，TM=8，TN=4，ITN=4，128 个线程。

1. 线程块 128×128，由 4 个 warp 组成 2×2。
2. 每个 warp 负责 64×64。
3. 一个 warp 的 32 个线程各算 8×4，合起来是 1024 个元素，只有 64×64 的四分之一。
4. 所以 warp 要做 4 个子块。子块数在 M、N 方向的分配是 ITM × ITN（上游代码里叫 WMITER、WNITER）：

$$ ITM = \frac{WM \cdot WN}{32 \cdot TM \cdot TN \cdot ITN} = \frac{4096}{32\cdot 8\cdot 4\cdot 4} = 1 $$

子块大小为 (WM/ITM) × (WN/ITN) = 64×16，线程排成 8 行 4 列，正好铺满。

## warpId 与 laneId

```cpp
const int warp = threadIdx.x / 32;        // warpId
const int lane = threadIdx.x % 32;        // laneId

const int warpRow = warp / (BN / WN) * WM;  // 本 warp 的起始行、列
const int warpCol = warp % (BN / WN) * WN;

constexpr int SN = WN / ITN;              // 子块宽度
const int tr = lane / (SN / TN);          // 一行放 SN/TN 个线程
const int tc = lane % (SN / TN);
```

最常见的错误有四个：

- **把取余当成 warpId。** `% 32` 得到的是 laneId，`/ 32` 才是 warpId。【来源】原文正文把 warpId 写成了 `threadIdx.x % warpSize`，应为笔误，上游代码用的是除法。
- **把 `threadIdx.x` 当作 laneId。** 第 0 个 warp 恰好正确，其余 warp 全错。只测 32 个线程发现不了。
- **每行线程数用成 WN/TN。** 忘了除以 ITN，子块之间会互相重叠。
- **行列的除数不一致。** `/` 和 `%` 必须用同一个列数，不是行数。

为什么可以用除以 32 得到 warp？【来源】CUDA 文档说明一个线程块按连续递增的线程号划分 warp，第一个 warp 包含 0 号线程（[高级内核编程](https://docs.nvidia.com/cuda//cuda-programming-guide/03-advanced/advanced-kernel-programming.html)）。这里还依赖线程块是一维的。若使用二维线程块，要先算线性编号。

正确性不应只靠这条推理。GPU 测试会直接读取硬件的 `%warpid` 和 `%laneid`，与上面的算法逐个核对。索引本身再用一个覆盖检查：枚举全部线程，写到的**坐标集合**必须等于合法矩形 `[0,BM)×[0,BN)`，并且每个坐标恰好写 1 次。只数元素个数不够：整块平移一行，总数和次数都不变，却已经越界。

```bash
cd labs/01-sgemm/exercises/check
python3 -m unittest test_index_model.py
```

## 读取少了多少

一个线程对每个 k 读 `ITM·TM + ITN·TN` 个值，做 `ITM·TM·ITN·TN` 次乘加：

| 配置 | 读取 | 乘加 | 比值 |
|---|---|---|---|
| K5 8×8 | 16 | 64 | 0.25 |
| K10：TM=8、TN=4、1×4 个子块 | 24 | 128 | 0.1875 |
| K10，上游为 A100 留的参数：TM=4、TN=4、4×1 个子块 | 20 | 64 | 0.3125 |
| K10，本仓库当前默认：TM=4、TN=4、2×1 个子块 | 12 | 32 | 0.375 |

本仓库的 `k10` 默认参数写在 `src/selected_params.hpp`：BM=BN=64、BK=16、WM=WN=32、ITN=1、TM=TN=4、128 个线程。代入上面的公式，ITM = 1024 / (32·4·4·1) = 2。

【推导】后两行的比值反而比 K5 高。若它们在计算能力 8.0 上更快，原因就不会是"共享内存读取更少"，而可能是寄存器压力更低、占用率更高。这是很好的提醒：机制要逐个参数验证。

代价同样看得见。第二行要保留 128 个累加值和 24 个输入，每线程至少要 152 个寄存器，接近单线程 255 个的上限。

指令变少也不等于一定变快。若读取指令减少而时间不变，不能反推"共享内存读取原来不是瓶颈"：寄存器、占用率和调度也同时变了，收益可能被抵消，也可能小于测量波动。

## 与 K9 的区别

K9 也重复多个 16×16 的线程排布，但每个线程块子区由 256 个线程合算，跨越 8 个 warp。K10 让子区归一个 warp 所有，于是读进寄存器的 A 值可以在同一个 warp 的多个 ITN 子块之间复用。K9 的写法是每换一个子块就重读。

【假设】连续的 warp 子块还能让指令调度更规整。这一条目前没有测量方法，不应写进结论。

## 边界

K10 要求同时满足：BM 被 WM 整除，BN 被 WN 整除，warp 数等于 (BM/WM)·(BN/WN)，ITM 是整数，子块能被 TM、TN 铺满，加上第 06 章的搬运条件。这些都应由 `static_assert` 在编译时检查。

M、N、K 除不尽分块时是运行时问题，`static_assert` 管不到。

【来源】原文标题里的目标是接近 cuBLAS。上游在 A6000 上记录 K10 为 cuBLAS 的 93.7%。它属于另一代计算能力、另一版本的 cuBLAS，在本仓库里只作历史参照，不是及格线。

## 该测什么

选定参数（`k10`）和 A6000 参数（`k10_a6000`）在主榜里测。上游为 A100 留的参数（BM=64、BN=128）不再是单独的变体，它的结果只在调参记录里。记录编译报告的寄存器数和溢出量、反汇编中的共享内存读取指令数，并用寄存器数算占用率上限。再与 K9 用同样的 BM、BN、BK 比一次，才能把"分块更大"和"warp 分块"分开。现在有两对正好满足：`k09` 与 `k10` 都是 64×64×16，`k09_a6000` 与 `k10_a6000` 都是 128×128×16。但每对的线程数仍不同（256 与 128），`k09_a6000` 与 `k10_a6000` 的 TN 也不同，解释时要一并写明。

【实测】待回填，见 [09](09-results.md)。

练习见 [第 7 组](../exercises/README.md#第-7-组warp-分块)。

> 本章片段改写自 [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 的 K10，Copyright (c) 2023 Simon Boehm，MIT 许可，[全文](LICENSE-SGEMM_CUDA.txt)。改动见 [sources.md](sources.md#教材片段的改动)。
