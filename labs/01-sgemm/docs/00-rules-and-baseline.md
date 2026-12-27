# 00 规则与基线（K0）

优化的第一步不是改代码，而是定好什么叫"对"和"快"。规则定晚了，人会不自觉地挑对自己有利的那条。

## 行主序怎么调用 cuBLAS

我们的矩阵按行存储，cuBLAS 按列解释内存。同一段内存，按行看是 A，按列看就是 Aᵀ。转置恒等式给出

$$ C = AB \iff C^{T} = B^{T}A^{T} $$

所以只要交换两个输入，并交换 M 和 N，就不需要搬动任何数据：

```cpp
cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
// 行主序 C(M×N) = alpha*A(M×K)*B(K×N) + beta*C
cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
             N, M, K, &alpha,
             B, CUDA_R_32F, N,      // 第一个输入是 B，ld = N
             A, CUDA_R_32F, K,      // 第二个输入是 A，ld = K
             &beta, C, CUDA_R_32F, N,
             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
```

这与 `src/host/cublas_ref.hpp` 的写法一致。

只用方阵测试发现不了参数写反。M、N、K 必须取三个不同的数。

## 同精度才可比

cuBLAS 可以把 FP32 输入降到 TF32 后交给 Tensor Core 计算，那样会快很多，但尾数只剩 10 位（【来源】[Ampere 调优指南](https://docs.nvidia.com/cuda/archive/12.9.2/ampere-tuning-guide/index.html)）。手写内核用的是 FP32 乘加，拿它跟 TF32 比没有意义。本实验固定两件事：

1. 计算类型用 `CUBLAS_COMPUTE_32F`，不用带 `FAST` 的类型。
2. 在进程启动前设置 `NVIDIA_TF32_OVERRIDE=0`。不要在程序中途设置，因为库可能已经读过它。

编译时也不开 fast math，避免编译器改变非规格化数和除法等行为。`CMakeLists.txt` 在编译参数里发现 fast math 时会直接报错。

## 先对，再快

一次正确性检查要回答四个问题：

- **算式对吗？** 用小矩阵和 CPU 上的 FP64 三重循环比较。它与 cuBLAS 完全独立。
- **规模大了还对吗？** 大矩阵与 cuBLAS 比，统计全部元素，而不是抽样。
- **β 对吗？** 性能主榜用 α=1、β=0，这会掩盖 β 路径的错误。另测非零 β，并且每次运行前把 C 恢复成同一份初值。
- **有没有 NaN 或 Inf？** 单独计数。`diff > tol` 遇到 NaN 时为假，会把错误当成通过。

误差阈值也不能随手写 0.01。FP32 点积的误差大致随 K 和 `Σ|a·b|` 增长，因此更合适的写法是相对界：

$$ |c - \hat c| \le \gamma \cdot K \cdot \varepsilon_{32} \cdot \left(|\alpha|\,(|A||B|)_{ij} + |\beta||c^{0}_{ij}|\right),\quad \varepsilon_{32}=2^{-24} $$

其中 γ 是小的安全系数。绝对误差 0.01 对很大的 C 太严，对很小的 C 又太松。

## 尺寸不整除怎么办

分块内核按 BM×BN 铺满 C，再按 BK 切 K。只要有一个维度除不尽，不做处理的内核就会越界。正确做法有三种：补零、单独的尾块路径、直接拒绝。任何一种都可以，但是输出里必须写明走了哪条路。否则测到的可能是回退路径，图上却标着优化内核的名字。

本仓库的做法是两条显式路径。`fast` 要求尺寸能被分块整除，否则拒绝并写出原因。`edge` 是同一算法加逐元素边界判断，越界的读取当作 0，越界的写入丢弃。实际走了哪条，写在结果的 `path` 列，K0 记为 `cublas`。K1、K2 天然支持任意尺寸，只有 `fast`；K12 也没有 `edge`。对没有 `edge` 的内核指定 `--path edge`，会得到 `REJECTED`，不会悄悄改走 `fast`。

## 怎么计时

同一条 stream 里，在内核前后各记录一个 `cudaEvent_t`，同步后取差值。先预热，再保留每一次样本，报告 p10、中位数和 p90。`cublasSetStream` 只在计时前调用一次，不放进计时循环。不要只报最快值，也不要把数据拷贝、调参搜索和 profiler 运行算进来。

$$ \text{GFLOP/s} = \frac{2MNK}{t \times 10^{9}},\qquad \text{相对值} = \frac{\text{本内核中位数}}{\text{同尺寸 K0 中位数}} $$

`2MNK` 是约定：每次乘和加各算一次。它不含 α、β 的少量运算，所有内核都用同一个分子。

## 上限在哪里

【推导】一块 GPU 的 FP32 峰值约为

$$ \text{SM 数} \times \text{每 SM 每周期 FMA 数} \times 2 \times \text{频率} $$

SM 数和频率请从自己的设备上读。带宽上限同理。两者相除得到"平衡点"：每搬 1 字节至少要做多少次运算，才不会被带宽卡住。后面每一章都会回到这个数。

代入本卷的卡：运行记录里是 108 个 SM。按每个 SM 每周期 64 次 FMA、1410 MHz 算（【来源】[Ampere 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) 中 A100 的数值），峰值约 19.5 TFLOP/s，单个 SM 约 180 GFLOP/s。带宽借用 [A100 80GB PCIe 的 1935 GB/s](https://www.nvidia.com/en-us/data-center/a100/)，平衡点约 10 FLOP/byte。这两个数来自 A100 的公开规格，不是在 A800 上测的；测试也没有锁频，所以只用来估数量级。

【实测】4096 方阵上 K0 的中位数是 17,803.0 GFLOP/s，约为这个峰值的 91%。后面各章的"相对 K0"，分母就是同尺寸的 K0。

## 本章要带走的判断

如果一个优化让相对值上升，先问三句：K0 的样本稳定吗？走的是快路径吗？误差检查是同一个二进制做的吗？

练习见 [第 0 组](../exercises/README.md#第-0-组规则)。
