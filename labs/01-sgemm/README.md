# 01 SGEMM：从三重循环到 warp 分块

本卷在一张 A800 上，从最朴素的写法开始优化单精度矩阵乘法

$$C \leftarrow \alpha A B + \beta C$$

并在每一步与 cuBLAS 比较。目标不是超过 cuBLAS，而是能说清楚每次改动影响了哪一项开销，以及用什么数据证明。

> 当前状态：审阅稿。代码、教材和 A800 实测都在各自的 PR 中，尚未合入 `main`。进度见[路线图](../../ROADMAP.md)。

## 学完之后能做什么

- 根据访存模式判断一个内核为什么慢，并设计实验验证。
- 正确使用共享内存、同步和寄存器分块，并处理边界与尾块。
- 写出公平的 GPU 性能测试，知道哪些比较不成立。
- 自己完成一次调参，并保留被拒绝的候选和理由。

## 从哪里开始读

| 你想做什么 | 从这里开始 |
|---|---|
| 从头学 | [教材目录](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/README.md)，先读[第 00 章](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/00-rules-and-baseline.md) |
| 只看结论和反例 | 下面的[实测结果](#实测结果)，再看[两轮核验表](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/核验.md) |
| 动手练习 | [练习](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/exercises/README.md)，做完再看[答案](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/exercises/solutions.md) |
| 核对或重做实验 | [运行与复现](#运行与复现) |

教材链接指向 [PR #9](https://github.com/YoctoHan/CUDA-Lab/pull/9) 的分支，合入后改为仓库内的相对链接。实测链接固定在提交 `e6eff64`，内容不会随分支变化。

## 主线：K0 到 K10

| 步骤 | 主题 | 要回答的问题 | 章节 |
|---|---|---|---|
| K0 | cuBLAS 基线 | 同精度、同布局下的参照是多少？ | [00](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/00-rules-and-baseline.md) |
| K1、K2 | 朴素实现与合并访问 | 只改变线程与元素的对应关系，耗时会怎样变化？ | [01](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/01-naive-to-coalesced.md) |
| K3 | 共享内存与同步 | 数据复用能省多少？占用率又受什么限制？ | [02](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/02-shared-memory.md) |
| K4、K5 | 寄存器分块 | 每个线程多算几个元素，代价是什么？ | [03](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/03-register-tiling.md) |
| K6 | 转置与 float4 | 分开测试，几项改动各自贡献多少？ | [04](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/04-transpose-and-float4.md) |
| K7、K8 | bank conflict 反例 | 针对冲突的改动一定更快吗？ | [05](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/05-bank-conflicts.md) |
| K9 | 调参 | 哪些参数组合有效？被拒绝的组合败在哪里？ | [06](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/06-tuning.md) |
| K10 | warp 分块 | 增加一层分块，什么尺寸下才划算？ | [07](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/07-warp-tiling.md) |

补充分析包括 swizzle、小矩阵和 split-K。K11、K12 双缓冲是[扩展内容](#扩展k11-与-k12)，不计入主线结论。

## 实验约定

| 项目 | 约定 |
|---|---|
| 数据类型 | FP32，运行前设置 `NVIDIA_TF32_OVERRIDE=0`，不使用 fast math |
| 数据布局 | 行主序，A 为 M×K，B 为 K×N，C 为 M×N |
| 主榜参数 | α=1，β=0；非零 β 单独做正确性验证 |
| 尺寸 | 128 到 4096 六档方阵，另测长方矩阵和非对齐尾块 |
| 正确性 | 小尺寸对照 CPU FP64，大尺寸对照 cuBLAS，检查全部元素 |
| 计时 | 同一条 stream 上的 CUDA Events，预热后逐样本记录 |
| 统计 | 每组 5 次预热，3 轮各 20 个样本；报告 p10、中位数、p90，吞吐按 2MNK 计算 |
| 比例 | 同一轮、同一尺寸下，内核与 cuBLAS 的中位吞吐之比 |

cuBLAS 使用列主序，因此行主序的 C=AB 通过交换 A、B 来调用：

```
cublasGemmEx(OP_N, OP_N, n, m, k, α, B, ld=n, A, ld=k, β, C, ld=n)
计算类型：CUBLAS_COMPUTE_32F
```

## 实测结果

一张 NVIDIA A800 80GB PCIe，代码固定在 [`2fa8029`](https://github.com/YoctoHan/CUDA-Lab/commit/2fa80297152faceda453bb72edb4e829d3183da3)。同一份源码在两个新容器里分别编译和测试，两轮结果都列出，没有挑选较快的一轮。

### 4096 方阵

吞吐单位为 GFLOP/s。

| 内核 | 改动 | 首轮中位数 | 首轮 p10 至 p90 | 首轮相对 cuBLAS | 复跑相对 cuBLAS |
|---|---|---:|---:|---:|---:|
| K0 | cuBLAS | 17,803.0 | 17,791.7 至 18,208.0 | 100.00% | 100.00% |
| K1 | 朴素实现 | 290.8 | 290.8 至 290.8 | 1.63% | 1.63% |
| K2 | 合并访问 | 3,105.9 | 3,085.1 至 3,123.4 | 17.45% | 17.23% |
| K3 | 共享内存 | 5,008.5 | 4,697.3 至 5,222.7 | 28.13% | 28.03% |
| K4 | 一维寄存器分块 | 10,214.2 | 9,916.3 至 10,311.3 | 57.37% | 57.01% |
| K5 | 二维寄存器分块 | 12,029.3 | 11,899.5 至 12,034.7 | 67.57% | 66.84% |
| K6 | 转置与 float4 | 14,419.4 | 14,406.2 至 14,557.0 | 80.99% | 80.20% |
| K7 | 线性化布局 | 14,380.6 | 14,036.2 至 14,531.8 | 80.78% | 80.14% |
| K8 | 补列布局 | 12,328.2 | 12,193.3 至 12,336.4 | 69.25% | 68.55% |
| K9 | 调参后的二维分块 | 14,752.9 | 14,148.0 至 15,374.0 | 82.87% | 82.76% |
| K10 | 调参后的 warp 分块 | 15,374.9 | 15,202.1 至 16,191.2 | 86.36% | 85.28% |

### 换个尺寸，排名会变

下表是首轮相对同尺寸 cuBLAS 的比例。

| 方阵边长 | K3 | K6 | K9 | K10 |
|---:|---:|---:|---:|---:|
| 128 | 91.30% | 18.34% | 51.59% | 40.90% |
| 256 | 82.45% | 15.64% | 44.79% | 34.21% |
| 512 | 41.89% | 18.71% | 54.61% | 40.66% |
| 1024 | 31.82% | 44.44% | 62.92% | 60.14% |
| 2048 | 30.66% | 64.68% | 83.12% | 82.29% |
| 4096 | 28.13% | 80.99% | 82.87% | 86.36% |

### 四个反例

1. **K7、K8 没有比 K6 更快。** 4096 方阵上，K7 与 K6 接近（80.78% 对 80.99%），K8 降到 69.25%。复跑的方向相同。
2. **K10 只在 4096 上超过 K9。** 4096 上 K10 两轮的中位吞吐分别高出 K9 约 4.2% 和 3.0%。其余五档方阵的中位数都是 K9 较高，两轮一致；其中 2048 上的差距约 1%，小于两轮之间的波动，不能算明确的胜负。
3. **小矩阵上，优化更多的内核可能更慢。** 128 方阵上，K3 达到 cuBLAS 的 91.30%，K6 只有 18.34%，K10 为 40.90%。
4. **选定的参数不是每个尺寸的最优值。** 4096 上，沿用 A6000 参数的 K10 对照组两轮为 89.22% 和 88.29%，高于选定参数；但在 1024 上只有 44.14%，低于选定参数的 60.14%。调参目标是 1024、2048、4096 三档比例的几何平均值，搜索范围也有限。

输出很小而 K 很大时，split-K 能明显提高吞吐。128×128×1024 上，K10 从 256.2 提高到 1,499.4 GFLOP/s（分成八份），相当于 cuBLAS 的 58.80%。完整数据见[小矩阵与 split-K](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/extra/summary_small.md)和[长方与尾块](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/extra/summary_rect.md)。

### 正确性

- **数值检查：** 21 种形状，2,508 项通过，0 项失败。快路径另有 792 次显式拒绝，单独计数，不算通过。两轮明细逐字节相同。
- **Sanitizer：** K0 到 K11 的 memcheck、racecheck、synccheck 均通过。这三项使用 128 方阵和 130×100×34 两种形状，不是全部 21 种。

### 这些数字能说明什么

- 两轮使用相同的随机种子，没有锁定 GPU 频率。同一变体、同一尺寸的中位吞吐，两轮最多相差约 2.2%。小于这个幅度的差别不应当作明确的胜负。
- 结果只来自一张卡和一套软件版本，不能直接推广到其他 GPU。
- **没有硬件计数器。** 默认容器权限下 ncu 返回 `ERR_NVGPUCTRPERM`，本项目不为此提权。耗时和静态指令数不能证明缓存命中率、bank conflict 次数或实际占用率的变化，教材中的相应解释都是推断。

## 扩展：K11 与 K12

| 内核 | 改动 | 首轮中位数 | 首轮 p10 至 p90 | 首轮相对 cuBLAS | 复跑相对 cuBLAS |
|---|---|---:|---:|---:|---:|
| K11 | 双缓冲 | 15,976.3 | 15,964.9 至 16,619.6 | 89.74% | 88.75% |

- **K11** 已计时，4096 方阵上高于 K10，作为拓展实验单独列出。
- **K12** 没有计时。它在早期提交 `b0ce338` 上没有通过 synccheck（224 errors），原始告警[保留在记录中](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/initial/sanitizer.txt)。改写同步方式后，在 `2fa8029` 上单独复验：48 项通过，36 次快路径显式拒绝，memcheck、racecheck、synccheck 均通过。程序默认仍隔离 K12，需要显式指定才会运行。

## 运行与复现

以下每段命令都从完整克隆的仓库根目录开始。命令使用固定提交，合入前后都可以用，也不需要切换分支：

```bash
git fetch origin
code=2fa80297152faceda453bb72edb4e829d3183da3
data=e6eff6446fa486eb0f941ef7109825a61fceb735
```

### 不需要 GPU：核对原始数据

需要 Python 3.8 或更高版本，只用标准库。Linux 上运行：

```bash
mkdir /tmp/sgemm-data
git archive "$data" labs/01-sgemm/results/a800-20261227 | tar -xf - -C /tmp/sgemm-data
cd /tmp/sgemm-data/labs/01-sgemm/results/a800-20261227
sha256sum -c SHA256SUMS
python3 verify.py | diff - 核验.md
```

`diff` 没有输出就表示从原始样本重算的结果与核验表一致。重画图表的方法见[实测记录](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/README.md)。请先校验再重画：不同机器的字体排版略有差异，重画的 SVG 可能与校验和不符。

### 不需要 GPU：在 CPU 上模拟

检查 K1 到 K11 的索引、边界和同步。需要 CMake、C++ 编译器和 Python：

```bash
mkdir /tmp/sgemm-code
git archive "$code" labs/01-sgemm | tar -xf - -C /tmp/sgemm-code
cd /tmp/sgemm-code/labs/01-sgemm
cmake -S . -B build-host -DSGEMM_HOST_ONLY=ON
cmake --build build-host -j
ctest --test-dir build-host -j4
```

### 在 A800 上运行一个阶段

需要 Linux 主机、NVIDIA Container Toolkit 和固定镜像，准备方法见[环境说明](https://github.com/YoctoHan/CUDA-Lab/blob/f384e5e66a2d29f8a69b8b32534ad574182b19ba/env/README.md)。`1` 是已确认空闲的物理 GPU 序号。

```bash
git show f384e5e66a2d29f8a69b8b32534ad574182b19ba:env/run.sh > /tmp/run.sh
image=$(sed -n 's/^image=//p' /tmp/run.sh)
set -o pipefail
git archive "$code" labs/01-sgemm | bash /tmp/run.sh 1 "CUDALAB_IMAGE_DIGEST=$image bash labs/01-sgemm/scripts/a800.sh test" > test.tar
```

把 `test` 换成下面的阶段名，并相应改掉输出文件名：

| 阶段 | 作用 |
|---|---|
| `test`、`test-full` | 快速与全量正确性测试 |
| `sanitize`、`sanitize-k12` | K0 到 K11，以及单独的 K12 检查 |
| `build` | 导出寄存器、共享内存和静态指令信息 |
| `bench`、`bench-extra` | 主榜，以及长方、尾块、小矩阵和 split-K |
| `tune` | 重新搜索 K9、K10 参数，结果不会覆盖已选参数 |

先通过前两行的检查，再计时。日志写到标准错误，数据在输出的 tar 里；失败时返回非零状态，已有结果仍会送回。

### 重做整套实验

`run-all.sh` 按历史提交依次调参、验证、计时和复跑，最后生成与首卷数据的对比报告。它要用到同目录的核验脚本和首卷原始数据，所以先完整取出该目录。输出目录必须尚不存在。主机需要 Python 3.8 或更高版本。

```bash
mkdir -p /tmp/sgemm-data
git archive "$data" labs/01-sgemm/results/a800-20261227 | tar -xf - -C /tmp/sgemm-data
bash /tmp/sgemm-data/labs/01-sgemm/results/a800-20261227/run-all.sh 1 "$HOME/a800-reproduction"
```

报告位于 `$HOME/a800-reproduction/核验.md`。它需要读取提交 `ec7c6f4`、`2fa8029` 和 `f384e5e`，因此不能用源码压缩包或浅克隆代替完整仓库。

## 参考与归属

- 文章：Simon Boehm，[CUDA 矩阵乘法工作日志](https://siboehm.com/articles/22/CUDA-MMM)，2022。
- 代码：[siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d)，MIT 许可。

上游在 A6000 上、4096×4096 时报告 K10 达到 cuBLAS 的 93.7%。这是另一张卡、另一套环境的结果，在本卷只作历史参照，不能与上面的 86.36% 直接比较。
