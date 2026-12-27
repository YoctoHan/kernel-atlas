# 01 SGEMM：从三重循环到 warp 分块

本卷在一张 A800 上，从最朴素的写法开始优化单精度矩阵乘法

$$C \leftarrow \alpha A B + \beta C$$

并在每一步与 cuBLAS 比较。目标不是超过 cuBLAS，而是能说清楚每次改动影响了哪一项开销，以及用什么数据证明。

> 当前状态：代码和教材已开 PR，A800 全量数值检查已通过，但扩展内核 K12 没有通过 synccheck。预跑和调参已完成，正式主榜待运行，因此这里还没有性能结论。进度见 [路线图](../../ROADMAP.md)。

## 学完之后能做什么

- 根据访存模式判断一个内核为什么慢，并设计实验验证。
- 正确使用共享内存、同步和寄存器分块，并处理边界与尾块。
- 写出公平的 GPU 性能测试，知道哪些比较不成立。
- 自己完成一次调参，并保留被拒绝的候选和理由。

## 路线

| 步骤 | 主题 | 要回答的问题 |
|---|---|---|
| K0 | cuBLAS 基线 | 同精度、同布局下的参照是多少？ |
| K1 | 朴素实现 | 每个线程算一个元素，瓶颈在哪里？ |
| K2 | 合并访问 | 只改变线程与元素的对应关系，访存会怎样变化？ |
| K3 | 共享内存与同步 | 数据复用能省多少？占用率又受什么限制？ |
| K4 | 一维寄存器分块 | 每个线程多算几个元素，能否减少共享内存访问？ |
| K5 | 二维寄存器分块 | 两个方向同时分块，寄存器和占用率如何取舍？ |
| K6 | 转置与 float4 | 分开测试，两项改动各自贡献多少？ |
| K7、K8 | bank conflict 反例 | 消除冲突一定更快吗？额外的指令代价有多大？ |
| K9 | 调参 | 哪些参数组合有效？被拒绝的组合败在哪里？ |
| K10 | warp 分块 | 增加一层分块后，调度和寄存器依赖有什么变化？ |

补充分析：swizzle、小矩阵和 split-K。扩展内容：K11、K12 双缓冲。

## 实验约定

| 项目 | 约定 |
|---|---|
| 数据类型 | FP32，运行前设置 `NVIDIA_TF32_OVERRIDE=0`，不使用 fast math |
| 数据布局 | 行主序，A 为 M×K，B 为 K×N，C 为 M×N |
| 主榜参数 | α=1，β=0；非零 β 单独做正确性验证 |
| 尺寸 | 128 到 4096 六档方阵，另测长方矩阵和非对齐尾块 |
| 正确性 | 小尺寸对照 CPU FP64，大尺寸对照 cuBLAS，检查全部元素 |
| 计时 | 同一条 stream 上的 CUDA Events，预热后逐样本记录 |
| 统计 | p10、中位数、p90，吞吐按 2MNK 计算 |

cuBLAS 使用列主序，因此行主序的 C=AB 通过交换 A、B 来调用：

```
cublasGemmEx(OP_N, OP_N, n, m, k, α, B, ld=n, A, ld=k, β, C, ld=n)
计算类型：CUBLAS_COMPUTE_32F
```

## 运行

代码在 [PR #10](https://github.com/YoctoHan/CUDA-Lab/pull/10)，环境脚本在 [PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8)。两者都还没有合入 `main`，所以先切到代码分支，再单独取出启动脚本：

```bash
git fetch origin
git switch feat/sgemm-kernels
git show origin/env/a800-smoke:env/run.sh > /tmp/run.sh
```

### 在 A800 上

在 GPU 主机的仓库根目录运行，`1` 是物理 GPU 序号。首次使用请先按 PR #8 的说明确认镜像可用。

```bash
set -o pipefail
git archive HEAD labs/01-sgemm | bash /tmp/run.sh 1 'bash labs/01-sgemm/scripts/a800.sh test' > test.tar
```

把 `test` 换成下面的阶段名，并相应改掉输出文件名：

| 阶段 | 作用 |
|---|---|
| `build` | 编译，并导出各内核的编译信息 |
| `test` | 编译并运行快速正确性测试 |
| `test-full` | 到 4096 的六档方阵、长方矩阵和非对齐尾块 |
| `sanitize` | memcheck 与 racecheck |
| `bench` | 主榜计时 |
| `bench-extra` | 长方、小矩阵与 split-K 计时 |

先让 `test`、`test-full` 和 `sanitize` 全部通过，再运行后两个计时阶段。日志写到标准错误，CSV 在输出的 tar 里。任一阶段失败都返回非零状态，已有结果仍会送回。

### 没有 GPU 时

在 CPU 上模拟线程执行，检查 K1 到 K11 的索引、边界和同步。需要 CMake 和 C++ 编译器，不需要 CUDA：

```bash
cd labs/01-sgemm
cmake -S . -B build-host -DSGEMM_HOST_ONLY=ON
cmake --build build-host -j
ctest --test-dir build-host -j4
```

### 验证状态

截至 PR #10 的提交 `b0ce338`：

| 检查 | 状态 |
|---|---|
| CPU 模拟测试（K1 到 K11） | 通过 |
| nvcc 12.9.86、sm_80 编译 | 通过，包括 K12 |
| A800 全量数值检查（`test-full`） | 通过：21 种形状、2556 项检查，零失败；快路径显式拒绝 828 次 |
| A800 memcheck、racecheck | 通过 |
| A800 synccheck，K12 | **未通过：`k12_double_buffer_async` 报 `Barrier error detected. Missing wait.`，224 errors** |
| A800 synccheck，K0 到 K11 | 通过 |
| A800 计时 | 仅完成预跑，**正式主榜待运行** |
| K9、K10 在 A800 上调参 | 已在 `ec7c6f4` 上完成调参与独立复测；`b0ce338` 本身仍是 A100 参数 |

A800 结果由 Codex 运行，原始记录在 [PR #11](https://github.com/YoctoHan/CUDA-Lab/pull/11)。PR #10 之后的提交需要重新验证，不能沿用这里的结论。

## 哪些是观察，哪些是推断

测试机的默认权限不允许 ncu 采集硬件计数器，因此本卷的证据分三类：

- **实测：** CUDA Events 的耗时、由耗时算出的吞吐，以及误差检查结果。
- **静态信息：** 编译器报告的寄存器和共享内存用量，以及由此算出的理论占用率上限。
- **推断：** bank conflict 次数、缓存命中率和实际占用率。耗时变化可以支持或削弱某个解释，但不能当作这些指标的测量值。

## 参考与归属

- 文章：Simon Boehm，[CUDA 矩阵乘法工作日志](https://siboehm.com/articles/22/CUDA-MMM)，2022。
- 代码：[siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d)，MIT 许可。

上游在 A6000 上、4096×4096 时报告 K10 达到 cuBLAS 的 93.7%。这是另一张卡、另一套环境的结果，在本卷只作历史参照。
