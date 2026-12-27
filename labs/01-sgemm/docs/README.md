# 首卷教材：从朴素 SGEMM 到 warp 分块

这是一套原创中文课。它沿用 Simon Boehm 的 [CUDA Matmul 工作日志](https://siboehm.com/articles/22/CUDA-MMM) 和配套代码 [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 的内核编号，但讲解、图、推导和练习都是重新写的，不是译文，也不能代替阅读原文。

## 怎么读

每一章都按同一个顺序走：先提出一个可以被推翻的假设，再看代码改了哪几行，然后给出要测的量，最后用实测判断假设。请在看结果之前先写下自己的预测。

| 章 | 内容 | 对应内核 |
|---|---|---|
| [00 规则与基线](00-rules-and-baseline.md) | 测什么、怎么算对、怎么算快 | K0 |
| [01 合并全局访问](01-naive-to-coalesced.md) | 一个 warp 一次读多少字节 | K1、K2 |
| [02 共享内存与占用率](02-shared-memory.md) | 复用、同步、资源上限 | K3 |
| [03 寄存器分块](03-register-tiling.md) | 从一维到二维 | K4、K5 |
| [04 转置与 float4](04-transpose-and-float4.md) | 把两处改动拆开测 | K6 |
| [05 bank conflict 反例](05-bank-conflicts.md) | 看起来对的优化为什么可能没用 | K7、K8 |
| [06 调参](06-tuning.md) | 候选、拒绝、独立复测 | K9 |
| [07 warp 分块](07-warp-tiling.md) | warpId、laneId 与子块 | K10 |
| [08 还没解决的问题](08-open-questions.md) | swizzle、小矩阵、split-K、双缓冲 | K11、K12 |
| [09 实测记录](09-results.md) | A800 结果与结论，待回填 | 全部 |

练习在 [exercises/](../exercises/README.md)，来源与许可在 [sources.md](sources.md)。

## 五种陈述，五个标记

读性能文章时最容易混在一起的是"作者说的""手册写的""我猜的"和"我测到的"。本教材分开标：

- **【来源】** 来自原文、上游仓库或 NVIDIA 文档，附链接。
- **【推导】** 可以由代码和公开参数算出来，读者能自己复算。
- **【假设】** 可能的机制，还没有证据。每条都写明用什么测量能推翻它。
- **【静态】** 编译后读出的指令和寄存器数，附编译器版本。它说明编译器生成了什么，不说明跑得多快。
- **【实测】** 本仓库在 A800 上得到的结果，附代码 SHA 和原始 CSV。目前只有 `b0ce338` 的正确性与 Sanitizer 观察，CSV 待入库；性能全部待回填。

没有标【实测】的性能说法，都不是本仓库的结论。

## 本卷能观察到什么

测试机上的 ncu 因默认权限返回 `ERR_NVGPUCTRPERM`，采集不到硬件计数器，本卷也不为此提高权限（见 [PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 中的 `env/README.md`）。所以证据只有三类：

| 类别 | 例子 | 能说什么 |
|---|---|---|
| 运行观察 | CUDA Events 时间、误差、Compute Sanitizer 报告 | 快了多少，对不对 |
| 静态观察 | 编译报告的寄存器和溢出量、反汇编指令 | 编译器生成了什么 |
| 推断 | 缓存命中、bank conflict 次数、实际占用率、停顿原因 | 只能说"相符"或"不相符" |

【实测】只用于第一类，【静态】只用于第二类。关于第三类的解释，不论与时间多么吻合，都仍标【假设】。

## 怎么在测试机上运行

所有命令都从仓库根目录执行，源码经标准输入送进固定镜像。第一个参数是空闲的物理卡号：

```bash
set -o pipefail
git archive HEAD labs/01-sgemm | bash env/run.sh 1 \
  'bash labs/01-sgemm/scripts/a800.sh test' > out.tar
```

把 `test` 换成下面的阶段名即可。日志显示在终端，结果文件打包在 `out.tar` 里：

| 阶段 | 做什么 |
|---|---|
| `build` | 编译，并输出每个内核的寄存器数、线程块上限与静态指令条数 |
| `test`、`test-full` | 正确性检查，含 warpId 与 laneId 核对 |
| `sanitize` | memcheck、racecheck 与 synccheck，默认排除 K12，并在日志里写 `EXCLUDED` |
| `sanitize-k12` | 单独对 K12 跑同样三种检查 |
| `tune` | K9、K10 候选的初筛与独立复测 |
| `bench`、`bench-extra` | 方阵主榜；长方、非对齐、小矩阵与 split-K |

容器断网，结束后自动删除。`git archive` 只包含已提交的文件。

> 教材、代码（[PR #10](https://github.com/YoctoHan/CUDA-Lab/pull/10)）和环境（[PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8)）目前在三个分支上。合并之前，要把后两者取到同一个工作区，命令才能运行。本页阶段名按 PR #10 的 `2fa8029` 核对。已在 A800 上跑过的阶段见 [09](09-results.md)。

## 内核与代码的对应

源码在 `src/kernels/`。命令行用变体名选择内核，例如 `--variants k05,k06`。

| 本教材 | 源文件 | 变体名 |
|---|---|---|
| K0 | `src/host/cublas_ref.hpp` | `k00` |
| K1 到 K5 | `k01_naive` 到 `k05_tile2d` | `k01` 到 `k05` |
| K6 及消融 | `k06_vectorize` | `k06_none`、`k06_t`、`k06_v`、`k06_tv`、`k06` |
| K7、K8 | `k07_k08_banks` | `k07`、`k08` |
| K9 | `k09_tuned` | `k09`、`k09_a6000` |
| K10 | `k10_warptile` | `k10`、`k10_a6000`、`k10_sw*`、`k10_split*` |
| K11、K12 | `k11_k12_double_buffer` | `k11`、`k12`（K12 未通过 synccheck，目前被隔离，见[第 08 章](08-open-questions.md)） |

除第 01 章的 K1 外，教材里的代码片段都是节选，省略了边界和写回，完整写法以源文件为准。片段改写自上游 MIT 代码，许可全文见 [LICENSE-SGEMM_CUDA.txt](LICENSE-SGEMM_CUDA.txt)。

## 符号

`C = α·A·B + β·C`，A 是 M×K，B 是 K×N，C 是 M×N，全部行主序 FP32。

| 符号 | 含义 |
|---|---|
| BM、BN、BK | 一个线程块负责的 C 的行数、列数，以及每步搬入的 K 方向厚度 |
| WM、WN | 一个 warp 负责的 C 的行数、列数 |
| TM、TN | 一个线程在一个子块里负责的 C 的行数、列数 |
| lane | 线程在 warp 内的位置，0 到 31 |
