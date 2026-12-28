# 来源与许可

核查日期：2026-12-27。只查了公开信息，没有联系作者。

| 材料 | 公开许可 | 本仓库的做法 |
|---|---|---|
| [SGEMM_CUDA 代码](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d)，固定在 `5a7dcc5` | [MIT](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/LICENSE)，版权 2023 Simon Boehm | 可以改用，保留版权和许可全文，写明变更 |
| [CUDA Matmul 工作日志](https://siboehm.com/articles/22/CUDA-MMM) 正文，2022-12-31 | 已核对原页 HTML，没有找到许可声明 | 不收录原文或译文，只链接 |
| 上述文章的图片 | 没有找到许可声明，其中两张另有来源（NVIDIA 博客、一篇博士论文） | 不收录，图全部重画 |
| NVIDIA 文档 | 未核查转载条款 | 只引用事实并附链接 |

没有声明许可，不等于允许转载。仓库代码的 MIT 许可也不会自动覆盖另一个网站上的文章。文章译文能否公开，需要作者明确同意或找到明确许可。在此之前，本仓库任何分支都不包含译文。

## 哪些内容来自上游

- K1 到 K12 的编号、优化顺序和分块参数记号沿用上游。
- 教材和练习中的短代码片段按上游算法改写，用于说明差异，受上游 MIT 许可约束。版权声明和许可全文随教材保留在 [LICENSE-SGEMM_CUDA.txt](LICENSE-SGEMM_CUDA.txt)，与上游 `LICENSE` 逐字相同。
- 标【来源】的 A6000 数字来自上游 README，本仓库没有复现。
- K11、K12 是文章发表后加入代码仓库的内容，时间依据是提交历史（2023 年 2 月至 3 月）。

讲解文字、推导、图、消融设计、索引模型和练习为本仓库原创。

## 教材片段的改动

| 位置 | 上游文件（`src/kernels/`） | 改动 |
|---|---|---|
| 第 01 章 | `1_naive.cuh`、`2_kernel_global_mem_coalesce.cuh` | 重命名变量，补上边界判断，β=0 时不读 C |
| 第 02 章 | `3_kernel_shared_mem_blocking.cuh` | 重命名变量，省略坐标、边界和写回 |
| 第 03 章、练习 3.4 | `4_kernel_1D_blocktiling.cuh`、`5_kernel_2D_blocktiling.cuh` | 重命名变量，改写搬运循环，省略边界和写回 |
| 第 04 章 | `6_kernel_vectorize.cuh` | 只摘下标表达式，拆成可单独开关的消融 |
| 第 05 章 | `7_kernel_resolve_bank_conflicts.cuh`、`8_kernel_bank_extra_col.cuh` | 只摘下标表达式，常数改用符号推导 |
| 第 07 章 | `10_kernel_warptiling.cuh` | 重命名变量，合并坐标计算 |
| `exercises/check/index_model.py` | 上列文件与 `9_kernel_autotuned.cuh` | 用 Python 重写下标公式，不含内核代码 |

第 00 章的 cuBLAS 调用和第 08 章的 swizzle 映射由本项目编写。代码目录的逐项改动见 [PR #10](https://github.com/YoctoHan/kernel-atlas/pull/10) 的 `THIRD_PARTY_NOTICES.md`。

## 实测数据来自哪里

标【实测】的数字来自代码提交 `2fa8029`、数据提交 [`e6eff64`](https://github.com/YoctoHan/kernel-atlas/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/README.md)，由项目所有者一方在 A800 上运行。教材线程没有 GPU，只读取归档并重算表格。标【静态】的指令条数来自同一归档的 `sass_count.csv`；K8 补 8 列的例子是另外用 nvcc 12.9.86 编译得到的，没有运行。

## 与上游的主要差别

- 上游评测使用 α=0.5、β=3，并在重复计时中不重置 C。本卷主榜用 α=1、β=0，β 另行验证。
- 上游与 cuBLAS 比较时用固定绝对误差 0.01。本卷使用相对误差界和独立的 CPU FP64 结果。
- 上游的分块内核没有通用的边界处理。本卷要求拒绝或回退，并在输出中标明。
- 上游的 K6 同时包含转置、`float4` 读取和 `float4` 写回。本卷拆开消融。
