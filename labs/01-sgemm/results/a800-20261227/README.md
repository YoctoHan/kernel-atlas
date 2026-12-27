# 首卷 A800 实验记录

在一张 NVIDIA A800 80GB PCIe 上用 FP32 测 SGEMM，关闭 TF32，α=1，β=0。主榜固定在 [2fa8029](https://github.com/YoctoHan/CUDA-Lab/commit/2fa80297152faceda453bb72edb4e829d3183da3)。同一份源码在两个新容器里分别编译和测试。两次全量正确性明细逐字节相同，性能分别列出，未挑最快的一次。

**先看 [两轮核验表](核验.md)**，再从 [方阵主榜](main/summary.md)、[长方形与尾块](extra/summary_rect.md)、[小矩阵和 Split-K](extra/summary_small.md) 选一个现象，用 [原始样本](main/samples.csv) 验证自己的解释。

![4096 方阵的吞吐中位数与 p10 至 p90](figures/main_largest.svg)

## 三道读图题

1. **优化的收益会一直增加吗？** 4096 方阵从 K1 的 290.8 提高到 K6 的 14,419.4 GFLOP/s。K7 接近 K6，K8 降到 12,328.2。对照 [K6 的四种改法](figures/k06_ablation.svg)、[寄存器与共享内存](main/kernel_info.csv) 和 [静态指令](main/sass_count.csv)，列出下一步想测的硬件事件。当前环境未开放 GPU 性能计数器，单靠时间与静态指令无法证明缓存命中、bank 冲突或实际占用率变化。
2. **给 4096 单独选参数，会得到同一个答案吗？** 默认 K10 在这个尺寸达到 cuBLAS 的 86.36%，重新编译后为 85.28%。沿用 A6000 参数的对照组分别达到 89.22% 和 88.29%。调参的目标是三个尺寸的几何平均值，搜索范围也有限。查看 [候选排名](figures/tuning.svg) 和 [六档相对吞吐](figures/ratio_by_size.svg)，还能发现首次主榜上 128 至 2048 的五档方阵中 K9 均超过 K10。
3. **M、N 小而 K 大时，怎样让更多线程块参与？** 对 128×128×1024，K10 的中位吞吐为 256.2 GFLOP/s，Split-K 分成八份后为 1,499.4。用 [小矩阵对照图](figures/small_and_splitk.svg) 找出分成八份仍低于 cuBLAS 四分之一的形状，再考虑归约和临时空间的代价。图中星号表示走尾块路径。

## 哪些数据通过了检查

- [全量测试](main/correctness_full.csv)覆盖 21 种形状，2,508 项通过，0 项失败。另有 792 次快速路径拒绝，单独计数。参考值、数据分布、α、β、路径和最大误差均在表中。
- [常规检查](checks/)和 [K12 隔离检查](checks/k12/)都通过了 memcheck、racecheck、synccheck。K12 曾在初版触发同步问题，主程序仍保留隔离提示。修复后的 [独立全量测试](replay/correctness_k12.csv)通过 48 项，另有 36 次快速路径拒绝。K12 未计时。K11 为拓展实验，4096 方阵两次分别达到 89.74% 和 88.75%。
- 主榜与 [新容器复跑](replay/summary.md)各有 25 个变体、6 档尺寸，每组 5 次预热，3 轮各 20 个样本。CUDA Events 测时，按 2MNK 计算 GFLOP/s，比例为同轮同尺寸两组中位吞吐之比。单个样本可含多次调用，见 launches 列。两轮使用相同种子，未锁频。[运行配置](main/meta.json)和[复跑配置](replay/meta.json)记录了实际环境。

## 在本地核对或重做

在本目录运行下列命令。核对原始样本只需 Python 3.8 及以上版本的标准库，覆盖主榜、复跑、调参和正确性。补充图表另需同卷的 tools 目录和 Matplotlib 3.10.8。先核对文件，再按需重画。

```bash
shasum -a 256 -c SHA256SUMS   # Linux 也可使用 sha256sum -c SHA256SUMS
python3 verify.py | diff - 核验.md
python3 render.py
```

在有 Python 3.8 或更高版本、NVIDIA Container Toolkit、空闲 GPU 和对应镜像的 Linux 主机上，从包含下述历史提交的完整 Git 仓库根目录运行。将 1 换成确认空闲的物理卡号，输出目录须尚不存在。脚本按历史提交依次调参、验证、计时和复跑，输出每个阶段的日志和数据包。新搜索的结果不会覆盖固定参数。仅下载源码压缩包无法取出历史提交。

```bash
bash labs/01-sgemm/results/a800-20261227/run-all.sh 1 "$HOME/a800-reproduction"
```

最后一步自动生成 `$HOME/a800-reproduction/核验.md`，同时列出新搜索的胜出参数和固定参数，以及相对首卷的吞吐变化。若只想重新核对已完成的输出，可从仓库根目录单独执行下列命令。请保持首卷原始数据完整以供比较。

```bash
python3 labs/01-sgemm/results/a800-20261227/verify.py "$HOME/a800-reproduction"
```

## 实验沿革

单卡 NVIDIA A800 80GB PCIe，驱动 580.159.04，环境脚本见 [PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 的 `f384e5e`。测试使用同一固定镜像，启动时关闭 TF32。下列数据来自开发过程，保留原始记录便于独立核查。

- [初版](initial/)固定在 [b0ce338](https://github.com/YoctoHan/CUDA-Lab/commit/b0ce3387890857fe9a2ae192d809b36549d6077f)。21 种形状，2,556 项通过，828 次显式拒绝快路径。内存与竞争检查通过，但额外 synccheck 在扩展 K12 报 Missing wait。排除 K12 后重新检查同步通过，再做六档方阵计时。K9 和 K10 尚用 A100 设置，K5 至 K8 的对齐方式后来改过。该组仅作历史对照。
- [调参](tuning/)固定在 [ec7c6f4](https://github.com/YoctoHan/CUDA-Lab/commit/ec7c6f4a8fee057e8b5be80aafc743c0ff7ecf0c)。用同版本的 `bash labs/01-sgemm/scripts/a800.sh tune`。444 个组合中静态排除 172 个，272 个实测，11 个进独立复测。目标为 1024、2048、4096 三档相对 cuBLAS 比例的几何均值。参数见 [tuning_selected.json](tuning/tuning_selected.json)，同一行并非所有尺寸上的最优值。
