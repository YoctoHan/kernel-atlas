# 首卷 A800 实验记录

单卡 NVIDIA A800 80GB PCIe，驱动 580.159.04，环境脚本见 [PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 的 `f384e5e`。测试使用同一固定镜像，启动时关闭 TF32。下列数据来自开发过程，保留原始记录便于独立核查。

- [初版](initial/)固定在 [b0ce338](https://github.com/YoctoHan/CUDA-Lab/commit/b0ce3387890857fe9a2ae192d809b36549d6077f)。21 种形状，2,556 项通过，828 次显式拒绝快路径。内存与竞争检查通过，但额外 synccheck 在扩展 K12 报 Missing wait。排除 K12 后重新检查同步通过，再做六档方阵计时。K9 和 K10 尚用 A100 设置，K5 至 K8 的对齐方式后来改过。该组仅作历史对照。
- [调参](tuning/)固定在 [ec7c6f4](https://github.com/YoctoHan/CUDA-Lab/commit/ec7c6f4a8fee057e8b5be80aafc743c0ff7ecf0c)。用同版本的 `bash labs/01-sgemm/scripts/a800.sh tune`。444 个组合中静态排除 172 个，272 个实测，11 个进独立复测。目标为 1024、2048、4096 三档相对 cuBLAS 比例的几何均值。参数见 [tuning_selected.json](tuning/tuning_selected.json)，同一行并非所有尺寸上的最优值。

本轮未获取 GPU 硬件计数器。时间与静态代码不能证明缓存、冲突和占用率的实际变化。
