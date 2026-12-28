# Kernel Atlas

**为明确的 GPU 工作负载选择算子实现。** 给定硬件、数值语义和真实输入分布，比较候选的总耗时，记录哪些形状值得启用，哪些需要回退。

[路线图](ROADMAP.md) · [离线排序工具](tools/rank_candidates.py) · [SGEMM 研究](labs/01-sgemm/README.md) · [中文教材](labs/01-sgemm/docs/README.md)

## 用一组输入做选择

从仓库根目录运行，只需 Python 标准库。示例是**合成数据**，与 GPU 实测无关。

```bash
python3 tools/rank_candidates.py examples/synthetic.json
python3 -m unittest discover -s tests
```

[示例输入](examples/synthetic.json)中，`8x2048` 调用 4 次，`128x2048` 调用 1 次。

| 实现 | 目标总耗时 | 结果 |
| --- | ---: | --- |
| 基线 | 4 × 4 + 12 = 28 µs | 参照 |
| specialized | 4 × 2 + 13 = 21 µs | 加速比 28 / 21 ≈ 1.33×，完整覆盖目标 |
| unchanged | 28 µs | 与基线持平 |
| partial | 无法计算 | 缺少第二种输入 |

`specialized` 在目标之外的 `7x2048` 上从 4 µs 退化到 8 µs。这个反例保留在报告中，提醒调用方限制分派范围。只关心一个形状时，把 `targets` 改为只含该形状、权重为 1 的对象。

## 数据约定

每个文件只描述同一设备、同一算子语义与同一次对照。混合精度、布局、步幅或执行阶段时，为每种输入分配不同的键，例如 `decode/fp16/8x2048/contiguous`。真实比较需另存原始样本、硬件和软件版本、源码提交、容差与测量方法。

| 字段 | 约定 |
| --- | --- |
| `targets` | 输入键到调用次数或相对频数。使用有限正数。 |
| `baseline_us` | 输入键到基线单次延迟（µs）。每个目标都需要基线。 |
| `candidates` | 实现名到各输入的观测。每条观测含 `us` 和显式布尔值 `correct`。 |
| `synthetic` | 示例设为 `true`，并在命令行输出中保留标记。 |

用 `Σ(频数 × 基线延迟) / Σ(频数 × 候选延迟)` 排序。缺少目标、耗时无效或数值检查未通过时，查看 `eliminated`。目标外退化与异常见 `non_target`。总耗时相同按名称排列。与基线相对差异在 1e-12 内按持平处理，超过此范围且更快才有 `winner`，否则返回 `null`。排序只用于筛选，进入调用方前仍需独立复测和回退验证。

## 已完成的研究

[01 · SGEMM](labs/01-sgemm/README.md) 在 A800 上比较 FP32 矩阵乘法的多种实现。K9 与 K10 在不同尺寸上互有胜负。旧调参工具仍使用当时定义的目标，结果与复现脚本按原提交保存。

- [代码与测试](labs/01-sgemm/) · [原始样本及校验和](labs/01-sgemm/results/a800-20261227/README.md) · [历史环境](env/README.md)
- [教材目录](labs/01-sgemm/docs/README.md) · [动手练习](labs/01-sgemm/exercises/README.md) · [未解决的问题](labs/01-sgemm/docs/08-open-questions.md)

首卷参考 Simon Boehm 的[文章](https://siboehm.com/articles/22/CUDA-MMM)与[代码](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d)。原创内容采用 [MIT](LICENSE)。上游版权、许可和修改说明见 [第三方声明](THIRD_PARTY_NOTICES.md)。文章正文和图片的转载权限需单独核实。
