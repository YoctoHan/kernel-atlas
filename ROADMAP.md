# 路线图

目标是先完成一本能亲手复现的中文小教材，即首卷 [labs/01-sgemm](labs/01-sgemm/README.md)，经 review 后冻结为 [v1.0.0](https://github.com/YoctoHan/CUDA-Lab/milestone/1)。后续实验复用同一套环境、测试基础和结果格式。

最后更新：2026-12-27

## 首卷任务

验收标准写在各 Issue 里，这里只跟踪状态和依赖。

| Issue | 内容 | 路径 | 依赖 | 状态 |
|---|---|---|---|---|
| [#1](https://github.com/YoctoHan/CUDA-Lab/issues/1) 翻译授权 | 完成私有完整译稿与校订；另行核查公开转载授权 | 不进仓库 | 无 | 进行中 |
| [#2](https://github.com/YoctoHan/CUDA-Lab/issues/2) 环境 | 可复用镜像与 A800 自检 | `env/smoke/` | 无 | 小例子自检已通过，[PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 待 review；性能计数器权限待验证 |
| [#3](https://github.com/YoctoHan/CUDA-Lab/issues/3) 代码 | K0 到 K10、测试、评测、调参与出图 | `labs/01-sgemm/` | GPU 验收依赖 #2 | 进行中 |
| [#4](https://github.com/YoctoHan/CUDA-Lab/issues/4) 实验 | A800 实测与原始数据 | `labs/01-sgemm/` | #2、#3 | 未开始 |
| [#5](https://github.com/YoctoHan/CUDA-Lab/issues/5) 教学 | 原创教程、图解、练习与答案 | `labs/01-sgemm/docs/`、`labs/01-sgemm/exercises/` | 实测结论依赖 #4 | 进行中 |
| [#6](https://github.com/YoctoHan/CUDA-Lab/issues/6) 冻结 | 干净复现、最终 review 与冻结 | 全仓库 | #1 至 #5 | 未开始 |

```mermaid
flowchart LR
    I1["#1 私有译稿与授权核查"] --> I6["#6 冻结"]
    I2["#2 环境"] --> I4["#4 实验"]
    I3["#3 代码"] --> I4
    I4 --> I5["#5 教学"]
    I5 --> I6
```

代码、环境和教材各自在独立分支上开 PR，互不等待，也不依赖路线图 PR 先合并。

## 译稿：交付与公开是两件事

- **私有交付，首版必须完成。** 完整中文译稿（含旁注、图注、公式、术语表和逐节校订记录）是首版的学习目标，放在项目私有文件区，由 YoctoHan 审阅。它没有完成，首卷就不冻结。
- **公开转载，单独决定。** 原文和图片的授权另行核查。授权未核实之前，译稿和原文图片不进入仓库的任何分支。公开范围由 YoctoHan review 后决定，不影响私有交付。

## 环境自检

[PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 提供了固定镜像的自检。在 GPU 主机上切到该分支后，从仓库根目录运行，参数是物理 GPU 序号：

```bash
bash env/smoke/smoke.sh 1
```

提交 `43139dd` 的记录来自一张 A800 80GB PCIe：7×5×3（M×N×K）、β=3 的用例 35/35 与 CPU FP64 一致，memcheck 报告 0 个错误。这只说明环境和小例子可用，不包含优化内核、性能数据或 Nsight Compute 性能计数器权限的验证。

## 推进顺序

1. **代码与环境并行。** 代码先完成编译和 CPU 侧检查，环境在 A800 上完成自检。
2. **正确性验收。** 在 A800 上跑通全部误差、边界和 Sanitizer 检查。没有通过的内核不进入下一步。
3. **调参与测速。** 先调参，再对选中的参数独立复测，最后跑主榜。
4. **回填教程。** 用实测结果替换“待测”，解释成功与失败的步骤。
5. **复现与冻结。** 从干净 checkout 重跑一遍，交 YoctoHan 最终 review。

## 协作约定

- `main` 只接收经 YoctoHan review 的 PR，不自动合并。
- 批准前不公开仓库、不打标签、不发布 Release。`v1.0.0` 发布后不再移动。
- A800 只由 Codex 操作，结果通过 PR 回填。没有实测就写“待测”，不填估计值。
- 仓库、日志和提交信息中不写内网地址、用户名、主机名、UUID 或凭证。

## 首卷之后

- K11、K12 双缓冲作为首卷的扩展内容，不阻塞 v1.0.0。
- 新主题在 `labs/` 下另开目录，沿用 `env/` 和首卷的结果格式。具体选题在首卷冻结后再定。
