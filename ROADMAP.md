# 路线图

目标是先完成一本能亲手复现的中文小教材，即首卷 [labs/01-sgemm](labs/01-sgemm/README.md)，经 review 后冻结为 [v1.0.0](https://github.com/YoctoHan/CUDA-Lab/milestone/1)。后续实验复用同一套环境、测试基础和结果格式。

最后更新：2026-12-27

## 首卷任务

验收标准写在各 Issue 里，这里只跟踪状态和依赖。

| Issue | 内容 | 路径 | 依赖 | 状态 |
|---|---|---|---|---|
| [#1](https://github.com/YoctoHan/CUDA-Lab/issues/1) 翻译授权 | 完成私有完整译稿与校订；另行核查公开转载授权 | 不进仓库 | 无 | 译稿与校订初稿已完成，待 YoctoHan 审阅；文章和图片未找到许可声明，暂不公开 |
| [#2](https://github.com/YoctoHan/CUDA-Lab/issues/2) 环境 | 可复用镜像、通用启动脚本与 A800 自检 | `env/` | 无 | 自检已通过，[PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 待 review；硬件计数器不可用，列为已知限制 |
| [#3](https://github.com/YoctoHan/CUDA-Lab/issues/3) 代码 | K0 到 K10、测试、评测、调参与出图 | `labs/01-sgemm/` | GPU 验收依赖 #2 | [PR #10](https://github.com/YoctoHan/CUDA-Lab/pull/10) 已开；`b0ce338` 在 A800 上通过全量数值检查（2556 项，零失败），memcheck、racecheck 通过；K0 到 K11 的 synccheck 通过；**K12 在该提交上未通过（224 errors）**；后续提交需重新验证 |
| [#4](https://github.com/YoctoHan/CUDA-Lab/issues/4) 实验 | A800 实测与原始数据 | `labs/01-sgemm/` | #2、#3 | [PR #11](https://github.com/YoctoHan/CUDA-Lab/pull/11) 已开；预跑、调参与独立复测已完成，正式主榜待运行 |
| [#5](https://github.com/YoctoHan/CUDA-Lab/issues/5) 教学 | 原创教程、图解、练习与答案 | `labs/01-sgemm/docs/`、`labs/01-sgemm/exercises/` | 实测结论依赖 #4 | [PR #9](https://github.com/YoctoHan/CUDA-Lab/pull/9) 已开，实测结果待回填 |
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
- **公开转载，单独决定。** 原文和图片的授权另行核查。目前没有找到文章的许可声明，另有两张图出自第三方，需要单独取得许可。授权未核实之前，译稿和原文图片不进入仓库的任何分支。公开范围由 YoctoHan review 后决定，不影响私有交付。

## 环境与运行方式

[PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8) 提供固定镜像的自检和通用启动脚本，当前提交为 `f384e5e`。合入之前需先取得该分支上的 `env/`。以下命令在 GPU 主机的仓库根目录运行，`1` 是物理 GPU 序号。

先确认环境可用：

```bash
bash env/smoke/smoke.sh 1
```

再运行首卷代码，各阶段命令见[首卷 README](labs/01-sgemm/README.md#运行)：

```bash
set -o pipefail
git archive HEAD labs/01-sgemm | bash env/run.sh 1 '在容器中执行的命令'
```

各卷的编译、测试和评测命令都要能这样运行，因此需要满足：

- 只使用已提交的文件。`git archive` 不带未提交的改动和 Git 历史，代码 SHA 要用 `git rev-parse HEAD` 单独记录。
- 不依赖网络。容器断网，编译时不能下载依赖。
- 编译和运行放在同一条命令里，结果经标准输出带回。容器结束后自动删除，编译日志应写到标准错误。

**自检结果。** 一张 A800 80GB PCIe 上，7×5×3（M×N×K）、β=3 的用例 35/35 与 CPU FP64 一致，memcheck 报告 0 个错误。换用通用脚本后复验再次通过。这不包含优化内核和正式性能数据。

**已知限制：没有硬件计数器。** 默认容器权限下，ncu 返回 `ERR_NVGPUCTRPERM`，采集不到计数器。本项目不为此提高权限，首卷验收也不依赖计数器。CUDA Events 计时不受影响。bank conflict 次数、缓存命中率和实际占用率都没有直接观测，教材只能把它们写成推断。

## 实测阶段

原始记录在 [PR #11](https://github.com/YoctoHan/CUDA-Lab/pull/11)。三个阶段的数据用途不同，不能混用：

| 阶段 | 代码版本 | 状态 | 用途 |
|---|---|---|---|
| 预跑 | `b0ce338` | 已完成 | 验证正确性与评测流程。K9、K10 使用 A100 参数，K5 到 K8 的对齐方式后来有改动，计时只作历史对照 |
| 调参与独立复测 | `ec7c6f4` | 已完成：444 组，静态淘汰 172，实测 272，其中 11 组独立复测 | 选定 K9、K10 参数，不作主榜 |
| 正式主榜 | #10 应用选定参数后的提交 | **待运行** | 本卷性能结论的唯一来源 |

正式主榜完成并经 YoctoHan 确认后，才把性能数字写进 README 和教程。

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

- K11、K12 双缓冲作为首卷的扩展内容，不阻塞 v1.0.0。K12 目前没有通过 synccheck，修复并复验之前不标为可用，也不参与测速。
- 新主题在 `labs/` 下另开目录，沿用 `env/` 和首卷的结果格式。具体选题在首卷冻结后再定。
