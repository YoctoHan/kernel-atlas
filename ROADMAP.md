# 路线图

目标是先完成一本能亲手复现的中文小教材，即首卷 [labs/01-sgemm](labs/01-sgemm/README.md)，经 review 后冻结为 [v1.0.0](https://github.com/YoctoHan/CUDA-Lab/milestone/1)。后续实验复用同一套环境、测试基础和结果格式。

最后更新：2026-12-27

**当前阶段：最终 review。** 代码已冻结在 `2fa8029`，A800 实测已完成。

## 首卷任务

验收标准写在各 Issue 里，这里只跟踪状态和依赖。所有 Issue 在 YoctoHan 确认前保持打开。

| Issue | 内容 | 提交位置 | 依赖 | 状态 |
|---|---|---|---|---|
| [#1](https://github.com/YoctoHan/CUDA-Lab/issues/1) 翻译授权 | 私有完整译稿与校订；公开转载授权 | 译稿不进仓库 | 无 | 译稿初稿已完成，待审阅；文章和图片未找到许可声明，暂不公开 |
| [#2](https://github.com/YoctoHan/CUDA-Lab/issues/2) 环境 | 固定镜像、启动脚本与自检 | [PR #8](https://github.com/YoctoHan/CUDA-Lab/pull/8)，`f384e5e` | 无 | 已在 A800 上通过，待 review |
| [#3](https://github.com/YoctoHan/CUDA-Lab/issues/3) 代码 | K0 到 K10、测试、评测、调参与出图 | [PR #10](https://github.com/YoctoHan/CUDA-Lab/pull/10)，`2fa8029` | #2 | 已冻结，数值检查与三项 Sanitizer 检查通过，待 review |
| [#4](https://github.com/YoctoHan/CUDA-Lab/issues/4) 实验 | A800 实测、图表与离线核验 | [PR #11](https://github.com/YoctoHan/CUDA-Lab/pull/11)，`e6eff64` | #2、#3 | 主榜与复跑已完成，待 review |
| [#5](https://github.com/YoctoHan/CUDA-Lab/issues/5) 教学 | 原创教程、图解、练习与答案 | [PR #9](https://github.com/YoctoHan/CUDA-Lab/pull/9)，`566ac6c` | #4 | 正文、练习和实测回填已完成，待 review |
| [#6](https://github.com/YoctoHan/CUDA-Lab/issues/6) 冻结 | 复现、最终 review 与冻结 | 全仓库 | #1 至 #5 | 进行中，见[发布前检查](#发布前检查) |

```mermaid
flowchart LR
    I1["#1 私有译稿与授权核查"] --> I6["#6 冻结"]
    I2["#2 环境"] --> I4["#4 实验"]
    I3["#3 代码"] --> I4
    I4 --> I5["#5 教学"]
    I5 --> I6
```

## 译稿：交付与公开是两件事

- **私有交付，首版必须完成。** 完整中文译稿（含旁注、图注、公式、术语表和逐节校订记录）是首版的学习目标，放在项目私有文件区，由 YoctoHan 审阅。它没有完成，首卷就不冻结。
- **公开转载，单独决定。** 原文和图片的授权另行核查。目前没有找到文章的许可声明，另有两张图出自第三方，需要单独取得许可。授权未核实之前，译稿和原文图片不进入仓库的任何分支。公开范围由 YoctoHan review 后决定，不影响私有交付。

## 主线与扩展

**主线是 K0 到 K10，** 也是 v1.0.0 的范围。4096 方阵上，K10 两轮分别为 cuBLAS 的 86.36% 和 85.28%。各内核、各尺寸的结果和反例见[首卷说明](labs/01-sgemm/README.md#实测结果)。

**扩展不计入主线结论，也不阻塞 v1.0.0。**

- K11 双缓冲：4096 方阵两轮为 89.74% 和 88.75%。
- K12 异步双缓冲：早期版本没有通过 synccheck，改写后单独复验通过。它没有计时，程序默认仍隔离。

## 实测阶段

原始记录都在 [PR #11](https://github.com/YoctoHan/CUDA-Lab/pull/11)。各阶段的用途不同，不能混用：

| 阶段 | 代码版本 | 结果 | 用途 |
|---|---|---|---|
| 预跑 | `b0ce338` | 2,556 项通过，828 次快路径拒绝；K12 未通过 synccheck | 历史对照，不作性能结论 |
| 调参与独立复测 | `ec7c6f4` | 444 组，静态淘汰 172，实测 272，其中 11 组复测 | 选定 K9、K10 参数 |
| 正式主榜 | `2fa8029` | 2,508 项通过，792 次快路径拒绝，0 失败；25 个变体、6 档尺寸 | **性能结论的来源** |
| 新容器复跑 | `2fa8029` | 正确性明细与主榜逐字节相同；4096 K10 吞吐低 1.29% | 检查重复性 |

预跑与主榜的通过数不同，是因为主榜把 K12 移到单独的测试里（48 项通过，36 次拒绝），不是漏测。

**已知限制：没有硬件计数器。** 默认容器权限下 ncu 返回 `ERR_NVGPUCTRPERM`，本项目不为此提权。bank conflict 次数、缓存命中率和实际占用率没有直接观测，教材只能写成推断。

## 发布前检查

已完成，依据均为上表所列提交：

- [x] 主线全量数值检查通过，memcheck、racecheck、synccheck 通过。
- [x] 主榜在两个新容器里各编译、运行一次，两轮数据都保留。
- [x] 从原始样本重算汇总，与[核验表](https://github.com/YoctoHan/CUDA-Lab/blob/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227/核验.md)一致，69 个文件的校验和全部匹配。
- [x] 五个分支在本地临时合并没有冲突；合并后的 CPU 模拟、工具测试、练习检查和图表重画都能运行。
- [x] 按关键字检查了各分支的提交历史，没有发现内网地址、用户目录、GPU UUID、凭证、译稿或位图图片。
- [x] 教材各章已按 `e6eff64` 回填实测。
- [x] 上游 MIT 代码附有版权声明、许可全文和改动说明。

合入前：

- [ ] YoctoHan 审阅五个 PR。
- [ ] YoctoHan 审阅私有译稿，并决定公开范围。

合入时：

- [ ] **使用普通合并（Create a merge commit），不用 squash 或 rebase。** 复现脚本和文档链接依赖 `f384e5e`、`b0ce338`、`ec7c6f4`、`2fa8029` 和 `e6eff64`。压缩历史并删除分支后，这些提交可能取不到。建议顺序为 #8、#10、#11、#9、#7。

合入后、冻结前：

- [ ] 确认上述五个提交都在 `main` 的历史中。检查命令见教材的[发布前检查](https://github.com/YoctoHan/CUDA-Lab/blob/docs/sgemm-course/labs/01-sgemm/docs/release-checklist.md)。
- [ ] 首卷 README 和本文中指向教材分支的链接改为相对链接，并检查全部链接。
- [ ] 从 `main` 的全新完整克隆开始，按首卷 README 走一遍离线核验和 CPU 模拟，并在 A800 上完整运行一次 `run-all.sh`。
- [ ] 汇总源码、教程、练习、环境、原始结果和勘误，生成整卷校验和。
- [ ] YoctoHan 批准后，才打 `v1.0.0` 标签和发布。是否公开仓库另行决定。

## 协作约定

- `main` 只接收经 YoctoHan review 的 PR，不自动合并。
- 批准前不公开仓库、不打标签、不发布 Release。`v1.0.0` 发布后不再移动。
- A800 只由 Codex 操作，结果通过 PR 提交。没有实测就写“待测”，不填估计值。
- 仓库、日志和提交信息中不写内网地址、用户名、主机名、UUID 或凭证。

## 首卷之后

- 新主题在 `labs/` 下另开目录，沿用 `env/` 和首卷的结果格式。具体选题在首卷冻结后再定。
