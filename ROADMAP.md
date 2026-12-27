# 路线图

目标是先完成一本能亲手复现的中文小教材，即首卷 [labs/01-sgemm](labs/01-sgemm/README.md)，经 review 后冻结为 [v1.0.0](https://github.com/YoctoHan/CUDA-Lab/milestone/1)。后续实验复用同一套环境、测试基础和结果格式。

最后更新：2026-12-27

## 首卷任务

验收标准写在各 Issue 里，这里只跟踪状态和依赖。

| Issue | 内容 | 路径 | 依赖 | 状态 |
|---|---|---|---|---|
| [#1](https://github.com/YoctoHan/CUDA-Lab/issues/1) 翻译授权 | 核查原文与图片授权，完成私有译稿 | 不进仓库 | 无 | 进行中 |
| [#2](https://github.com/YoctoHan/CUDA-Lab/issues/2) 环境 | 可复用镜像与 A800 自检 | `env/smoke/` | 无 | 镜像自检已跑通，待提交 |
| [#3](https://github.com/YoctoHan/CUDA-Lab/issues/3) 代码 | K0 到 K10、测试、评测、调参与出图 | `labs/01-sgemm/` | GPU 验收依赖 #2 | 进行中 |
| [#4](https://github.com/YoctoHan/CUDA-Lab/issues/4) 实验 | A800 实测与原始数据 | `labs/01-sgemm/` | #2、#3 | 未开始 |
| [#5](https://github.com/YoctoHan/CUDA-Lab/issues/5) 教学 | 原创教程、图解、练习与答案 | `labs/01-sgemm/docs/`、`labs/01-sgemm/exercises/` | 实测结论依赖 #4 | 进行中 |
| [#6](https://github.com/YoctoHan/CUDA-Lab/issues/6) 冻结 | 干净复现、最终 review 与冻结 | 全仓库 | #1 至 #5 | 未开始 |

```mermaid
flowchart LR
    I1["#1 翻译授权"] --> I6["#6 冻结"]
    I2["#2 环境"] --> I4["#4 实验"]
    I3["#3 代码"] --> I4
    I4 --> I5["#5 教学"]
    I5 --> I6
```

#1 只需要有明确结论。未取得翻译许可时，译稿继续保持私有，不影响首卷冻结。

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
