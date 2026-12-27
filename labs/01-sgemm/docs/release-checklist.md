# 发布前检查

给仓库所有者用。合并、转公开、打标签和发布都由所有者决定，本文只列出要看什么。

## 合并时别丢掉历史提交

复现脚本和文档链接依赖下面这些提交。若用 squash 或 rebase 合并后又删除分支，它们会变得不可达，脚本就取不到代码。

| 提交 | 用途 |
|---|---|
| `f384e5e` | 环境脚本 `env/run.sh`，PR #8 |
| `b0ce338` | 初版代码，K12 同步问题的证据，PR #10 历史 |
| `ec7c6f4` | 调参所用代码，PR #10 历史 |
| `2fa8029` | 主榜与复跑所用代码，PR #10 |
| `e6eff64` | 归档数据，PR #11；教材链接指向它 |

- [ ] 对 #8、#10、#11 使用 **merge commit**，或先保留这些分支。
- [ ] 合并后在新克隆里逐个确认提交仍属于默认分支的历史。空输出或报错都算没通过：

```bash
for c in f384e5e b0ce338 ec7c6f4 2fa8029 e6eff64; do
  git merge-base --is-ancestor "$c" origin/main && echo "$c 在 main 中" || echo "$c 不在 main 中"
done
```

## 内容

- [ ] 在新克隆中运行 [README](README.md#怎么复现) 的核对命令，全部通过。
- [ ] `python3 docs/fill_tables.py results/a800-20261227 --check` 报告表格一致（在 `labs/01-sgemm` 下运行，需先合入 #11）。
- [ ] 主线 K0 到 K10 与扩展（swizzle、split-K、K11、K12）没有混在同一张主榜里。
- [ ] 书中没有把缓存命中、bank conflict 或实际占用率写成观察。
- [ ] `09-results.md` 的"没有测到什么"仍然准确。

## 许可与隐私

- [ ] 上游 MIT 许可全文随代码和片段保留：`docs/LICENSE-SGEMM_CUDA.txt`、`src/kernels/LICENSE.SGEMM_CUDA`、`THIRD_PARTY_NOTICES.md`。
- [ ] 仓库任何分支都不含文章原文、译文或原图。公开译文需要另行取得授权，见 [sources.md](sources.md)。
- [ ] 原创部分的许可由所有者确认。
- [ ] 转公开前，在全部分支和历史中搜索主机名、用户名、内网地址、UUID 和凭证。PR、Issue 和其中的讨论也会一并公开。

## 仍留给以后

K12 的计时、硬件计数器、K10 与 K11 的同参数对比不是首版的条件，见 [09](09-results.md#没有测到什么)。
