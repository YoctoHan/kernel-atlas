# 发布前检查

给仓库所有者用。合并、转公开、打标签和发布都由所有者决定，本文只列出要看什么。

## 核对首卷的固定提交

以下六个提交都在 `main` 的历史中。短号仅用于阅读，链接和检查命令使用完整提交号。历史教材保留了当时的分支名，实际复现请用[当前命令](../README.md#运行与复现)。

| 提交 | 用途 |
|---|---|
| [`f384e5e`](https://github.com/YoctoHan/kernel-atlas/blob/f384e5e66a2d29f8a69b8b32534ad574182b19ba/env/run.sh) | 环境脚本，PR #8 |
| [`96422a0`](https://github.com/YoctoHan/kernel-atlas/tree/96422a06750ecd538c66795ee19436fec2867669/labs/01-sgemm/docs) | 教材快照，PR #9 |
| [`b0ce338`](https://github.com/YoctoHan/kernel-atlas/commit/b0ce3387890857fe9a2ae192d809b36549d6077f) | 初版代码，K12 同步问题的证据，PR #10 历史 |
| [`ec7c6f4`](https://github.com/YoctoHan/kernel-atlas/commit/ec7c6f4a8fee057e8b5be80aafc743c0ff7ecf0c) | 调参所用代码，PR #10 历史 |
| [`2fa8029`](https://github.com/YoctoHan/kernel-atlas/tree/2fa80297152faceda453bb72edb4e829d3183da3/labs/01-sgemm) | 主榜与复跑所用代码，PR #10 |
| [`e6eff64`](https://github.com/YoctoHan/kernel-atlas/tree/e6eff6446fa486eb0f941ef7109825a61fceb735/labs/01-sgemm/results/a800-20261227) | 归档数据与整套复跑脚本，PR #11 |

- [ ] 在仅克隆 `main` 的仓库根目录执行以下检查。每项都应输出 `OK`，任何提交或路径缺失都会返回非零状态。

```bash
(
  set -e
  while read -r sha file; do
    git merge-base --is-ancestor "$sha" main
    git cat-file -e "$sha:$file"
    echo "OK $sha $file"
  done <<'COMMITS'
f384e5e66a2d29f8a69b8b32534ad574182b19ba env/run.sh
96422a06750ecd538c66795ee19436fec2867669 labs/01-sgemm/docs/README.md
b0ce3387890857fe9a2ae192d809b36549d6077f labs/01-sgemm/src/registry.cu
ec7c6f4a8fee057e8b5be80aafc743c0ff7ecf0c labs/01-sgemm/scripts/a800.sh
2fa80297152faceda453bb72edb4e829d3183da3 labs/01-sgemm/CMakeLists.txt
e6eff6446fa486eb0f941ef7109825a61fceb735 labs/01-sgemm/results/a800-20261227/run-all.sh
COMMITS
)
```

## 内容

- [ ] 在新克隆中运行 [README](README.md#怎么复现) 的核对命令，全部通过。
- [ ] 在 `labs/01-sgemm` 下执行 `python3 docs/fill_tables.py results/a800-20261227 --check`，所有表格一致。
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
