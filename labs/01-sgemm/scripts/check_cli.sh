#!/usr/bin/env bash
# 核对“没有真正运行就不能算通过”的几种情况。需要 GPU，由 a800.sh test 调用。
set -uo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bad=0
must_fail() {
  local name=$1; shift
  if "$@" > "$tmp/log" 2>&1; then
    echo "FAIL 命令行检查 $name：应当返回非零"; cat "$tmp/log"; bad=1
  else
    echo "PASS 命令行检查 $name"
  fi
}
bench() { ./build/sgemm_bench --out "$tmp/s.csv" --meta "$tmp/m.json" --shapes 128 --rounds 1 --samples 1 --warmup 1 "$@"; }
must_fail 全部被拒绝 ./build/sgemm_test --variants k12 --shapes 130x100x34
must_fail 空变体测试 ./build/sgemm_test --variants ,
must_fail 空变体评测 bench --variants ,
must_fail 重复变体 bench --variants k05,k05
must_fail 没有Edge路径 bench --path edge --variants k01
if ! grep -q '^k01,edge,.*REJECTED' "$tmp/s.csv"; then echo 'FAIL k01 的 edge 请求没有记为 REJECTED'; bad=1; fi
# 基线放在任何位置都只出现一份：1 行核对加 1 行样本。
if bench --variants k05,k00 2> "$tmp/log" && [[ $(grep -c '^k00,' "$tmp/s.csv") == 2 ]]; then
  echo 'PASS 命令行检查 基线不重复'
else
  echo 'FAIL 基线重复或评测失败'; cat "$tmp/log"; bad=1
fi
exit $bad
