#!/usr/bin/env bash
# 初筛全部候选，再用另一个进程、另一组数据和顺序独立复测前几名。由 a800.sh tune 调用。
set -euo pipefail
out=$1
tune=./build/sgemm_tune
rc=0
$tune --kernel-info "$out/tune_kernel_info.csv"
# 有候选核对失败时程序返回非零：保留数据继续汇总，最后仍报告失败。
$tune --out "$out/tune_screen.csv" --meta "$out/tune_screen_meta.json" \
  --shapes 1024,2048,4096 --rounds 2 --samples 5 --warmup 2 --seed 20221 || rc=1
ids=$(python3 tools/tune_select.py shortlist "$out/tune_screen.csv" --top 5)
[[ -n $ids ]] || { echo '初筛没有可用候选' >&2; exit 1; }
$tune --out "$out/tune_retest.csv" --meta "$out/tune_retest_meta.json" --variants "$ids" \
  --shapes 1024,2048,4096 --rounds 5 --samples 20 --seed 90210 || rc=1
python3 tools/tune_select.py final "$out/tune_screen.csv" "$out/tune_retest.csv" \
  --out "$out/tuning.csv" --json "$out/tuning_selected.json"
exit $rc
