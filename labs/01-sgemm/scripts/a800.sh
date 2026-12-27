#!/usr/bin/env bash
# 在 GPU 容器里执行一个阶段。日志走 stderr，结果打成 tar 从 stdout 送回宿主机。
# 用法: bash labs/01-sgemm/scripts/a800.sh <build|test|test-full|sanitize|sanitize-k12|tune|bench|bench-extra>
# 环境变量 CUDALAB_IMAGE_DIGEST 由启动容器的一方传入实际镜像；不传则元数据记为 unknown。
# 失败时仍会送回已有结果，但返回非零状态。
set -uo pipefail
stage=${1:?缺少阶段名}
case $stage in
  build|test|test-full|sanitize|sanitize-k12|tune|bench|bench-extra) ;;
  *) echo "未知阶段 $stage" >&2; exit 2 ;;
esac
cd -- "$(dirname -- "$0")/.."
export NVIDIA_TF32_OVERRIDE=0
out=$(mktemp -d)  # 每次新建，不会带入上一次的结果
trap 'rm -rf "$out"' EXIT
jobs=$(nproc); (( jobs > 8 )) && jobs=8

run() {
  set -e
  local tuner=OFF
  [[ $stage == tune ]] && tuner=ON
  cmake -S . -B build -DSGEMM_BUILD_TUNER=$tuner
  cmake --build build -j "$jobs"
  gpu_state before
  case $stage in
    build)
      ./build/sgemm_bench --kernel-info "$out/kernel_info.csv"
      python3 tools/sass_count.py build/sgemm_bench --out "$out/sass_count.csv" ;;
    test)
      bash scripts/check_cli.sh
      ./build/sgemm_test --suite quick --csv "$out/correctness_quick.csv" ;;
    test-full) ./build/sgemm_test --suite full --csv "$out/correctness_full.csv" ;;
    sanitize) sanitize all ;;          # 被隔离的变体会在日志里标为 EXCLUDED
    sanitize-k12) sanitize k12 ;;
    bench)
      ./build/sgemm_bench --kernel-info "$out/kernel_info.csv"
      ./build/sgemm_bench --out "$out/samples.csv" --meta "$out/meta.json"
      python3 tools/summarize.py "$out/samples.csv" --csv "$out/summary.csv" --md "$out/summary.md" ;;
    bench-extra)
      # 长方、非对齐、小矩阵与 split-K：输出小而 K 大时并行度不足。
      ./build/sgemm_bench --out "$out/samples_rect.csv" --meta "$out/meta_rect.json" \
        --shapes 256x2048x1024,2048x256x1024,1023x1025x1021,2047x2049x2045
      ./build/sgemm_bench --out "$out/samples_small.csv" --meta "$out/meta_small.json" \
        --variants k00,k05,k09,k10,k10_split2,k10_split4,k10_split8 \
        --shapes 64x128x64,64x128x1024,64x128x4096,128x128x1024,128x128x8192,256x256x4096,512x512x4096 ;;
    tune) bash scripts/tune_in_container.sh "$out" ;;
  esac
  gpu_state after
}
# 三种检查都跑完再汇总，一种失败不影响其余。小尺寸同时覆盖 Fast 与 Edge。
sanitize() {
  local tool rc=0 shapes=128,130x100x34
  [[ $1 == k12 ]] && shapes=128,256x128x64,64x128x16  # K12 只有 Fast；K=16 是单块边界情况
  for tool in memcheck racecheck synccheck; do
    if compute-sanitizer --tool $tool --error-exitcode 4 ./build/sgemm_test --variants "$1" --shapes $shapes \
        2>&1 | tee "$out/$tool-$1.log"; then
      echo "$tool,$1,PASS" >> "$out/sanitizer.csv"
    else
      echo "$tool,$1,FAIL" >> "$out/sanitizer.csv"; rc=1
    fi
  done
  cat "$out/sanitizer.csv"
  return $rc
}
# 只记录型号级状态，不含 UUID。
gpu_state() {
  nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
    --format=csv > "$out/gpu_$1.csv" 2>/dev/null || true
}

( run ) >&2
rc=$?
echo "阶段 $stage 返回 $rc" >&2
tar -cf - -C "$out" .
exit $rc
