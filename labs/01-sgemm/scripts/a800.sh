#!/usr/bin/env bash
# 在 GPU 容器里执行一个阶段。日志走 stderr，结果打成 tar 从 stdout 送回宿主机。
# 用法: bash labs/01-sgemm/scripts/a800.sh <build|test|test-full|sanitize|tune|bench|bench-extra>
# 失败时仍会送回已有结果，但返回非零状态。
set -uo pipefail
stage=${1:?缺少阶段名}
cd -- "$(dirname -- "$0")/.."
export NVIDIA_TF32_OVERRIDE=0
export CUDALAB_IMAGE_DIGEST=${CUDALAB_IMAGE_DIGEST:-vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331}
out=$PWD/out
mkdir -p "$out"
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
    test) ./build/sgemm_test --suite quick --csv "$out/correctness_quick.csv" ;;
    test-full) ./build/sgemm_test --suite full --csv "$out/correctness_full.csv" ;;
    sanitize)
      # 小尺寸覆盖两条路径；racecheck 检查共享内存数据竞争。
      for tool in memcheck racecheck; do
        compute-sanitizer --tool $tool --error-exitcode 4 \
          ./build/sgemm_test --shapes 128,130x100x34 2>&1 | tee "$out/$tool.log"
      done ;;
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
    *) echo "未知阶段 $stage"; return 2 ;;
  esac
  gpu_state after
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
