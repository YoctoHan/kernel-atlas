#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gpu=${1:?用法: bash smoke.sh <物理 GPU 序号>}
tar -cf - smoke.cu | bash ../run.sh "$gpu" '
  nvcc --version | tail -2
  cmake --version | sed -n "1p"
  ncu --version | tail -1
  compute-sanitizer --version | tail -1
  nvcc -std=c++17 -O3 -arch=sm_80 smoke.cu -lcublas -o smoke
  ./smoke
  compute-sanitizer --tool memcheck --error-exitcode 4 ./smoke
'
