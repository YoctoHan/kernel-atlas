#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gpu=${1:?用法: bash smoke.sh <物理 GPU 序号>}
[[ $gpu =~ ^[0-9]+$ ]] || exit 2
image=vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331
docker image inspect "$image" --format 'Image ID={{.Id}}'
nvidia-smi -i "$gpu" --query-gpu=name,driver_version,memory.total --format=csv
pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
if [[ -n $pids || ! $stats =~ ^([0-9]+),[[:space:]]*0$ ]] || (( BASH_REMATCH[1] > 128 )); then
  echo 'GPU 忙碌或状态未知，跳过测试。' >&2
  exit 3
fi
docker run --rm --pull never -i --network none --gpus "device=$gpu" \
  -e NVIDIA_VISIBLE_DEVICES="$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e NVIDIA_TF32_OVERRIDE=0 --entrypoint /bin/bash -w /tmp "$image" -euc '
    cat > smoke.cu
    nvcc --version | tail -2
    cmake --version | head -1
    ncu --version | tail -1
    compute-sanitizer --version | tail -1
    nvcc -std=c++17 -O3 -arch=sm_80 smoke.cu -lcublas -o smoke
    ./smoke
    compute-sanitizer --tool memcheck --error-exitcode 4 ./smoke
  ' < smoke.cu
