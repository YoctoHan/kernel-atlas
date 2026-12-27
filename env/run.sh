#!/usr/bin/env bash
# 用法：git archive HEAD | bash env/run.sh 1 '在容器中执行的命令'
# stdin 仅用于传入已审阅的源码 tar 包。stdout 留给实验输出，环境摘要写至 stderr。
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(0|[1-9][0-9]*)$ || -z $2 || -t 0 ]]; then
  echo "用法: git archive HEAD | bash env/run.sh <物理卡号> '<命令>'" >&2
  exit 2
fi
gpu=$1
image=vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331
{
  docker image inspect "$image" --format 'Image ID={{.Id}}'
  nvidia-smi -i "$gpu" --query-gpu=name,driver_version,memory.total --format=csv
  pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  if [[ -n $pids || ! $stats =~ ^([0-9]+),[[:space:]]*0$ ]] || (( BASH_REMATCH[1] > 128 )); then
    echo 'GPU 忙碌或状态未知，跳过测试。' >&2
    exit 3
  fi
} >&2
exec docker run --rm --pull never -i --network none --gpus "device=$gpu" \
  -e NVIDIA_VISIBLE_DEVICES="$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e NVIDIA_TF32_OVERRIDE=0 --entrypoint /bin/bash -w /tmp/cuda-lab "$image" -euc '
    tar --no-same-owner -xf -
    exec /bin/bash -euo pipefail -c "$1"
  ' cuda-lab "$2"
