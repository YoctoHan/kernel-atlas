#!/usr/bin/env bash
# 在合入环境脚本的主机执行。两个 SHA 分别对应调参与主榜。在 Git 仓库根目录运行。
set -euo pipefail
gpu=${1:?请指定已确认空闲的物理 GPU 序号}
dest=${2:?请指定尚不存在的结果目录}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$dest"
env_sha=f384e5e66a2d29f8a69b8b32534ad574182b19ba
tune_sha=ec7c6f4a8fee057e8b5be80aafc743c0ff7ecf0c
main_sha=2fa80297152faceda453bb72edb4e829d3183da3
git show "$env_sha:env/run.sh" > "$dest/run.sh"
run_stage() {
  git archive "$1" labs/01-sgemm | bash "$dest/run.sh" "$gpu" "$2" > "$dest/$3.tar" 2> "$dest/$3.log"
  mkdir "$dest/$3"
  tar -xf "$dest/$3.tar" -C "$dest/$3"
}
# 调参需要重新编译全部候选，可能得到另一个名次。后续两步都用固定提交的参数。
run_stage "$tune_sha" 'bash labs/01-sgemm/scripts/a800.sh tune' tuning
run_stage "$main_sha" "$(cat <<'CMD'
export CUDALAB_IMAGE_DIGEST=vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331
mkdir -p reports
trap 'tar -cf - -C reports .' EXIT
for step in test test-full sanitize sanitize-k12 build bench bench-extra; do
  mkdir -p "reports/$step"
  bash labs/01-sgemm/scripts/a800.sh "$step" | tar -xf - -C "reports/$step"
done
CMD
)" validated
run_stage "$main_sha" "$(cat <<'CMD'
export CUDALAB_IMAGE_DIGEST=vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331
cd labs/01-sgemm
mkdir -p replay
{
cmake -S . -B build
cmake --build build --target sgemm_test sgemm_bench -j 4
./build/sgemm_test --suite full --variants k12 --csv replay/correctness_k12.csv
./build/sgemm_test --suite full --csv replay/correctness_full.csv
./build/sgemm_bench --out replay/samples.csv --meta replay/meta.json
python3 tools/summarize.py replay/samples.csv --csv replay/summary.csv --md replay/summary.md
} >&2
tar -cf - -C replay .
CMD
)" replay
# 核对各阶段的原始结果，保留本次排名与首卷的差异。
python3 "$here/verify.py" "$dest" > "$dest/核验.md.tmp"
mv "$dest/核验.md.tmp" "$dest/核验.md"
echo "核验通过，报告位于 $dest/核验.md"
