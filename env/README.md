# 让同一套环境运行不同实验

先在有 Docker 与 NVIDIA Container Toolkit 的 Linux 主机上，按[环境自检](smoke/README.md)确认镜像可用。只选择有权使用的空闲卡。以下命令都在仓库根目录执行，示例使用物理卡 1。容器内仅可见逻辑卡 0。

## 第一遍跑什么

```bash
bash env/smoke/smoke.sh 1
```

当你看到两次 35/35 和一次零错误报告，就可以继续验证自己的代码了。这个小例子会特意算到线程块边缘，便于排查边界判断、行列顺序和非零 β 引起的问题。

## 把自己的实验放进去

`run.sh` 从标准输入接收源码 tar 包，在固定镜像内解包并执行第二个参数中的命令。下面先只送入已提交的示例源文件。换实验时改源码路径和编译、运行命令即可。

```bash
set -o pipefail
git archive HEAD env/smoke/smoke.cu | bash env/run.sh 1 '
  nvcc -std=c++17 -O3 -arch=sm_80 env/smoke/smoke.cu -lcublas -o demo
  ./demo
'
```

- 用 `git rev-parse HEAD` 记录源代码版本。`git archive` 只传指定提交里的文件，不带未提交改动、Git 历史或本机设置。请自行检查输入的代码和命令。
- 容器断网，不挂载宿主目录，运行结束自动移除。编译和执行放在同一条命令中。Shell 使用 `set -euo pipefail`，任一步骤失败都会返回非零状态。
- 环境摘要写到标准错误。要带回数据，在容器命令中把编译日志重定向到标准错误，最后用 `cat` 输出 CSV，或用 `tar -cf - 结果目录` 打包。宿主机用 `>` 把标准输出存成对应文件，检查返回值后再使用。
- 检查发现计算进程、超过 128 MiB 显存占用、非零利用率或无法判定空闲时，脚本不启动容器。这次检查不能锁定 GPU，正式测速还要核对运行期间的干扰。
- 启动时设置 `NVIDIA_TF32_OVERRIDE=0`。这是首卷的 FP32 比较条件。学习其他精度时需要单独设计基线。不要为读取性能计数器提高容器权限。

## 性能计数器单独检查

在同一张 A800 上，2026-12-27 用默认容器权限执行下列测试，矩阵结果正确，但 Nsight Compute 报告 [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)，没有采集到计数器。这里的 device 0 是容器内的编号。CUDA Events 的运行时间和用它计算的吞吐仍可独立测量。不能用时间差直接推断 bank conflict 数量、缓存命中率或实际占用率。

```bash
git archive HEAD env/smoke/smoke.cu | bash env/run.sh 1 '
  nvcc -std=c++17 -O3 -arch=sm_80 env/smoke/smoke.cu -lcublas -o demo
  ncu --metrics sm__cycles_elapsed.avg --kernel-name regex:matmul --launch-count 1 ./demo
'
```
