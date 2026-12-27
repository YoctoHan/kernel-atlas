# A800 环境自检

在有 NVIDIA 驱动、NVIDIA Container Toolkit 和 Docker 的 Linux 主机运行。先确认所选物理卡可用。脚本要求显存已用量不超过 128 MiB、GPU 利用率为 0、无计算进程。检查仅反映启动时刻，不代替共享主机预约。

已验证的基础镜像是 vllm/vllm-openai:v0.11.2。只使用其中的 CUDA 工具链，覆盖默认入口，不启动推理服务。首次使用且本地没有指定 digest 时，先单独拉取此镜像。镜像较大，现有环境不需要重新下载。

```bash
docker pull vllm/vllm-openai@sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331
```

在此目录执行自检，下面示例选择宿主机 1 号卡。容器内只看见一张卡，逻辑编号为 0。脚本使用临时容器，不联网，不挂载目录，编译时指定 sm_80。

```bash
bash smoke.sh 1
```

行主序 FP32 的 A、B 分别为 7×3、3×5，C 有非零初值。用 4×4 线程块故意留下不完整边界，用 α=0.5、β=3 检查朴素 CUDA kernel 和 cuBLAS 对原 C 的处理。输入为小整数，结果为半整数，可精确核对全部 35 项。实际测量见 [smoke.log](smoke.log)，最后一行是 Compute Sanitizer 的 memcheck 结果。本测试只验证环境和小例子，未测优化核的性能或 Nsight Compute 性能计数器权限。

在 `env/smoke/` 执行 `sha256sum -c SHA256SUMS` 可校验源码、脚本和自检记录。通用启动方式与后续独立的性能计数器检查见[环境说明](../README.md)。
