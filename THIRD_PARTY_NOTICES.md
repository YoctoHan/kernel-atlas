# 第三方代码声明

## siboehm/SGEMM_CUDA

- 来源：https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d
- 作者：Simon Boehm，MIT 许可，全文见本节末尾，并随代码保留在 `labs/01-sgemm/src/kernels/LICENSE.SGEMM_CUDA`
- 使用范围：`labs/01-sgemm/src/kernels/` 中 K1 到 K12 的算法结构，逐文件的上游路径写在各文件头部

本项目对内核的修改：

| 位置 | 上游 | 本项目 |
|---|---|---|
| 尺寸边界 | K3 及之后没有边界判断，非整除尺寸会越界 | 拆成 Fast 与 Edge 两条路径，Fast 遇到非整除尺寸会显式拒绝 |
| β=0 | 仍读取 C，旧值为 NaN 时会传播 | 按 BLAS 约定不读取旧的 C |
| K5 到 K8 | M 或 N 小于 128 时改用 64×64 分块 | 固定 128×128，小尺寸走 Edge 路径 |
| K6 | 转置、float4 读、float4 写同时引入 | 拆成三个编译期开关，可单独消融 |
| K7 | 布局常数按 BN=128、TN=8 写死 | 改成由 BN、TN 推导 |
| K3 | 设置共享内存划分偏好 | 不设置，减少混杂因素 |
| K10 | 单一内核 | 抽出公共主体，供新增的 swizzle 与 split-K 变体复用 |
| K12 | `cuda::barrier` 与 `cuda::memcpy_async` | 直接使用 `cp.async` 分组等待加 `__syncthreads()` |

swizzle、split-K、测试、评测、CPU 模拟器和调参工具由本项目编写，不来自上游。

```text
MIT License

Copyright (c) 2023 Simon Boehm

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
