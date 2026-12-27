// 所有内核共用的最小工具：路径标记、带边界策略的读写、启动封装。
// 与上游的主要差别见仓库根目录 THIRD_PARTY_NOTICES.md。
#pragma once
#include <cuda_runtime.h>

using uint = unsigned int;

// Fast：尺寸必须是分块的整数倍，读写不做越界判断，可用 float4。
// Edge：同一算法加逐元素边界判断，越界读当 0、越界写丢弃，适用于任意尺寸。
// 两条路径不会静默切换，实际走了哪条会写进测试输出和 CSV 的 path 列。
enum class Path { Fast, Edge };

constexpr int kWarpSize = 32;
__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// 读 p[row][col]，行主序，ld 为行跨度。
template <Path P>
__device__ __forceinline__ float load1(const float *p, int row, int col, int rows, int cols) {
  if constexpr (P == Path::Edge)
    if (row >= rows || col >= cols) return 0.0f;
  return p[row * cols + col];
}

// 读同一行连续 4 个 float。Fast 要求首地址 16 字节对齐（列数与 col 均为 4 的倍数）。
template <Path P>
__device__ __forceinline__ float4 load4(const float *p, int row, int col, int rows, int cols) {
  if constexpr (P == Path::Fast) {
    return *reinterpret_cast<const float4 *>(p + row * cols + col);
  } else {
    float4 v;
    v.x = load1<P>(p, row, col + 0, rows, cols);
    v.y = load1<P>(p, row, col + 1, rows, cols);
    v.z = load1<P>(p, row, col + 2, rows, cols);
    v.w = load1<P>(p, row, col + 3, rows, cols);
    return v;
  }
}

// C = alpha*x + beta*C。按 BLAS 约定，beta 为 0 时不读旧的 C，旧值是 NaN 也不会传播。
template <Path P>
__device__ __forceinline__ void update1(float *c, int row, int col, int rows, int cols,
                                        float alpha, float beta, float x) {
  if constexpr (P == Path::Edge)
    if (row >= rows || col >= cols) return;
  float *dst = c + row * cols + col;
  *dst = beta == 0.0f ? alpha * x : alpha * x + beta * *dst;
}

template <Path P>
__device__ __forceinline__ void update4(float *c, int row, int col, int rows, int cols,
                                        float alpha, float beta, const float *x) {
  if constexpr (P == Path::Fast) {
    float4 *dst = reinterpret_cast<float4 *>(c + row * cols + col);
    float4 v;
    if (beta == 0.0f) {
      v.x = alpha * x[0]; v.y = alpha * x[1]; v.z = alpha * x[2]; v.w = alpha * x[3];
    } else {
      v = *dst;
      v.x = alpha * x[0] + beta * v.x;
      v.y = alpha * x[1] + beta * v.y;
      v.z = alpha * x[2] + beta * v.z;
      v.w = alpha * x[3] + beta * v.w;
    }
    *dst = v;
  } else {
    for (int i = 0; i < 4; ++i) update1<P>(c, row, col + i, rows, cols, alpha, beta, x[i]);
  }
}

// kernel<<<grid, block>>>(args...) 的薄封装，集中传入 stream。
// CPU 模拟器（tests/hostsim）只替换这一处启动语法，内核源码完全相同。
#ifndef SGEMM_HOSTSIM
template <class... P, class... Args>
void launch(void (*kernel)(P...), dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  kernel<<<grid, block, 0, stream>>>(args...);
}
#endif
