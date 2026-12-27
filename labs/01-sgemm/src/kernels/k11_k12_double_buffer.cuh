// K11、K12 双缓冲（扩展内容，不属于首卷主线）。
//   K11 一半线程搬下一块，另一半先计算，随后交换；所有线程最终都算完每一块。
//   K12 用 cuda::memcpy_async 异步搬运，前后两块缓冲各配一个 barrier。
// 改写自 siboehm/SGEMM_CUDA src/kernels/11_kernel_double_buffering.cuh 与
// 12_kernel_double_buffering.cuh（MIT，Copyright (c) 2023 Simon Boehm）。
#pragma once
#include "k10_warptile.cuh"

template <class T, Path P>
__global__ void __launch_bounds__(T::THREADS)
    k11_double_buffer(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
                      float *C) {
  constexpr int HALF = T::THREADS / 2, SA = T::BM * T::BK, SB = T::BK * T::BN, BK = T::BK;
  __shared__ float As[2 * SA];
  __shared__ __align__(16) float Bs[2 * SB];
  const int row0 = blockIdx.y * T::BM, col0 = blockIdx.x * T::BN;
  const bool second = threadIdx.x >= HALF;
  const int loader = threadIdx.x % HALF;
  const WarpPos<T> w(threadIdx.x);
  float acc[T::ITM * T::TM * T::ITN * T::TN] = {};
  float a[T::ITM * T::TM], b[T::ITN * T::TN];

  if (!second)
    load_tile<T, P, HALF>(A, B, M, N, K, row0, col0, 0, loader, As, Bs);
  __syncthreads();

  for (int k0 = 0; k0 < K; k0 += 2 * BK) {
    const bool has1 = k0 + BK < K, has2 = k0 + 2 * BK < K;
    // 阶段 1：前半算 0 号缓冲，后半搬 1 号缓冲
    if (!second) compute_tile<T>(As, Bs, w, a, b, acc);
    else if (has1)
      load_tile<T, P, HALF>(A, B, M, N, K, row0, col0, k0 + BK, loader, As + SA, Bs + SB);
    __syncthreads();
    // 阶段 2：前半算 1 号，后半补算 0 号
    if (second) compute_tile<T>(As, Bs, w, a, b, acc);
    else if (has1) compute_tile<T>(As + SA, Bs + SB, w, a, b, acc);
    __syncthreads();
    // 阶段 3：前半搬下一轮的 0 号，后半补算 1 号
    if (second) {
      if (has1) compute_tile<T>(As + SA, Bs + SB, w, a, b, acc);
    } else if (has2) {
      load_tile<T, P, HALF>(A, B, M, N, K, row0, col0, k0 + 2 * BK, loader, As, Bs);
    }
    __syncthreads();
  }
  store_tile<T, P>(C, M, N, row0, col0, alpha, beta, w, acc);
}

#ifndef SGEMM_HOSTSIM  // CPU 模拟器不支持 cuda::barrier
#include <cuda/barrier>

template <class T, class Barrier>
__device__ __forceinline__ void load_tile_async(const float *A, const float *B, int N, int K,
                                                int row0, int col0, int k0, int tid, float *As,
                                                float *Bs, Barrier &barrier) {
  constexpr int stepA = T::THREADS * 4 / T::BK, stepB = T::THREADS * 4 / T::BN;
  static_assert(T::THREADS * 4 % T::BK == 0 && T::THREADS * 4 % T::BN == 0, "每轮搬运必须是整行");
  static_assert(T::BM % stepA == 0 && T::BK % stepB == 0, "搬运轮数必须是整数");
  const int rowA = tid / (T::BK / 4), colA = tid % (T::BK / 4) * 4;
  const int rowB = tid / (T::BN / 4), colB = tid % (T::BN / 4) * 4;
  for (int r = rowA; r < T::BM; r += stepA)
    for (int i = 0; i < 4; ++i)
      cuda::memcpy_async(&As[(colA + i) * T::BM + r], &A[(row0 + r) * K + k0 + colA + i],
                         cuda::aligned_size_t<alignof(float)>(sizeof(float)), barrier);
  for (int r = rowB; r < T::BK; r += stepB)
    cuda::memcpy_async(&Bs[r * T::BN + colB], &B[(k0 + r) * N + col0 + colB],
                       cuda::aligned_size_t<alignof(float4)>(sizeof(float4)), barrier);
}

// 只有 Fast 路径：memcpy_async 不能逐元素做边界判断，非整除尺寸会被显式拒绝。
template <class T>
__global__ void __launch_bounds__(T::THREADS)
    k12_double_buffer_async(int M, int N, int K, float alpha, const float *A, const float *B,
                            float beta, float *C) {
  using Barrier = cuda::barrier<cuda::thread_scope_block>;
  constexpr int SA = T::BM * T::BK, SB = T::BK * T::BN, BK = T::BK;
  __shared__ __align__(alignof(Barrier)) char barrierStorage[2 * sizeof(Barrier)];
  Barrier *barriers = reinterpret_cast<Barrier *>(barrierStorage);
  __shared__ float As[2 * SA];
  __shared__ __align__(16) float Bs[2 * SB];
  if (threadIdx.x == 0) {
    new (&barriers[0]) Barrier(T::THREADS);
    new (&barriers[1]) Barrier(T::THREADS);
  }
  __syncthreads();

  const int row0 = blockIdx.y * T::BM, col0 = blockIdx.x * T::BN;
  const WarpPos<T> w(threadIdx.x);
  float acc[T::ITM * T::TM * T::ITN * T::TN] = {};
  float a[T::ITM * T::TM], b[T::ITN * T::TN];

  load_tile_async<T>(A, B, N, K, row0, col0, 0, threadIdx.x, As, Bs, barriers[0]);
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += BK, cur ^= 1) {
    const int next = cur ^ 1;
    if (k0 + BK < K)
      load_tile_async<T>(A, B, N, K, row0, col0, k0 + BK, threadIdx.x, As + next * SA,
                         Bs + next * SB, barriers[next]);
    barriers[cur].arrive_and_wait();  // 等当前缓冲的异步搬运完成
    compute_tile<T>(As + cur * SA, Bs + cur * SB, w, a, b, acc);
    __syncthreads();  // 所有线程读完当前缓冲，下一轮才能覆盖
  }
  store_tile<T, Path::Fast>(C, M, N, row0, col0, alpha, beta, w, acc);
}
#endif
