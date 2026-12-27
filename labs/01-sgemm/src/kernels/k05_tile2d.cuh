// K5 二维寄存器分块：每个线程算 TM x TN 个结果，每步读 TM+TN 个数，做 TM*TN 次乘加。
// 改写自 siboehm/SGEMM_CUDA src/kernels/5_kernel_2D_blocktiling.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

template <int BM, int BN, int BK, int TM, int TN, Path P>
__global__ void __launch_bounds__(BM *BN / (TM * TN))
    k05_tile2d(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
               float *C) {
  constexpr int kThreads = BM * BN / (TM * TN);
  static_assert(kThreads % BK == 0 && kThreads % BN == 0, "每轮搬运必须是整行");
  static_assert(BM % (kThreads / BK) == 0 && BK % (kThreads / BN) == 0, "搬运轮数必须是整数");
  __shared__ float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  const int tr = threadIdx.x / (BN / TN);
  const int tc = threadIdx.x % (BN / TN);

  const int loadRowA = threadIdx.x / BK, loadColA = threadIdx.x % BK;
  const int loadRowB = threadIdx.x / BN, loadColB = threadIdx.x % BN;
  constexpr int stepA = kThreads / BK;  // 一轮能搬的行数
  constexpr int stepB = kThreads / BN;

  float acc[TM * TN] = {};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    // 线程比 K4 少，所以每个线程要分几轮搬完。
    for (int r = loadRowA; r < BM; r += stepA)
      As[r * BK + loadColA] = load1<P>(A, row0 + r, k0 + loadColA, M, K);
    for (int r = loadRowB; r < BK; r += stepB)
      Bs[r * BN + loadColB] = load1<P>(B, k0 + r, col0 + loadColB, K, N);
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) a[i] = As[(tr * TM + i) * BK + k];
      for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tc * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j)
      update1<P>(C, row0 + tr * TM + i, col0 + tc * TN + j, M, N, alpha, beta, acc[i * TN + j]);
}
