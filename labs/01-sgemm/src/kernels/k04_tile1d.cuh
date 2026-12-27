// K4 一维寄存器分块：每个线程沿 M 方向算 TM 个结果，B 的一个元素读一次用 TM 次。
// 改写自 siboehm/SGEMM_CUDA src/kernels/4_kernel_1D_blocktiling.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

template <int BM, int BN, int BK, int TM, Path P>
__global__ void k04_tile1d(int M, int N, int K, float alpha, const float *A, const float *B,
                           float beta, float *C) {
  static_assert(BM % TM == 0, "BM 必须能被 TM 整除");
  static_assert(BM == BN && BM * BN / TM == BM * BK, "每个线程恰好搬 A、B 各一个元素");
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // blockIdx.x 对应列：编号相邻的线程块共享 A 的同一批行。
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  const int tr = threadIdx.x / BN;  // 第 tr 组，每组负责 TM 行
  const int tc = threadIdx.x % BN;
  const int loadRowA = threadIdx.x / BK, loadColA = threadIdx.x % BK;
  const int loadRowB = threadIdx.x / BN, loadColB = threadIdx.x % BN;

  float acc[TM] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[loadRowA * BK + loadColA] = load1<P>(A, row0 + loadRowA, k0 + loadColA, M, K);
    Bs[loadRowB * BN + loadColB] = load1<P>(B, k0 + loadRowB, col0 + loadColB, K, N);
    __syncthreads();

    for (int k = 0; k < BK; ++k) {  // k 在外层，b 才能留在寄存器里复用
      const float b = Bs[k * BN + tc];
      for (int i = 0; i < TM; ++i) acc[i] += As[(tr * TM + i) * BK + k] * b;
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    update1<P>(C, row0 + tr * TM + i, col0 + tc, M, N, alpha, beta, acc[i]);
}
