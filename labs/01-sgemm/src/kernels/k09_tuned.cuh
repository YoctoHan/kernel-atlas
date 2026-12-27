// K9 可调参内核：线程数固定 256，BM、BN、BK、TM、TN 由调参选择。
// 一个线程块按 (16*TM) x (16*TN) 的子块循环，所以 BM、BN 不再被线程数绑死。
// 改写自 siboehm/SGEMM_CUDA src/kernels/9_kernel_autotuned.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

constexpr int kK9Threads = 256;

template <int BM, int BN, int BK, int TM, int TN, Path P>
__global__ void __launch_bounds__(kK9Threads)
    k09_tuned(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
              float *C) {
  constexpr int SM = 16 * TM, SN = 16 * TN;          // 一轮覆盖的子块
  constexpr int ITM = BM / SM, ITN = BN / SN;        // 子块个数
  constexpr int stepA = kK9Threads * 4 / BK;
  constexpr int stepB = kK9Threads * 4 / BN;
  static_assert(BM % SM == 0 && BN % SN == 0, "BM、BN 必须是 16*TM、16*TN 的倍数");
  static_assert(kK9Threads * 4 % BK == 0 && kK9Threads * 4 % BN == 0, "每轮搬运必须是整行");
  static_assert(BM % stepA == 0 && BK % stepB == 0, "搬运轮数必须是整数");
  static_assert(TN % 4 == 0 && BK % 4 == 0, "float4 要求 4 的倍数");
  __shared__ float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  const int tr = threadIdx.x / 16;
  const int tc = threadIdx.x % 16;
  const int loadRowA = threadIdx.x / (BK / 4), loadColA = threadIdx.x % (BK / 4) * 4;
  const int loadRowB = threadIdx.x / (BN / 4), loadColB = threadIdx.x % (BN / 4) * 4;

  float acc[ITM * TM * ITN * TN] = {};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int r = loadRowA; r < BM; r += stepA) {
      const float4 v = load4<P>(A, row0 + r, k0 + loadColA, M, K);
      As[(loadColA + 0) * BM + r] = v.x;
      As[(loadColA + 1) * BM + r] = v.y;
      As[(loadColA + 2) * BM + r] = v.z;
      As[(loadColA + 3) * BM + r] = v.w;
    }
    for (int r = loadRowB; r < BK; r += stepB)
      *reinterpret_cast<float4 *>(&Bs[r * BN + loadColB]) =
          load4<P>(B, k0 + r, col0 + loadColB, K, N);
    __syncthreads();

    for (int im = 0; im < ITM; ++im)
      for (int in = 0; in < ITN; ++in)
        for (int k = 0; k < BK; ++k) {
          for (int i = 0; i < TM; ++i) a[i] = As[k * BM + im * SM + tr * TM + i];
          for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + in * SN + tc * TN + j];
          for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j)
              acc[(im * TM + i) * (ITN * TN) + in * TN + j] += a[i] * b[j];
        }
    __syncthreads();
  }
  for (int im = 0; im < ITM; ++im)
    for (int in = 0; in < ITN; ++in)
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; j += 4)
          update4<P>(C, row0 + im * SM + tr * TM + i, col0 + in * SN + tc * TN + j, M, N, alpha,
                     beta, &acc[(im * TM + i) * (ITN * TN) + in * TN + j]);
}
