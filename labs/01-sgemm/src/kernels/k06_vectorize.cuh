// K6 转置与 float4：把上游的一步拆成三个开关，便于单独消融。
//   TRANSPOSE_A  As 按 [k][row] 存放，读 TM 个相邻行变成连续地址
//   VEC_LOAD     全局内存到共享内存每次搬 float4
//   VEC_STORE    写回 C 每次写 float4
// 三个开关全关等价于 K5，全开对应上游的 K6。
// 改写自 siboehm/SGEMM_CUDA src/kernels/6_kernel_vectorize.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

template <int BM, int BN, int BK, int TM, int TN, bool TRANSPOSE_A, bool VEC_LOAD, bool VEC_STORE,
          Path P>
__global__ void __launch_bounds__(BM *BN / (TM * TN))
    k06_vectorize(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
                  float *C) {
  constexpr int kThreads = BM * BN / (TM * TN);
  constexpr int W = VEC_LOAD ? 4 : 1;  // 每个线程每次搬几个 float
  constexpr int stepA = kThreads * W / BK;
  constexpr int stepB = kThreads * W / BN;
  static_assert(kThreads * W % BK == 0 && kThreads * W % BN == 0, "每轮搬运必须是整行");
  static_assert(BM % stepA == 0 && BK % stepB == 0, "搬运轮数必须是整数");
  static_assert(TN % 4 == 0, "TN 必须是 4 的倍数才能用 float4 写 C");
  __shared__ float As[BM * BK];
  // float4 写入要求 16 字节对齐。
  __shared__ __align__(16) float Bs[BK * BN];

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  const int tr = threadIdx.x / (BN / TN);
  const int tc = threadIdx.x % (BN / TN);
  const int loadRowA = threadIdx.x / (BK / W), loadColA = threadIdx.x % (BK / W) * W;
  const int loadRowB = threadIdx.x / (BN / W), loadColB = threadIdx.x % (BN / W) * W;

  float acc[TM * TN] = {};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int r = loadRowA; r < BM; r += stepA) {
      if constexpr (VEC_LOAD) {
        const float4 v = load4<P>(A, row0 + r, k0 + loadColA, M, K);
        const float e[4] = {v.x, v.y, v.z, v.w};
        for (int i = 0; i < 4; ++i)
          As[TRANSPOSE_A ? (loadColA + i) * BM + r : r * BK + loadColA + i] = e[i];
      } else {
        As[TRANSPOSE_A ? loadColA * BM + r : r * BK + loadColA] =
            load1<P>(A, row0 + r, k0 + loadColA, M, K);
      }
    }
    for (int r = loadRowB; r < BK; r += stepB) {
      if constexpr (VEC_LOAD)
        *reinterpret_cast<float4 *>(&Bs[r * BN + loadColB]) =
            load4<P>(B, k0 + r, col0 + loadColB, K, N);
      else
        Bs[r * BN + loadColB] = load1<P>(B, k0 + r, col0 + loadColB, K, N);
    }
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i)
        a[i] = As[TRANSPOSE_A ? k * BM + tr * TM + i : (tr * TM + i) * BK + k];
      for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tc * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i) {
    const int r = row0 + tr * TM + i, c = col0 + tc * TN;
    if constexpr (VEC_STORE) {
      for (int j = 0; j < TN; j += 4)
        update4<P>(C, r, c + j, M, N, alpha, beta, &acc[i * TN + j]);
    } else {
      for (int j = 0; j < TN; ++j)
        update1<P>(C, r, c + j, M, N, alpha, beta, acc[i * TN + j]);
    }
  }
}
