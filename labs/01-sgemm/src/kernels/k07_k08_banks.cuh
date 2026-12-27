// K7、K8 改变 Bs 的布局，尝试减少共享内存 bank conflict。其余与 K6 全开相同。
//   K7 LINEARIZE   Bs[(k*TN + j)][tc]，同一 warp 同时读取的地址连续
//   K8 EXTRA_COLS  每行多垫 5 列。上游假设错开行即可减少冲突；
//                  但同一 warp 同一时刻读的是同一行，见 tools/bank_model.py 的推算
// 代价：两种布局都不能再用一条 float4 写入 Bs。是否更快由实测决定。
// 改写自 siboehm/SGEMM_CUDA src/kernels/7_kernel_resolve_bank_conflicts.cuh 与
// 8_kernel_bank_extra_col.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

struct LayoutLinearize {
  template <int BN, int BK, int TN> static constexpr int size = BK * BN;
  template <int BN, int TN> __device__ __forceinline__ static int at(int k, int col) {
    return (k * TN + col % TN) * (BN / TN) + col / TN;
  }
};

struct LayoutExtraCols {
  static constexpr int kExtra = 5;
  template <int BN, int BK, int TN> static constexpr int size = BK * (BN + kExtra);
  template <int BN, int TN> __device__ __forceinline__ static int at(int k, int col) {
    return k * (BN + kExtra) + col;
  }
};

template <class Layout, int BM, int BN, int BK, int TM, int TN, Path P>
__global__ void __launch_bounds__(BM *BN / (TM * TN))
    k07_k08_banks(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
                  float *C) {
  constexpr int kThreads = BM * BN / (TM * TN);
  constexpr int stepA = kThreads * 4 / BK;
  constexpr int stepB = kThreads * 4 / BN;
  static_assert(BM % stepA == 0 && BK % stepB == 0, "搬运轮数必须是整数");
  __shared__ float As[BM * BK];
  __shared__ __align__(16) float Bs[Layout::template size<BN, BK, TN>];

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  const int tr = threadIdx.x / (BN / TN);
  const int tc = threadIdx.x % (BN / TN);
  const int loadRowA = threadIdx.x / (BK / 4), loadColA = threadIdx.x % (BK / 4) * 4;
  const int loadRowB = threadIdx.x / (BN / 4), loadColB = threadIdx.x % (BN / 4) * 4;

  float acc[TM * TN] = {};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int r = loadRowA; r < BM; r += stepA) {
      const float4 v = load4<P>(A, row0 + r, k0 + loadColA, M, K);
      As[(loadColA + 0) * BM + r] = v.x;
      As[(loadColA + 1) * BM + r] = v.y;
      As[(loadColA + 2) * BM + r] = v.z;
      As[(loadColA + 3) * BM + r] = v.w;
    }
    for (int r = loadRowB; r < BK; r += stepB) {
      const float4 v = load4<P>(B, k0 + r, col0 + loadColB, K, N);
      Bs[Layout::template at<BN, TN>(r, loadColB + 0)] = v.x;
      Bs[Layout::template at<BN, TN>(r, loadColB + 1)] = v.y;
      Bs[Layout::template at<BN, TN>(r, loadColB + 2)] = v.z;
      Bs[Layout::template at<BN, TN>(r, loadColB + 3)] = v.w;
    }
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) a[i] = As[k * BM + tr * TM + i];
      for (int j = 0; j < TN; ++j) b[j] = Bs[Layout::template at<BN, TN>(k, tc * TN + j)];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; j += 4)
      update4<P>(C, row0 + tr * TM + i, col0 + tc * TN + j, M, N, alpha, beta, &acc[i * TN + j]);
}
