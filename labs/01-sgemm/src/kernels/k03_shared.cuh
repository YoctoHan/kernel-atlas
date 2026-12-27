// K3 共享内存分块：把 A、B 的一小块搬进共享内存，块内线程复用。
// 改写自 siboehm/SGEMM_CUDA src/kernels/3_kernel_shared_mem_blocking.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

template <int BLOCK, Path P>
__global__ void k03_shared(int M, int N, int K, float alpha, const float *A, const float *B,
                           float beta, float *C) {
  __shared__ float As[BLOCK * BLOCK];
  __shared__ float Bs[BLOCK * BLOCK];

  const int row0 = blockIdx.x * BLOCK;  // 本线程块负责的输出块左上角
  const int col0 = blockIdx.y * BLOCK;
  const int tr = threadIdx.x / BLOCK;
  const int tc = threadIdx.x % BLOCK;

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += BLOCK) {
    // 每个线程搬 A、B 各一个元素。
    As[tr * BLOCK + tc] = load1<P>(A, row0 + tr, k0 + tc, M, K);
    Bs[tr * BLOCK + tc] = load1<P>(B, k0 + tr, col0 + tc, K, N);
    __syncthreads();  // 全部搬完才能开始读别的线程写入的数据

    for (int k = 0; k < BLOCK; ++k) acc += As[tr * BLOCK + k] * Bs[k * BLOCK + tc];
    __syncthreads();  // 全部读完才能覆盖成下一块
  }
  update1<P>(C, row0 + tr, col0 + tc, M, N, alpha, beta, acc);
}
