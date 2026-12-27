// K2 合并访问：算法不变，只改线程到元素的映射。
// 改写自 siboehm/SGEMM_CUDA src/kernels/2_kernel_global_mem_coalesce.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

// 线程块是一维的 BLOCK*BLOCK。同一 warp 现在沿列方向排开：
// 读 A 时 32 个线程要同一个元素，读 B 时要连续的 32 个 float。
template <int BLOCK>
__global__ void k02_coalesce(int M, int N, int K, float alpha, const float *A, const float *B,
                             float beta, float *C) {
  const int row = blockIdx.x * BLOCK + threadIdx.x / BLOCK;
  const int col = blockIdx.y * BLOCK + threadIdx.x % BLOCK;
  if (row >= M || col >= N) return;

  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
  update1<Path::Fast>(C, row, col, M, N, alpha, beta, acc);
}
