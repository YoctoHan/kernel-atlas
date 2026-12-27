// K1 朴素实现：每个线程算 C 的一个元素。
// 改写自 siboehm/SGEMM_CUDA src/kernels/1_naive.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
#pragma once
#include "../common.cuh"

// 线程块 32x32。threadIdx.x 映射到行，所以同一 warp 的 32 个线程跨 32 行读 A，
// 地址相隔 K 个 float，不能合并；读 B 时则全部命中同一个元素。
__global__ void k01_naive(int M, int N, int K, float alpha, const float *A, const float *B,
                          float beta, float *C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;

  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
  update1<Path::Fast>(C, row, col, M, N, alpha, beta, acc);
}
