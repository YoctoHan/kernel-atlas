// K10 warp 分块：线程块和线程之间多一层。每个 warp 负责输出块里连续的 WM x WN，
// 再切成 ITM x ITN 个子块依次计算，让一个 warp 反复使用自己读进寄存器的 a、b。
// 改写自 siboehm/SGEMM_CUDA src/kernels/10_kernel_warptiling.cuh（MIT，Copyright (c) 2023 Simon Boehm，全文见 LICENSE.SGEMM_CUDA）。
// swizzle 与 split-K 两个变体是本项目新增，复用同一个 warp_tile_body。
#pragma once
#include "../common.cuh"

template <int BM_, int BN_, int BK_, int WM_, int WN_, int ITN_, int TM_, int TN_, int THREADS_>
struct WarpTile {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_, ITN = ITN_, TM = TM_,
                       TN = TN_, THREADS = THREADS_;
  static_assert(THREADS % kWarpSize == 0, "线程数必须是 32 的倍数");
  static_assert(BM % WM == 0 && BN % WN == 0, "warp 块必须整除线程块输出块");
  static_assert(BM / WM * (BN / WN) == THREADS / kWarpSize, "warp 数必须恰好铺满线程块");
  static_assert(WM * WN % (kWarpSize * TM * TN * ITN) == 0, "线程块必须铺满 warp 子块");
  static constexpr int ITM = WM * WN / (kWarpSize * TM * TN * ITN);
  static_assert(ITM > 0 && WM % ITM == 0 && WN % ITN == 0, "子块数必须整除 warp 块");
  static constexpr int SM = WM / ITM, SN = WN / ITN;  // warp 子块
  static_assert(SN % TN == 0 && SM % TM == 0 && SM / TM * (SN / TN) == kWarpSize,
                "32 个 lane 必须恰好铺满子块");
  static_assert(TN % 4 == 0 && BK % 4 == 0 && BN % 4 == 0, "float4 要求 4 的倍数");
};

// 用 LOADERS 个线程把一块 A、B 搬进共享内存，tid 是搬运线程的编号。
template <class T, Path P, int LOADERS>
__device__ __forceinline__ void load_tile(const float *A, const float *B, int M, int N, int K,
                                          int row0, int col0, int k0, int tid, float *As,
                                          float *Bs) {
  constexpr int stepA = LOADERS * 4 / T::BK, stepB = LOADERS * 4 / T::BN;
  static_assert(LOADERS * 4 % T::BK == 0 && LOADERS * 4 % T::BN == 0, "每轮搬运必须是整行");
  static_assert(T::BM % stepA == 0 && T::BK % stepB == 0, "搬运轮数必须是整数");
  const int rowA = tid / (T::BK / 4), colA = tid % (T::BK / 4) * 4;
  const int rowB = tid / (T::BN / 4), colB = tid % (T::BN / 4) * 4;
  for (int r = rowA; r < T::BM; r += stepA) {
    const float4 v = load4<P>(A, row0 + r, k0 + colA, M, K);
    As[(colA + 0) * T::BM + r] = v.x;
    As[(colA + 1) * T::BM + r] = v.y;
    As[(colA + 2) * T::BM + r] = v.z;
    As[(colA + 3) * T::BM + r] = v.w;
  }
  for (int r = rowB; r < T::BK; r += stepB)
    *reinterpret_cast<float4 *>(&Bs[r * T::BN + colB]) = load4<P>(B, k0 + r, col0 + colB, K, N);
}

// 线程在 warp 块中的位置。warp 编号取 threadIdx.x/32，lane 取 threadIdx.x%32；
// 这个对应关系由 sgemm_test 里的 read_warp_ids 直接读 %warpid、%laneid 核对。
template <class T> struct WarpPos {
  int warpRow, warpCol, tr, tc;
  __device__ __forceinline__ explicit WarpPos(int tid) {
    const int warp = tid / kWarpSize, lane = tid % kWarpSize;
    warpRow = warp / (T::BN / T::WN) * T::WM;
    warpCol = warp % (T::BN / T::WN) * T::WN;
    tr = lane / (T::SN / T::TN);
    tc = lane % (T::SN / T::TN);
  }
};

template <class T>
__device__ __forceinline__ void compute_tile(const float *As, const float *Bs,
                                             const WarpPos<T> &w, float *a, float *b, float *acc) {
  for (int k = 0; k < T::BK; ++k) {
    // 先把整个 warp 块这一步需要的 a、b 读进寄存器，再做全部乘加。
    for (int im = 0; im < T::ITM; ++im)
      for (int i = 0; i < T::TM; ++i)
        a[im * T::TM + i] = As[k * T::BM + w.warpRow + im * T::SM + w.tr * T::TM + i];
    for (int in = 0; in < T::ITN; ++in)
      for (int j = 0; j < T::TN; ++j)
        b[in * T::TN + j] = Bs[k * T::BN + w.warpCol + in * T::SN + w.tc * T::TN + j];
    for (int im = 0; im < T::ITM; ++im)
      for (int in = 0; in < T::ITN; ++in)
        for (int i = 0; i < T::TM; ++i)
          for (int j = 0; j < T::TN; ++j)
            acc[(im * T::TM + i) * (T::ITN * T::TN) + in * T::TN + j] +=
                a[im * T::TM + i] * b[in * T::TN + j];
  }
}

template <class T, Path P>
__device__ __forceinline__ void store_tile(float *C, int M, int N, int row0, int col0, float alpha,
                                           float beta, const WarpPos<T> &w, const float *acc) {
  for (int im = 0; im < T::ITM; ++im)
    for (int in = 0; in < T::ITN; ++in)
      for (int i = 0; i < T::TM; ++i)
        for (int j = 0; j < T::TN; j += 4)
          update4<P>(C, row0 + w.warpRow + im * T::SM + w.tr * T::TM + i,
                     col0 + w.warpCol + in * T::SN + w.tc * T::TN + j, M, N, alpha, beta,
                     &acc[(im * T::TM + i) * (T::ITN * T::TN) + in * T::TN + j]);
}

// 计算 C 的第 (tileRow, tileCol) 块，只累加 k 属于 [kBegin, kEnd) 的部分。
template <class T, Path P>
__device__ __forceinline__ void warp_tile_body(int M, int N, int K, float alpha, const float *A,
                                               const float *B, float beta, float *C, int tileRow,
                                               int tileCol, int kBegin, int kEnd) {
  __shared__ float As[T::BM * T::BK];
  __shared__ __align__(16) float Bs[T::BK * T::BN];
  const int row0 = tileRow * T::BM, col0 = tileCol * T::BN;
  const WarpPos<T> w(threadIdx.x);
  float acc[T::ITM * T::TM * T::ITN * T::TN] = {};
  float a[T::ITM * T::TM], b[T::ITN * T::TN];
  for (int k0 = kBegin; k0 < kEnd; k0 += T::BK) {
    load_tile<T, P, T::THREADS>(A, B, M, N, K, row0, col0, k0, threadIdx.x, As, Bs);
    __syncthreads();
    compute_tile<T>(As, Bs, w, a, b, acc);
    __syncthreads();
  }
  store_tile<T, P>(C, M, N, row0, col0, alpha, beta, w, acc);
}

template <class T, Path P>
__global__ void __launch_bounds__(T::THREADS)
    k10_warptile(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
                 float *C) {
  warp_tile_body<T, P>(M, N, K, alpha, A, B, beta, C, blockIdx.y, blockIdx.x, 0, K);
}

// ---- 以下为本项目新增 ----

// swizzle：只改线程块编号到输出块的映射。输出按 SW 列一条带切开，带内先走完一行再换行，
// 让编号相近的线程块同时共享 A 的行和 B 的列。CUDA 不保证线程块的调度顺序，
// 所以这只是有机会提高 L2 命中率，效果必须看实测。SW 不小于列数时退化为普通行序。
struct TileCoord { int row, col; };
__host__ __device__ inline TileCoord swizzle_tile(int id, int rows, int cols, int sw) {
  const int strip = id / (rows * sw);        // 前面的条带都是满宽
  const int inStrip = id - strip * rows * sw;
  const int left = cols - strip * sw;        // 最后一条可能更窄
  const int width = left < sw ? left : sw;
  return {inStrip / width, strip * sw + inStrip % width};
}

template <class T, Path P>
__global__ void __launch_bounds__(T::THREADS)
    k10_swizzle(int M, int N, int K, float alpha, const float *A, const float *B, float beta,
                float *C, int sw) {
  const TileCoord t = swizzle_tile(blockIdx.x, ceil_div(M, T::BM), ceil_div(N, T::BN), sw);
  warp_tile_body<T, P>(M, N, K, alpha, A, B, beta, C, t.row, t.col, 0, K);
}

// split-K：把 K 切成若干段，每段由独立的线程块算出部分和写入 workspace[z][M][N]，
// 再由 k10_reduce 求和。输出小而 K 大时能提供更多并行度，代价是额外的显存读写。
template <class T, Path P>
__global__ void __launch_bounds__(T::THREADS)
    k10_splitk(int M, int N, int K, const float *A, const float *B, float *workspace,
               int tilesPerSplit) {
  const int kBegin = blockIdx.z * tilesPerSplit * T::BK;
  const int kEnd = kBegin + tilesPerSplit * T::BK < K ? kBegin + tilesPerSplit * T::BK : K;
  warp_tile_body<T, P>(M, N, K, 1.0f, A, B, 0.0f, workspace + blockIdx.z * M * N, blockIdx.y,
                       blockIdx.x, kBegin, kEnd);
}

template <int THREADS>
__global__ void k10_reduce(int count, int splits, const float *workspace, float alpha, float beta,
                           float *C) {
  const int i = blockIdx.x * THREADS + threadIdx.x;
  if (i >= count) return;
  float acc = 0.0f;
  for (int z = 0; z < splits; ++z) acc += workspace[z * count + i];
  update1<Path::Fast>(C, 0, i, 1, count, alpha, beta, acc);
}
