// 调参候选的工厂。只实例化 Fast 路径，节省编译时间。
#pragma once
#include "../kernels/k09_tuned.cuh"
#include "../kernels/k10_warptile.cuh"
#include "../variant.hpp"

template <int BM, int BN, int BK, int TM, int TN> Variant k09Candidate(const char *id) {
  return tiled(id, "K9 候选", joinParams({"BM", "BN", "BK", "TM", "TN"}, BM, BN, BK, TM, TN), BM, BN, BK, kK9Threads,
               k09_tuned<BM, BN, BK, TM, TN, Path::Fast>, nullptr);
}
template <int BM, int BN, int BK, int WM, int WN, int ITN, int TM, int TN, int THREADS>
Variant k10Candidate(const char *id) {
  using T = WarpTile<BM, BN, BK, WM, WN, ITN, TM, TN, THREADS>;
  return tiled(id, "K10 候选",
               joinParams({"BM", "BN", "BK", "WM", "WN", "ITN", "TM", "TN", "threads"}, BM, BN, BK, WM, WN, ITN, TM, TN, THREADS),
               BM, BN, BK, THREADS, k10_warptile<T, Path::Fast>, nullptr);
}
