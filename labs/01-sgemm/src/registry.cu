// K1 到 K12 的登记表。K0（cuBLAS）由 cublas_ref.hpp 单独处理。
#include "kernels/k01_naive.cuh"
#include "kernels/k02_coalesce.cuh"
#include "kernels/k03_shared.cuh"
#include "kernels/k04_tile1d.cuh"
#include "kernels/k05_tile2d.cuh"
#include "kernels/k06_vectorize.cuh"
#include "kernels/k07_k08_banks.cuh"
#include "kernels/k09_tuned.cuh"
#include "kernels/k10_warptile.cuh"
#include "kernels/k11_k12_double_buffer.cuh"
#include "selected_params.hpp"
#include "variant.hpp"

namespace {
constexpr Path F = Path::Fast, E = Path::Edge;

template <int BM, int BN, int BK, int TM, int TN> Variant k05(const char *id, const char *title) {
  return tiled(id, title, joinParams({"BM", "BN", "BK", "TM", "TN"}, BM, BN, BK, TM, TN), BM, BN,
               BK, BM * BN / (TM * TN), k05_tile2d<BM, BN, BK, TM, TN, F>,
               k05_tile2d<BM, BN, BK, TM, TN, E>);
}
template <bool TR, bool VL, bool VS> Variant k06(const char *id, const char *title) {
  return tiled(id, title, joinParams({"BM", "BN", "BK", "TM", "TN", "transpose", "vecload", "vecstore"},
                                     128, 128, 8, 8, 8, TR, VL, VS),
               128, 128, 8, 256, k06_vectorize<128, 128, 8, 8, 8, TR, VL, VS, F>,
               k06_vectorize<128, 128, 8, 8, 8, TR, VL, VS, E>);
}
template <class L> Variant banks(const char *id, const char *title) {
  return tiled(id, title, joinParams({"BM", "BN", "BK", "TM", "TN"}, 128, 128, 8, 8, 8), 128, 128,
               8, 256, k07_k08_banks<L, 128, 128, 8, 8, 8, F>, k07_k08_banks<L, 128, 128, 8, 8, 8, E>);
}
template <int BM, int BN, int BK, int TM, int TN> Variant k09(const char *id, const char *title) {
  return tiled(id, title, joinParams({"BM", "BN", "BK", "TM", "TN"}, BM, BN, BK, TM, TN), BM, BN,
               BK, kK9Threads, k09_tuned<BM, BN, BK, TM, TN, F>, k09_tuned<BM, BN, BK, TM, TN, E>);
}
template <class T> std::string wtParams() {
  return joinParams({"BM", "BN", "BK", "WM", "WN", "ITM", "ITN", "TM", "TN", "threads"}, T::BM, T::BN,
                    T::BK, T::WM, T::WN, T::ITM, T::ITN, T::TM, T::TN, T::THREADS);
}
template <class T> Variant wt(const char *id, const char *title, StdKernel f, StdKernel e) {
  return tiled(id, title, wtParams<T>(), T::BM, T::BN, T::BK, T::THREADS, f, e);
}
template <class T> Variant swizzled(const std::string &id, int sw) {
  Variant v = wt<T>(id.c_str(), "K10 + 线程块 swizzle", nullptr, nullptr);
  v.params += " sw=" + std::to_string(sw);
  v.hasEdge = true;
  v.entry = [](Path p) { return reinterpret_cast<const void *>(p == F ? k10_swizzle<T, F> : k10_swizzle<T, E>); };
  v.run = [sw](const RunArgs &a, Path p) {
    launch(p == F ? k10_swizzle<T, F> : k10_swizzle<T, E>,
           dim3(ceil_div(a.s.m, T::BM) * ceil_div(a.s.n, T::BN)), dim3(T::THREADS), a.stream,
           a.s.m, a.s.n, a.s.k, a.alpha, a.A, a.B, a.beta, a.C, sw);
  };
  return v;
}
template <class T> Variant splitK(const std::string &id, int splits) {
  Variant v = wt<T>(id.c_str(), "K10 + split-K", nullptr, nullptr);
  v.params += " splits=" + std::to_string(splits);
  v.hasEdge = true;
  // K 的块数少于 splits 时，实际段数会减少，不产生空段。
  auto plan = [splits](Shape s, int &per, int &z) {
    const int tiles = ceil_div(s.k, T::BK);
    per = ceil_div(tiles, splits);
    z = ceil_div(tiles, per);
  };
  v.workspaceFloats = [splits](Shape s) { return size_t(splits) * s.m * s.n; };
  v.entry = [](Path p) { return reinterpret_cast<const void *>(p == F ? k10_splitk<T, F> : k10_splitk<T, E>); };
  v.run = [plan](const RunArgs &a, Path p) {
    int per, z;
    plan(a.s, per, z);
    launch(p == F ? k10_splitk<T, F> : k10_splitk<T, E>,
           dim3(ceil_div(a.s.n, T::BN), ceil_div(a.s.m, T::BM), z), dim3(T::THREADS), a.stream,
           a.s.m, a.s.n, a.s.k, a.A, a.B, a.workspace, per);
    const int count = a.s.m * a.s.n;
    launch(k10_reduce<256>, dim3(ceil_div(count, 256)), dim3(256), a.stream, count, z,
           static_cast<const float *>(a.workspace), a.alpha, a.beta, a.C);
  };
  return v;
}
}  // namespace

std::vector<Variant> allVariants() {
  using K10 = WarpTile<K10_SELECTED>;
  using K10A6000 = WarpTile<128, 128, 16, 64, 64, 4, 8, 4, 128>;
  using K11 = WarpTile<64, 128, 16, 32, 32, 2, 4, 4, 256>;  // 上游注释里的 A100 设置

  std::vector<Variant> v;

  Variant k1;
  k1.id = "k01"; k1.title = "K1 朴素"; k1.params = "block=32x32";
  k1.run = [](const RunArgs &a, Path) {
    launch(k01_naive, dim3(ceil_div(a.s.m, 32), ceil_div(a.s.n, 32)), dim3(32, 32), a.stream,
           a.s.m, a.s.n, a.s.k, a.alpha, a.A, a.B, a.beta, a.C);
  };
  k1.threads = 1024;
  k1.entry = [](Path) { return reinterpret_cast<const void *>(k01_naive); };
  v.push_back(k1);

  Variant k2;
  k2.id = "k02"; k2.title = "K2 合并访问"; k2.params = "block=1024";
  k2.run = [](const RunArgs &a, Path) {
    launch(k02_coalesce<32>, dim3(ceil_div(a.s.m, 32), ceil_div(a.s.n, 32)), dim3(1024), a.stream,
           a.s.m, a.s.n, a.s.k, a.alpha, a.A, a.B, a.beta, a.C);
  };
  k2.threads = 1024;
  k2.entry = [](Path) { return reinterpret_cast<const void *>(k02_coalesce<32>); };
  v.push_back(k2);

  Variant k3;
  k3.id = "k03"; k3.title = "K3 共享内存"; k3.params = "BLOCK=32";
  k3.bm = k3.bn = k3.bk = 32; k3.hasEdge = true;
  k3.run = [](const RunArgs &a, Path p) {
    launch(p == F ? k03_shared<32, F> : k03_shared<32, E>,
           dim3(ceil_div(a.s.m, 32), ceil_div(a.s.n, 32)), dim3(1024), a.stream, a.s.m, a.s.n,
           a.s.k, a.alpha, a.A, a.B, a.beta, a.C);
  };
  k3.threads = 1024;
  k3.entry = [](Path p) { return reinterpret_cast<const void *>(p == F ? k03_shared<32, F> : k03_shared<32, E>); };
  v.push_back(k3);

  v.push_back(tiled("k04", "K4 一维寄存器分块", joinParams({"BM", "BN", "BK", "TM"}, 64, 64, 8, 8),
                    64, 64, 8, 512, k04_tile1d<64, 64, 8, 8, F>, k04_tile1d<64, 64, 8, 8, E>));
  v.push_back(k05<128, 128, 8, 8, 8>("k05", "K5 二维寄存器分块"));

  // K6 消融：none 应与 K5 等价；all 对应上游 K6。
  v.push_back(k06<false, false, false>("k06_none", "K6 三项全关"));
  v.push_back(k06<true, false, false>("k06_t", "K6 仅转置"));
  v.push_back(k06<false, true, false>("k06_v", "K6 仅 float4 读"));
  v.push_back(k06<true, true, false>("k06_tv", "K6 转置 + float4 读"));
  v.push_back(k06<true, true, true>("k06", "K6 全开"));

  v.push_back(banks<LayoutLinearize>("k07", "K7 线性化 Bs"));
  v.push_back(banks<LayoutExtraCols>("k08", "K8 每行垫 5 列"));

  v.push_back(k09<K09_SELECTED>("k09", "K9 调参选定"));
  v.push_back(k09<128, 128, 16, 8, 8>("k09_a6000", "K9 上游 A6000 参数"));

  v.push_back(wt<K10>("k10", "K10 warp 分块", k10_warptile<K10, F>, k10_warptile<K10, E>));
  v.push_back(wt<K10A6000>("k10_a6000", "K10 上游 A6000 参数", k10_warptile<K10A6000, F>,
                           k10_warptile<K10A6000, E>));
  for (int sw : {1, 2, 4, 8}) v.push_back(swizzled<K10>("k10_sw" + std::to_string(sw), sw));
  for (int s : {2, 4, 8}) v.push_back(splitK<K10>("k10_split" + std::to_string(s), s));

  v.push_back(wt<K11>("k11", "K11 双缓冲（扩展）", k11_double_buffer<K11, F>, k11_double_buffer<K11, E>));
#ifndef SGEMM_HOSTSIM
  Variant k12 = wt<K10>("k12", "K12 异步双缓冲（扩展）", k12_double_buffer_async<K10>, nullptr);
  // 复测通过 memcheck、racecheck、synccheck 之后才能清空这一行。
  k12.quarantine = "b0ce338 的 K12 在 A800 上被 synccheck 报 Missing wait；同步方式已改写，尚未在 GPU 上复测";
  v.push_back(k12);
#endif
  return v;
}
