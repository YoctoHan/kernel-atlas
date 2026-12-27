// 变体登记表的公共类型。测试、评测、调参三个程序都只通过它启动内核。
#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>
#include "common.cuh"

struct Shape { int m, n, k; };

struct RunArgs {
  Shape s;
  float alpha, beta;
  const float *A, *B;
  float *C;
  float *workspace;  // 仅 split-K 使用，大小由 workspaceFloats 给出
  cudaStream_t stream;
};

struct Variant {
  std::string id, title, params;
  int bm = 1, bn = 1, bk = 1;  // Fast 路径要求 M、N、K 分别被它们整除
  bool hasEdge = false;        // 是否有带边界判断的 Edge 路径
  std::function<void(const RunArgs &, Path)> run;
  std::function<const void *(Path)> entry;  // 主内核的入口，用于查询寄存器数和占用率上限
  int threads = 0;
  std::string quarantine;  // 非空表示有未解决的问题：all 不包含它，只能显式点名运行
  std::function<size_t(Shape)> workspaceFloats = [](Shape) { return size_t(0); };

  // 空串表示 Fast 可用，否则是拒绝原因。
  std::string rejectFast(Shape s) const {
    std::string r;
    auto need = [&](const char *name, int v, int d) {
      if (v % d) r += (r.empty() ? "" : "; ") + std::string(name) + "=" + std::to_string(v) +
                      " 不是 " + std::to_string(d) + " 的倍数";
    };
    need("M", s.m, bm); need("N", s.n, bn); need("K", s.k, bk);
    return r;
  }
};

// 评测与测试输出里的 path 列。cuBLAS 没有本项目的 Fast/Edge 之分，单独标记。
inline const char *pathName(Path p) { return p == Path::Fast ? "fast" : "edge"; }

inline const char *pathLabel(const Variant &v, Path p) { return v.id == "k00" ? "cublas" : pathName(p); }

// 主程序链接 registry.cu，调参程序链接 tune_registry*.cu。
std::vector<Variant> allVariants();

template <class... I> std::string joinParams(std::initializer_list<const char *> names, I... v) {
  std::string out;
  const int vals[] = {v...};
  int i = 0;
  for (auto n : names) out += (i ? " " : "") + std::string(n) + "=" + std::to_string(vals[i]), ++i;
  return out;
}

// 标准八参数内核 (M,N,K,alpha,A,B,beta,C) 的启动器，grid.x 沿 N，grid.y 沿 M。
using StdKernel = void (*)(int, int, int, float, const float *, const float *, float, float *);
inline Variant tiled(std::string id, std::string title, std::string params, int bm, int bn, int bk,
                     int threads, StdKernel fast, StdKernel edge) {
  Variant v;
  v.id = std::move(id); v.title = std::move(title); v.params = std::move(params);
  v.bm = bm; v.bn = bn; v.bk = bk; v.hasEdge = edge != nullptr; v.threads = threads;
  v.entry = [=](Path p) { return reinterpret_cast<const void *>(p == Path::Fast ? fast : edge); };
  v.run = [=](const RunArgs &a, Path p) {
    launch(p == Path::Fast ? fast : edge, dim3(ceil_div(a.s.n, bn), ceil_div(a.s.m, bm)),
           dim3(threads), a.stream, a.s.m, a.s.n, a.s.k, a.alpha, a.A, a.B, a.beta, a.C);
  };
  return v;
}
