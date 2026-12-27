// 主机端公用：错误检查、带哨兵的显存、固定种子数据、FP64 参考与误差判定、命令行。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "../variant.hpp"

#define CUDA_CHECK(expr)                                                                    \
  do {                                                                                      \
    const cudaError_t rc_ = (expr);                                                         \
    if (rc_ != cudaSuccess) {                                                               \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(rc_)); \
      std::exit(2);                                                                         \
    }                                                                                       \
  } while (0)

// ---- 数据 ----
// Int：[-4, 4] 的整数。只要 K 不超过几万，FP32 的全部中间和都精确，结果必须逐位相等。
// Real：[-1, 1) 的实数，用误差界判定。
enum class Data { Int, Real };
inline const char *dataName(Data d) { return d == Data::Int ? "int" : "real"; }

inline uint64_t mix64(uint64_t x) {  // splitmix64，跨平台结果一致
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
inline std::vector<float> makeMatrix(size_t count, Data d, uint64_t seed) {
  std::vector<float> v(count);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t r = mix64(seed * 0x100000001b3ull + i);
    v[i] = d == Data::Int ? float(int(r % 9) - 4) : float(int32_t(r >> 40) - (1 << 23)) * 0x1p-23f;
  }
  return v;
}

// ---- 带哨兵的显存 ----
// 前后各垫一段 NaN。越界读 A、B 会把 NaN 带进结果，越界写 C 会改掉哨兵。
struct GuardedBuffer {
  static constexpr size_t kGuard = 4096;
  size_t count;
  float *base = nullptr;
  explicit GuardedBuffer(size_t n) : count(n) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&base), (n + 2 * kGuard) * sizeof(float)));
    const std::vector<float> g(kGuard, std::numeric_limits<float>::quiet_NaN());
    CUDA_CHECK(cudaMemcpy(base, g.data(), kGuard * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(base + kGuard + n, g.data(), kGuard * sizeof(float), cudaMemcpyHostToDevice));
  }
  GuardedBuffer(const GuardedBuffer &) = delete;
  GuardedBuffer &operator=(const GuardedBuffer &) = delete;
  ~GuardedBuffer() { cudaFree(base); }
  float *data() const { return base + kGuard; }
  void upload(const std::vector<float> &h) {
    CUDA_CHECK(cudaMemcpy(data(), h.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::vector<float> download() const {
    std::vector<float> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), data(), count * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
  }
  bool guardsIntact() const {
    std::vector<float> g(2 * kGuard);
    CUDA_CHECK(cudaMemcpy(g.data(), base, kGuard * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.data() + kGuard, base + kGuard + count, kGuard * sizeof(float), cudaMemcpyDeviceToHost));
    return std::all_of(g.begin(), g.end(), [](float x) { return std::isnan(x); });
  }
};

// ---- 参考与误差 ----
// bound = |alpha| |A||B| + |beta||C0|，逐元素误差除以 u*bound（u = 2^-24）后无量纲。
struct Reference { std::vector<double> value, bound; };

inline Reference referenceFp64(Shape s, float alpha, float beta, const std::vector<float> &A,
                               const std::vector<float> &B, const std::vector<float> &C0) {
  const size_t mn = size_t(s.m) * s.n;
  Reference r{std::vector<double>(mn, 0.0), std::vector<double>(mn, 0.0)};
  for (int i = 0; i < s.m; ++i)
    for (int p = 0; p < s.k; ++p) {
      const double a = A[size_t(i) * s.k + p];
      for (int j = 0; j < s.n; ++j) {
        const double t = a * B[size_t(p) * s.n + j];
        r.value[size_t(i) * s.n + j] += t;
        r.bound[size_t(i) * s.n + j] += std::fabs(t);
      }
    }
  for (size_t i = 0; i < mn; ++i) {
    r.value[i] *= alpha;
    r.bound[i] *= std::fabs(double(alpha));
    if (beta != 0.0f) {  // beta 为 0 时不读 C0
      r.value[i] += double(beta) * C0[i];
      r.bound[i] += std::fabs(double(beta) * C0[i]);
    }
  }
  return r;
}

struct Verdict {
  bool ok = true;
  size_t nonFinite = 0, bad = 0;
  double maxRatio = 0, maxAbs = 0, limit = 0;
  size_t firstBad = 0;
};

// Int 数据要求误差为 0。Real 数据的上限是 2*min(K+4, 64)*u*bound：
// K 小时是标准的最坏情况界，K 大时收紧到 64，否则漏加一项也可能混过去。
inline Verdict compare(const std::vector<float> &got, const Reference &ref, Data d, int k) {
  Verdict v;
  constexpr double u = 0x1p-24;
  v.limit = d == Data::Int ? 0.0 : 2.0 * std::min(k + 4, 64);
  for (size_t i = 0; i < got.size(); ++i) {
    bool bad = false;
    if (!std::isfinite(got[i])) {
      ++v.nonFinite;
      bad = true;
    } else {
      const double e = std::fabs(got[i] - ref.value[i]);
      const double q = e == 0 ? 0 : ref.bound[i] > 0 ? e / (u * ref.bound[i]) : INFINITY;
      v.maxAbs = std::max(v.maxAbs, e);
      v.maxRatio = std::max(v.maxRatio, q);
      bad = q > v.limit;
    }
    if (bad && v.bad++ == 0) v.firstBad = i;
  }
  v.ok = v.bad == 0;
  return v;
}

// ---- 命令行 ----
struct Options {
  std::map<std::string, std::string> kv;
  Options(int argc, char **argv, std::initializer_list<const char *> allowed) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      const bool known = std::any_of(allowed.begin(), allowed.end(), [&](const char *s) { return a == s; });
      if (!known) { std::fprintf(stderr, "未知参数 %s\n", a.c_str()); std::exit(2); }
      const bool hasValue = i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0;
      kv[a] = hasValue ? argv[++i] : "1";
    }
  }
  bool has(const std::string &k) const { return kv.count(k) > 0; }
  std::string str(const std::string &k, const std::string &d) const { return has(k) ? kv.at(k) : d; }
  long num(const std::string &k, long d) const { return has(k) ? std::stol(kv.at(k)) : d; }
};
inline std::vector<std::string> split(const std::string &s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, sep);) if (!t.empty()) out.push_back(t);
  return out;
}
// 128 表示方阵，128x256x512 表示 MxNxK。
inline Shape parseShape(const std::string &t) {
  const auto p = split(t, 'x');
  if (p.size() == 1) { const int v = std::stoi(p[0]); return {v, v, v}; }
  if (p.size() == 3) return {std::stoi(p[0]), std::stoi(p[1]), std::stoi(p[2])};
  std::fprintf(stderr, "尺寸写法应为 N 或 MxNxK：%s\n", t.c_str());
  std::exit(2);
}
// 被隔离的变体不会混进 all；跳过时逐条说明，不静默略去。
inline std::vector<Variant> selectVariants(const std::vector<Variant> &all, const std::string &csv) {
  std::vector<Variant> out;
  if (csv == "all") {
    for (const auto &v : all) {
      if (v.quarantine.empty()) out.push_back(v);
      else std::fprintf(stderr, "EXCLUDED %s：%s\n", v.id.c_str(), v.quarantine.c_str());
    }
  } else {
    for (const auto &id : split(csv, ',')) {
      auto same = [&](const Variant &v) { return v.id == id; };
      auto it = std::find_if(all.begin(), all.end(), same);
      if (it == all.end()) { std::fprintf(stderr, "没有这个变体：%s（用 --list 查看）\n", id.c_str()); std::exit(2); }
      if (std::any_of(out.begin(), out.end(), same)) { std::fprintf(stderr, "变体重复：%s\n", id.c_str()); std::exit(2); }
      if (!it->quarantine.empty()) std::fprintf(stderr, "WARNING 显式运行被隔离的 %s：%s\n", id.c_str(), it->quarantine.c_str());
      out.push_back(*it);
    }
  }
  if (out.empty()) { std::fprintf(stderr, "--variants 没有选中任何变体\n"); std::exit(2); }
  return out;
}
inline std::vector<std::string> shapeList(const std::string &csv) {
  auto out = split(csv, ',');
  if (out.empty()) { std::fprintf(stderr, "--shapes 没有给出任何尺寸\n"); std::exit(2); }
  return out;
}
inline void listVariants(const std::vector<Variant> &all) {
  for (const auto &v : all)
    std::printf("%-12s %-28s 路径=%s 整除要求=%dx%dx%d  %s\n", v.id.c_str(), v.title.c_str(),
                v.hasEdge ? "fast,edge" : "fast", v.bm, v.bn, v.bk,
                (v.params + (v.quarantine.empty() ? "" : "  [隔离] " + v.quarantine)).c_str());
}
inline void requireFp32Env() {
  const char *t = std::getenv("NVIDIA_TF32_OVERRIDE");
  if (!t || std::string(t) != "0") {
    std::fprintf(stderr, "必须在启动前设置 NVIDIA_TF32_OVERRIDE=0，保证 cuBLAS 使用完整 FP32。\n");
    std::exit(2);
  }
}
