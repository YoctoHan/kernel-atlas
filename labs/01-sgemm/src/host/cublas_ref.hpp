// K0：同精度 cuBLAS 基线，同时作为大尺寸的参考实现。
// 行主序 C = A*B 等价于列主序 C^T = B^T * A^T，所以交换 A、B 与 m、n。
#pragma once
#include <cublas_v2.h>
#include "support.hpp"

#define CUBLAS_CHECK(expr)                                                                   \
  do {                                                                                       \
    const cublasStatus_t rc_ = (expr);                                                       \
    if (rc_ != CUBLAS_STATUS_SUCCESS) {                                                      \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr, cublasGetStatusString(rc_)); \
      std::exit(2);                                                                          \
    }                                                                                        \
  } while (0)

struct Cublas {
  cublasHandle_t h;
  cudaStream_t stream = nullptr;  // cuBLAS 新建句柄时使用默认 stream
  Cublas() {
    CUBLAS_CHECK(cublasCreate(&h));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  }
  ~Cublas() { cublasDestroy(h); }
  // 只在换 stream 时调用一次，不放进计时循环。
  void setStream(cudaStream_t s) {
    CUBLAS_CHECK(cublasSetStream(h, s));
    stream = s;
  }
  void gemm(const RunArgs &a) const {
    if (a.stream != stream) { std::fprintf(stderr, "cuBLAS 句柄与调用使用了不同的 stream\n"); std::exit(2); }
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, a.s.n, a.s.m, a.s.k, &a.alpha, a.B,
                              CUDA_R_32F, a.s.n, a.A, CUDA_R_32F, a.s.k, &a.beta, a.C, CUDA_R_32F,
                              a.s.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  Variant variant() const {
    Variant v;
    v.id = "k00"; v.title = "K0 cuBLAS FP32"; v.params = "CUBLAS_COMPUTE_32F";
    v.run = [this](const RunArgs &a, Path) { gemm(a); };
    return v;
  }
  // 大尺寸参考：value 用 cuBLAS FP32，bound 用 |A|、|B|、|C0| 再算一次。
  Reference reference(Shape s, float alpha, float beta, const std::vector<float> &A,
                      const std::vector<float> &B, const std::vector<float> &C0) const {
    auto once = [&](float al, float be, const std::vector<float> &a, const std::vector<float> &b,
                    const std::vector<float> &c) {
      GuardedBuffer da(a.size()), db(b.size()), dc(c.size());
      da.upload(a); db.upload(b); dc.upload(c);
      gemm({s, al, be, da.data(), db.data(), dc.data(), nullptr, stream});
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto h32 = dc.download();
      return std::vector<double>(h32.begin(), h32.end());
    };
    auto absOf = [](std::vector<float> v) { for (float &x : v) x = std::fabs(x); return v; };
    return {once(alpha, beta, A, B, C0),
            once(std::fabs(alpha), std::fabs(beta), absOf(A), absOf(B), absOf(C0))};
  }
};
