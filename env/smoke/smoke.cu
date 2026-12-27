#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(f) do { const auto rc=(f); if (rc != 0) { \
  std::fprintf(stderr, "%s failed (code %d)\n", #f, int(rc)); return 1; \
} } while (0)

constexpr int M = 7, N = 5, K = 3;
constexpr float alpha = 0.5f, beta = 3.0f;

__global__ void matmul(const float *a, const float *b, float *c) {
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M || j >= N) return;
  float acc = 0;
  for (int p = 0; p < K; ++p) acc += a[i*K + p] * b[p*N + j];
  c[i*N + j] = alpha * acc + beta * c[i*N + j];
}

int main() {
  int n, drv, rt, blas;
  CHECK(cudaGetDeviceCount(&n));
  if (n != 1) { std::fprintf(stderr,"expected 1 visible GPU, got %d\n", n); return 1; }
  cudaDeviceProp gpu{};
  CHECK(cudaGetDeviceProperties(&gpu, 0));
  CHECK(cudaDriverGetVersion(&drv));
  CHECK(cudaRuntimeGetVersion(&rt));
  cublasHandle_t h;
  CHECK(cublasCreate(&h));
  CHECK(cublasGetVersion(h, &blas));
  std::printf("GPU=%s, sm_%d%d, visible=%d, CUDA driver API=%d, runtime=%d, cuBLAS=%d\n",
              gpu.name, gpu.major, gpu.minor, n, drv, rt, blas);

  float a[M*K], b[K*N], c[M*N], got[M*N], ref[M*N];
  for (int i=0; i<M*K; ++i) a[i] = (i*7 % 13) - 6;
  for (int i=0; i<K*N; ++i) b[i] = (i*5 % 11) - 5;
  for (int i=0; i<M*N; ++i) c[i] = (i % 5) - 2;
  float *da, *db, *dc, *dr;
  CHECK(cudaMalloc(&da, sizeof a));
  CHECK(cudaMalloc(&db, sizeof b));
  CHECK(cudaMalloc(&dc, sizeof c));
  CHECK(cudaMalloc(&dr, sizeof c));
  CHECK(cudaMemcpy(da, a, sizeof a, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db, b, sizeof b, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dc, c, sizeof c, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dr, c, sizeof c, cudaMemcpyHostToDevice));

  matmul<<<dim3((N+3)/4,(M+3)/4),dim3(4,4)>>>(da, db, dc);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  // 行主序矩阵在列主序下读作转置，故 C^T = alpha * B^T A^T + beta * C^T。
  CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N,M,K, &alpha,
                     db,CUDA_R_32F,N, da,CUDA_R_32F,K, &beta, dr,CUDA_R_32F,N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(got, dc, sizeof c, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(ref, dr, sizeof c, cudaMemcpyDeviceToHost));
  // 本例的小整数输入和半整数输出在 FP32 中可精确表示，允许逐元素严格比较。
  for (int i=0; i<M; ++i) for (int j=0; j<N; ++j) {
    double sum = 0;
    for (int p=0; p<K; ++p) sum += double(a[i*K+p]) * b[p*N+j];
    const int t = i*N+j;
    const double expected = alpha * sum + beta * c[t];
    if (got[t] != expected || ref[t] != expected) {
      std::fprintf(stderr, "C[%d,%d] kernel=%g cuBLAS=%g CPU=%g\n",
                   i, j, got[t], ref[t], expected);
      return 1;
    }
  }
  CHECK(cublasDestroy(h));
  CHECK(cudaFree(da)); CHECK(cudaFree(db));
  CHECK(cudaFree(dc)); CHECK(cudaFree(dr));
  std::printf("PASS M=%d N=%d K=%d alpha=%g beta=%g: FP32 kernel = cuBLAS = CPU FP64 (%d/%d)\n",
              M,N,K,alpha,beta,M*N,M*N);
}
