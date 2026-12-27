// CPU 模拟器：用协程在单核上按 CUDA 语义执行内核，不需要 GPU。
// 能检查：下标、共享内存越界（配合 ASan）、float4 对齐（配合 UBSan）、
//         同步点数量不一致、依赖线程执行顺序的数据竞争（正反两种顺序各跑一遍）。
// 不能检查：性能、缓存、寄存器、真实硬件的内存模型。通过不代表 GPU 上一定正确。
#pragma once
#include <ucontext.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

struct alignas(16) float4 { float x, y, z, w; };
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline dim3 blockIdx, blockDim, threadIdx, gridDim;

using cudaStream_t = void *;
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
inline const char *cudaGetErrorString(cudaError_t e) { return e ? "error" : "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaMalloc(void **p, size_t n) {
  *p = std::aligned_alloc(256, (n + 255) / 256 * 256);
  return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) {
  std::memcpy(d, s, n);
  return cudaSuccess;
}

namespace hostsim {
struct Fiber { ucontext_t ctx; std::unique_ptr<char[]> stack; bool done; long barriers; };
inline ucontext_t scheduler;
inline Fiber *current = nullptr;
inline std::function<void()> body;
inline bool reverseOrder = false;

inline void entry() {
  body();
  current->done = true;
  swapcontext(&current->ctx, &scheduler);
}

inline void runBlock(unsigned threads) {
  static std::vector<Fiber> pool;
  constexpr size_t kStack = 64 * 1024;
  if (pool.size() < threads) pool.resize(threads);
  for (unsigned t = 0; t < threads; ++t) {
    Fiber &f = pool[t];
    if (!f.stack) f.stack.reset(new char[kStack]);
    getcontext(&f.ctx);
    f.ctx.uc_stack.ss_sp = f.stack.get();
    f.ctx.uc_stack.ss_size = kStack;
    f.ctx.uc_link = nullptr;
    f.done = false;
    f.barriers = 0;
    makecontext(&f.ctx, entry, 0);
  }
  for (bool alive = true; alive;) {
    unsigned finished = 0;
    for (unsigned i = 0; i < threads; ++i) {
      const unsigned t = reverseOrder ? threads - 1 - i : i;
      threadIdx = dim3(t % blockDim.x, t / blockDim.x % blockDim.y, t / blockDim.x / blockDim.y);
      current = &pool[t];
      swapcontext(&scheduler, &current->ctx);
      finished += current->done;
    }
    if (finished != 0 && finished != threads) {
      std::fprintf(stderr, "hostsim: %u/%u 个线程已退出，其余仍在等待 __syncthreads()\n", finished, threads);
      std::abort();
    }
    alive = finished == 0;
  }
}
}  // namespace hostsim

inline void __syncthreads() {
  ++hostsim::current->barriers;
  swapcontext(&hostsim::current->ctx, &hostsim::scheduler);
}

template <class... P, class... Args>
void launch(void (*kernel)(P...), dim3 grid, dim3 block, cudaStream_t, Args... args) {
  gridDim = grid;
  blockDim = block;
  hostsim::body = [=] { kernel(args...); };
  const char *order = std::getenv("HOSTSIM_REVERSE");
  hostsim::reverseOrder = order && order[0] == '1';
  for (unsigned z = 0; z < grid.z; ++z)
    for (unsigned y = 0; y < grid.y; ++y)
      for (unsigned x = 0; x < grid.x; ++x) {
        blockIdx = dim3(x, y, z);
        hostsim::runBlock(block.x * block.y * block.z);
      }
}
