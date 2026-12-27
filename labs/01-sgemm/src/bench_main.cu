// 评测。每个尺寸先核对结果，通过后才计时；失败的变体不产生时间数据，程序返回非零。
//   sgemm_bench --out samples.csv --meta meta.json [--variants k01,...|all] [--shapes 128,...]
//               [--rounds 3] [--samples 20] [--warmup 5] [--min-us 200] [--seed N] [--path auto|fast|edge]
//   sgemm_bench --kernel-info info.csv   只查询寄存器数、共享内存和占用率上限
// 计时用同一条 stream 上的 CUDA Events，只包住内核启动，不含拷贝、核对和分配。
#include <algorithm>
#include <random>
#include "build_info.hpp"
#include "host/cublas_ref.hpp"

static FILE *openOut(const std::string &path) {
  FILE *f = std::fopen(path.c_str(), "w");
  if (!f) { std::perror(path.c_str()); std::exit(2); }
  return f;
}

static void writeKernelInfo(const std::vector<Variant> &vs, const std::string &path) {
  FILE *f = openOut(path);
  std::fprintf(f, "variant,path,threads_per_block,registers,shared_bytes,local_bytes,max_blocks_per_sm,max_threads_per_sm,params\n");
  for (const auto &v : vs)
    for (Path p : {Path::Fast, Path::Edge}) {
      if (!v.entry || (p == Path::Edge && !v.hasEdge)) continue;
      cudaFuncAttributes a;
      int blocks = 0;
      CUDA_CHECK(cudaFuncGetAttributes(&a, v.entry(p)));
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, v.entry(p), v.threads, 0));
      std::fprintf(f, "%s,%s,%d,%d,%zu,%zu,%d,%d,%s\n", v.id.c_str(), pathName(p), v.threads, a.numRegs,
                   a.sharedSizeBytes, a.localSizeBytes, blocks, blocks * v.threads, v.params.c_str());
    }
  std::fclose(f);
}

static void writeMeta(const std::string &path, const Options &opt, const Cublas &blas) {
  cudaDeviceProp g{};
  int drv = 0, rt = 0, cb = 0;
  CUDA_CHECK(cudaGetDeviceProperties(&g, 0));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUBLAS_CHECK(cublasGetVersion(blas.h, &cb));
  const char *img = std::getenv("CUDALAB_IMAGE_DIGEST");
  FILE *f = openOut(path);
  // 只记录型号级信息，不写 UUID、主机名或用户名。
  std::fprintf(f,
               "{\n  \"schema\": 1,\n  \"git_sha\": \"%s\",\n  \"git_dirty\": \"%s\",\n  \"build_type\": \"%s\",\n"
               "  \"cuda_flags\": \"%s\",\n  \"nvcc\": \"%s\",\n  \"image\": \"%s\",\n  \"gpu\": \"%s\",\n"
               "  \"compute_capability\": \"%d.%d\",\n  \"sm_count\": %d,\n  \"driver_api\": %d,\n  \"cuda_runtime\": %d,\n"
               "  \"cublas\": %d,\n  \"tf32_override\": \"%s\",\n  \"seed\": %ld,\n  \"rounds\": %ld,\n"
               "  \"samples_per_round\": %ld,\n  \"warmup\": %ld,\n  \"min_sample_us\": %ld,\n  \"alpha\": 1,\n  \"beta\": 0\n}\n",
               BUILD_GIT_SHA, BUILD_GIT_DIRTY, BUILD_TYPE, BUILD_CUDA_FLAGS, BUILD_NVCC_VERSION, img ? img : "unknown",
               g.name, g.major, g.minor, g.multiProcessorCount, drv, rt, cb, std::getenv("NVIDIA_TF32_OVERRIDE"),
               opt.num("--seed", 20221), opt.num("--rounds", 3), opt.num("--samples", 20), opt.num("--warmup", 5),
               opt.num("--min-us", 200));
  std::fclose(f);
}

int main(int argc, char **argv) {
  const Options opt(argc, argv, {"--out", "--meta", "--variants", "--shapes", "--rounds", "--samples", "--warmup",
                                 "--min-us", "--seed", "--path", "--kernel-info", "--list"});
  requireFp32Env();
  Cublas blas;
  std::vector<Variant> all = allVariants();
  all.insert(all.begin(), blas.variant());
  if (opt.has("--list")) { listVariants(all); return 0; }
  auto variants = selectVariants(all, opt.str("--variants", "all"));
  if (opt.has("--kernel-info")) { writeKernelInfo(variants, opt.str("--kernel-info", "")); return 0; }
  if (!opt.has("--out") || !opt.has("--meta")) { std::fprintf(stderr, "需要 --out 和 --meta\n"); return 2; }
  // 基线总是存在且只有一份，放在最前。
  variants.erase(std::remove_if(variants.begin(), variants.end(), [](const Variant &v) { return v.id == "k00"; }), variants.end());
  if (variants.empty()) std::fprintf(stderr, "只评测 cuBLAS 基线\n");
  const size_t requested = variants.size();
  variants.insert(variants.begin(), blas.variant());

  const long seed = opt.num("--seed", 20221), rounds = opt.num("--rounds", 3), samples = opt.num("--samples", 20);
  const long warmup = opt.num("--warmup", 5);
  const double minMs = opt.num("--min-us", 200) / 1000.0;
  const std::string pathOpt = opt.str("--path", "auto");
  if (pathOpt != "auto" && pathOpt != "fast" && pathOpt != "edge") { std::fprintf(stderr, "--path 只能是 auto、fast、edge\n"); return 2; }
  if (rounds < 1 || samples < 1 || warmup < 0) { std::fprintf(stderr, "rounds、samples 至少为 1\n"); return 2; }

  writeMeta(opt.str("--meta", ""), opt, blas);
  FILE *out = openOut(opt.str("--out", ""));
  std::fprintf(out, "variant,path,m,n,k,status,round,order,sample,launches,ms_per_launch,gflops,max_err_ratio,note\n");

  cudaStream_t stream;
  cudaEvent_t beg, end;
  CUDA_CHECK(cudaStreamCreate(&stream));
  blas.setStream(stream);
  CUDA_CHECK(cudaEventCreate(&beg));
  CUDA_CHECK(cudaEventCreate(&end));
  std::mt19937_64 rng(seed);
  int failures = 0;
  size_t timed = 0;  // 除基线外真正计时的组合数

  for (const auto &text : shapeList(opt.str("--shapes", "128,256,512,1024,2048,4096"))) {
    const Shape s = parseShape(text);
    if (s.m < 1 || s.n < 1 || s.k < 1) { std::fprintf(stderr, "尺寸必须为正\n"); return 2; }
    const size_t mn = size_t(s.m) * s.n, mk = size_t(s.m) * s.k, kn = size_t(s.k) * s.n;
    if (std::max({mn, mk, kn}) > size_t(1) << 28) { std::fprintf(stderr, "单个矩阵超过 2^28 个元素，拒绝\n"); return 2; }
    const auto A = makeMatrix(mk, Data::Real, seed), B = makeMatrix(kn, Data::Real, seed + 1);
    const std::vector<float> zero(mn, 0.0f), nans(mn, std::numeric_limits<float>::quiet_NaN());
    const Reference ref = blas.reference(s, 1.0f, 0.0f, A, B, zero);
    GuardedBuffer dA(mk), dB(kn), dC(mn);
    dA.upload(A);
    dB.upload(B);

    struct Job { const Variant *v; Path path; double ratio; int launches; };
    std::vector<Job> jobs;
    size_t wsFloats = 1;
    for (const auto &v : variants) wsFloats = std::max(wsFloats, v.workspaceFloats(s));
    GuardedBuffer ws(wsFloats);
    auto args = [&] { return RunArgs{s, 1.0f, 0.0f, dA.data(), dB.data(), dC.data(), ws.data(), stream}; };
    auto time = [&](const Job &j, int launches) {
      CUDA_CHECK(cudaEventRecord(beg, stream));
      for (int i = 0; i < launches; ++i) j.v->run(args(), j.path);
      CUDA_CHECK(cudaEventRecord(end, stream));
      CUDA_CHECK(cudaEventSynchronize(end));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
      return double(ms) / launches;
    };

    // 第一步：选路径并核对。
    for (const auto &v : variants) {
      const std::string why = v.rejectFast(s);
      const bool baseline = v.id == "k00";
      Path p = pathOpt == "edge" && !baseline ? Path::Edge : Path::Fast;
      std::string note;
      if (p == Path::Edge && !v.hasEdge) {  // 不改走 Fast，明确拒绝
        std::fprintf(out, "%s,edge,%d,%d,%d,REJECTED,,,,,,,,没有 Edge 路径\n", v.id.c_str(), s.m, s.n, s.k);
        continue;
      }
      if (p == Path::Fast && !why.empty()) {
        if (pathOpt == "auto" && v.hasEdge) { p = Path::Edge; note = "Fast 被拒绝: " + why; }
        else {
          std::fprintf(out, "%s,fast,%d,%d,%d,REJECTED,,,,,,,,%s\n", v.id.c_str(), s.m, s.n, s.k, why.c_str());
          continue;
        }
      }
      dC.upload(nans);
      v.run(args(), p);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      const Verdict r = compare(dC.download(), ref, Data::Real, s.k);
      const bool ok = r.ok && dC.guardsIntact() && ws.guardsIntact();
      std::fprintf(out, "%s,%s,%d,%d,%d,%s,,,,,,,%.6g,%s\n", v.id.c_str(), pathLabel(v, p), s.m, s.n, s.k,
                   ok ? "VERIFIED" : "FAILED", r.maxRatio, note.c_str());
      if (!ok) { std::fprintf(stderr, "FAIL %s %s %s：核对未通过，不计时\n", v.id.c_str(), pathName(p), text.c_str()); ++failures; continue; }
      jobs.push_back({&v, p, r.maxRatio, 1});
      timed += !baseline;
    }

    // 第二步：预热，并确定每个样本连续启动几次，使单个样本不短于 min-us。
    for (auto &j : jobs) {
      double ms = 0;
      for (long i = 0; i < std::max(1L, warmup); ++i) ms = time(j, 1);
      j.launches = std::max(1, std::min(256, int(std::ceil(minMs / std::max(ms, 1e-4)))));
    }

    // 第三步：每一轮打乱变体顺序，摊平温度和频率漂移。
    std::vector<size_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (long r = 0; r < rounds; ++r) {
      for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng() % i]);
      for (size_t o = 0; o < order.size(); ++o) {
        const Job &j = jobs[order[o]];
        time(j, j.launches);  // 换变体后先跑一个不计入的样本
        for (long i = 0; i < samples; ++i) {
          const double ms = time(j, j.launches);
          std::fprintf(out, "%s,%s,%d,%d,%d,SAMPLE,%ld,%zu,%ld,%d,%.6f,%.3f,,\n", j.v->id.c_str(), pathLabel(*j.v, j.path), s.m,
                       s.n, s.k, r, o, i, j.launches, ms, 2.0 * s.m * s.n * s.k / (ms * 1e6));
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }
    std::fflush(out);
    std::fprintf(stderr, "完成 %s\n", text.c_str());
  }
  std::fclose(out);
  CUDA_CHECK(cudaEventDestroy(beg));
  CUDA_CHECK(cudaEventDestroy(end));
  blas.setStream(nullptr);
  CUDA_CHECK(cudaStreamDestroy(stream));
  if (requested && !timed) { std::fprintf(stderr, "FAIL 除基线外没有任何变体被计时\n"); return 1; }
  return failures ? 1 : 0;
}
