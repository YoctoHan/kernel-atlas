// 正确性测试。先全量核对再测速；任何失败返回非零。
//   sgemm_test [--suite quick|full] [--variants all|k05,k06] [--shapes 128,100x200x300]
//              [--csv 文件] [--seed N] [--list]
#include "host/support.hpp"
#ifndef SGEMM_HOSTSIM
#include "host/cublas_ref.hpp"

// 核对 threadIdx.x/32、threadIdx.x%32 与硬件 %warpid、%laneid 的对应关系。
// K10 的线程分工依赖它。只要求同一组 32 个线程落在同一个 warp，不要求编号相等。
__global__ void read_warp_ids(int *warp, int *lane) {
  int w, l;
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(w));
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  warp[i] = w;
  lane[i] = l;
}
static bool checkWarpIds() {
  bool ok = true;
  for (int threads : {128, 256}) {
    constexpr int kBlocks = 64;
    const int n = kBlocks * threads;
    int *dw, *dl;
    CUDA_CHECK(cudaMalloc(&dw, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dl, n * sizeof(int)));
    launch(read_warp_ids, dim3(kBlocks), dim3(threads), cudaStream_t(nullptr), dw, dl);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> w(n), l(n);
    CUDA_CHECK(cudaMemcpy(w.data(), dw, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l.data(), dl, n * sizeof(int), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; ++i) bad += l[i] != i % 32 || w[i] != w[i / 32 * 32];
    std::printf("%s warp_ids threads=%d 不符=%d/%d\n", bad ? "FAIL" : "PASS", threads, bad, n);
    ok &= bad == 0;
    cudaFree(dw); cudaFree(dl);
  }
  return ok;
}
#endif

struct Scenario { Data data; float alpha, beta; bool nanC; };

int main(int argc, char **argv) {
  const Options opt(argc, argv, {"--suite", "--variants", "--shapes", "--csv", "--seed", "--list"});
  std::vector<Variant> all = allVariants();
#ifndef SGEMM_HOSTSIM
  requireFp32Env();
  const Cublas blas;
  all.insert(all.begin(), blas.variant());
#endif
  if (opt.has("--list")) { listVariants(all); return 0; }
  const auto variants = selectVariants(all, opt.str("--variants", "all"));
  const std::string suite = opt.str("--suite", "quick");
  if (suite != "quick" && suite != "full") { std::fprintf(stderr, "--suite 只能是 quick 或 full\n"); return 2; }
  const long seed = opt.num("--seed", 20221);

  // 对齐尺寸触发 Fast，长方与非对齐尾块触发 Edge。
  std::vector<std::string> shapes = {"128", "256x128x64", "128x256x192", "1", "33x65x17",
                                     "129x127x131", "100x200x300", "130x126x250", "5x300x7"};
#ifndef SGEMM_HOSTSIM
  shapes.insert(shapes.end(), {"256", "384x128x512", "255x257x259"});
  if (suite == "full")
    shapes.insert(shapes.end(), {"512", "1024", "2048", "4096", "256x2048x1024", "2048x256x128",
                                 "128x128x4096", "1023x1025x1021", "4095x130x67"});
#endif
  if (opt.has("--shapes")) shapes = shapeList(opt.str("--shapes", ""));

  const std::vector<Scenario> scenarios = {
      {Data::Int, 1.0f, 0.0f, true},    // 主榜配置；C 预填 NaN，确认 beta=0 不读旧值
      {Data::Int, 2.0f, -3.0f, false},  // 非零 beta，每次运行前重置 C
      {Data::Real, 1.0f, 0.0f, true},
      {Data::Real, 0.5f, 3.0f, false}};

  FILE *csv = nullptr;
  if (opt.has("--csv")) {
    csv = std::fopen(opt.str("--csv", "").c_str(), "w");
    if (!csv) { std::perror("--csv"); return 2; }
    std::fprintf(csv, "variant,path,m,n,k,data,alpha,beta,reference,status,max_abs_err,max_err_ratio,limit_ratio,non_finite,bad_elements,note\n");
  }

  std::string excluded;  // all 模式下被隔离的变体，写进 CSV 和结尾一行
  if (opt.str("--variants", "all") == "all")
    for (const auto &v : all)
      if (!v.quarantine.empty()) {
        excluded += " " + v.id;
        if (csv) std::fprintf(csv, "%s,,,,,,,,,EXCLUDED,,,,,,%s\n", v.id.c_str(), v.quarantine.c_str());
      }

  int pass = 0, fail = 0, rejected = 0;
  std::map<std::string, std::map<std::string, int>> covered, ran;
#ifndef SGEMM_HOSTSIM
  if (!checkWarpIds()) ++fail;
#endif

  for (const auto &text : shapes) {
    const Shape s = parseShape(text);
    if (s.m < 1 || s.n < 1 || s.k < 1) { std::fprintf(stderr, "尺寸必须为正\n"); return 2; }
    const size_t mn = size_t(s.m) * s.n, mk = size_t(s.m) * s.k, kn = size_t(s.k) * s.n;
    if (std::max({mn, mk, kn}) > size_t(1) << 28) { std::fprintf(stderr, "单个矩阵超过 2^28 个元素，内核使用 int 下标，拒绝\n"); return 2; }
    const bool useCpu = double(s.m) * s.n * s.k <= 4e7;
    GuardedBuffer dA(mk), dB(kn), dC(mn);

    for (const auto &sc : scenarios) {
      const auto A = makeMatrix(mk, sc.data, seed), B = makeMatrix(kn, sc.data, seed + 1);
      auto C0 = makeMatrix(mn, sc.data, seed + 2);
      if (sc.nanC) std::fill(C0.begin(), C0.end(), std::numeric_limits<float>::quiet_NaN());
      Reference ref;
      const char *refName = "cpu_fp64";
#ifndef SGEMM_HOSTSIM
      if (!useCpu) {
        // beta 为 0 时 cuBLAS 同样不读 C，这里仍给参考计算一份有限值。
        ref = blas.reference(s, sc.alpha, sc.beta, A, B, sc.nanC ? std::vector<float>(mn, 0.0f) : C0);
        refName = "cublas_fp32";
      } else
#endif
        ref = referenceFp64(s, sc.alpha, sc.beta, A, B, C0);
      (void)useCpu;
      dA.upload(A);
      dB.upload(B);

      for (const auto &v : variants) {
        if (!useCpu && v.id == "k00") continue;  // 不拿 cuBLAS 与自己比较
        std::vector<Path> paths;
        const std::string why = v.rejectFast(s);
        if (why.empty()) paths.push_back(Path::Fast);
        else {
          ++rejected;
          if (csv) std::fprintf(csv, "%s,fast,%d,%d,%d,%s,%g,%g,%s,REJECTED,,,,,,%s\n", v.id.c_str(), s.m, s.n, s.k,
                                dataName(sc.data), sc.alpha, sc.beta, refName, why.c_str());
        }
        // 对齐的小尺寸两条路径都测；大尺寸只测 Fast。
        if (v.hasEdge && (!why.empty() || useCpu)) paths.push_back(Path::Edge);

        for (Path p : paths) {
          dC.upload(C0);
          GuardedBuffer ws(std::max<size_t>(1, v.workspaceFloats(s)));
          v.run({s, sc.alpha, sc.beta, dA.data(), dB.data(), dC.data(), ws.data(), nullptr}, p);
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaDeviceSynchronize());
          Verdict r = compare(dC.download(), ref, sc.data, s.k);
          const bool guard = dC.guardsIntact() && ws.guardsIntact();
          const bool ok = r.ok && guard;
          ++ran[v.id][pathName(p)];
          ok ? ++pass : ++fail;
          if (ok) ++covered[v.id][pathName(p)];
          else
            std::printf("FAIL %s path=%s %dx%dx%d %s a=%g b=%g 坏元素=%zu 首个=(%zu,%zu) 非有限=%zu 误差比=%.3g 上限=%.3g 哨兵=%s\n",
                        v.id.c_str(), pathName(p), s.m, s.n, s.k, dataName(sc.data), sc.alpha, sc.beta,
                        r.bad, r.firstBad / s.n, r.firstBad % s.n, r.nonFinite, r.maxRatio, r.limit, guard ? "完好" : "被改写");
          if (csv) std::fprintf(csv, "%s,%s,%d,%d,%d,%s,%g,%g,%s,%s,%.6g,%.6g,%.6g,%zu,%zu,%s\n", v.id.c_str(), pathLabel(v, p),
                                s.m, s.n, s.k, dataName(sc.data), sc.alpha, sc.beta, refName, ok ? "PASS" : "FAIL",
                                r.maxAbs, r.maxRatio, r.limit, r.nonFinite, r.bad, guard ? "" : "guard_overwritten");
        }
      }
    }
    std::printf("完成 %dx%dx%d\n", s.m, s.n, s.k);
    std::fflush(stdout);
  }

  // 每个选中的变体都必须真正运行过，全部被拒绝不算通过。
  for (const auto &v : variants) {
    int runs = 0;
    for (const auto &c : ran[v.id]) runs += c.second;
    if (runs == 0) { std::printf("FAIL %s 在给定尺寸上一次也没有运行\n", v.id.c_str()); ++fail; }
  }
  // 覆盖检查：只在使用默认尺寸时要求每个变体的 Fast（以及已有的 Edge）都真正跑过。
  if (!opt.has("--shapes"))
    for (const auto &v : variants)
      for (const char *p : {"fast", "edge"}) {
        if (std::string(p) == "edge" && !v.hasEdge) continue;
        if (covered[v.id][p] == 0) { std::printf("FAIL 覆盖缺失 %s path=%s\n", v.id.c_str(), p); ++fail; }
      }
  if (csv) std::fclose(csv);
  std::printf("%s 通过=%d 失败=%d Fast 被显式拒绝=%d 未测试（隔离）=%s\n", fail ? "FAIL" : "PASS", pass, fail, rejected,
              excluded.empty() ? "无" : excluded.c_str() + 1);
  return fail ? 1 : 0;
}
