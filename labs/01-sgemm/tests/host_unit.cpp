// 不需要 GPU 的单元测试：swizzle 映射、误差判定是否真的能发现错误。
#include "../src/host/support.hpp"
#include "../src/kernels/k10_warptile.cuh"
#include "../src/selected_params.hpp"

static int failures = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

// 一个线程块写出的坐标集合必须恰好等于 [0,BM) x [0,BN)，且每个坐标只写一次。
// 逐个坐标断言，整体偏移或 lane 重复都会失败。下标公式与 store_tile 相同。
template <class T> void checkCoverage() {
  std::map<std::pair<int, int>, int> seen;
  for (int tid = 0; tid < T::THREADS; ++tid) {
    const WarpPos<T> w(tid);
    for (int im = 0; im < T::ITM; ++im)
      for (int in = 0; in < T::ITN; ++in)
        for (int i = 0; i < T::TM; ++i)
          for (int j = 0; j < T::TN; ++j)
            ++seen[{w.warpRow + im * T::SM + w.tr * T::TM + i, w.warpCol + in * T::SN + w.tc * T::TN + j}];
  }
  EXPECT(seen.size() == size_t(T::BM) * T::BN);
  for (int r = 0; r < T::BM; ++r)
    for (int c = 0; c < T::BN; ++c) {
      auto it = seen.find({r, c});
      EXPECT(it != seen.end() && it->second == 1);
    }
}

int main() {
  checkCoverage<WarpTile<K10_SELECTED>>();
  checkCoverage<WarpTile<128, 128, 16, 64, 64, 4, 8, 4, 128>>();
  checkCoverage<WarpTile<64, 128, 16, 32, 32, 2, 4, 4, 256>>();

  // swizzle 必须是双射：每个输出块恰好被算一次。
  for (int rows = 1; rows <= 9; ++rows)
    for (int cols = 1; cols <= 17; ++cols)
      for (int sw : {1, 2, 3, 4, 8, 32}) {
        std::vector<int> seen(rows * cols, 0);
        for (int id = 0; id < rows * cols; ++id) {
          const TileCoord t = swizzle_tile(id, rows, cols, sw);
          const bool in = t.row >= 0 && t.row < rows && t.col >= 0 && t.col < cols;
          EXPECT(in);
          if (in) ++seen[t.row * cols + t.col];
        }
        for (int c : seen) EXPECT(c == 1);
      }

  // 判定器必须放过正确结果，并抓住漏加一项、NaN 和差一个元素。
  const Shape s{16, 16, 512};
  for (Data d : {Data::Int, Data::Real}) {
    const auto A = makeMatrix(s.m * s.k, d, 1), B = makeMatrix(s.k * s.n, d, 2), C = makeMatrix(s.m * s.n, d, 3);
    const Reference ref = referenceFp64(s, 1, 0, A, B, C);
    std::vector<float> good(s.m * s.n);
    for (int i = 0; i < s.m; ++i)
      for (int j = 0; j < s.n; ++j) {
        float acc = 0;
        for (int p = 0; p < s.k; ++p) acc += A[i * s.k + p] * B[p * s.n + j];
        good[i * s.n + j] = acc;
      }
    EXPECT(compare(good, ref, d, s.k).ok);
    auto missing = good;  // 去掉一个非零乘积
    for (int p = 0; p < s.k; ++p)
      if (std::fabs(A[p] * B[p * s.n]) > 0.01f) { missing[0] -= A[p] * B[p * s.n]; break; }
    EXPECT(!compare(missing, ref, d, s.k).ok);
    auto nan = good;
    nan[7] = std::numeric_limits<float>::quiet_NaN();
    const Verdict v = compare(nan, ref, d, s.k);
    EXPECT(!v.ok && v.nonFinite == 1 && v.firstBad == 7);
  }

  Variant v;
  v.bm = 128; v.bn = 64; v.bk = 16;
  EXPECT(v.rejectFast({128, 128, 16}).empty());
  EXPECT(!v.rejectFast({129, 128, 16}).empty());

  std::printf("%s host_unit\n", failures ? "FAIL" : "PASS");
  return failures != 0;
}
