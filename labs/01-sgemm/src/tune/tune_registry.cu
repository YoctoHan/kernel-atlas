// 调参程序的登记表：汇总各编译单元里的候选。编译单元个数与 gen_candidates.py 的 SHARDS 一致。
#include "../variant.hpp"
#define SHARD_LIST(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define DECLARE(i) void addTuneShard##i(std::vector<Variant> &);
SHARD_LIST(DECLARE)
std::vector<Variant> allVariants() {
  std::vector<Variant> v;
#define CALL(i) addTuneShard##i(v);
  SHARD_LIST(CALL)
  return v;
}
