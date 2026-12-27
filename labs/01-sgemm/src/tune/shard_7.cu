// 由 tools/gen_candidates.py 生成，请勿手改。
#include "tune_common.hpp"
void addTuneShard7(std::vector<Variant> &v) {
  v.push_back(k09Candidate<64, 256, 16, 4, 8>("k09_bm64_bn256_bk16_tm4_tn8"));
  v.push_back(k09Candidate<128, 128, 8, 4, 8>("k09_bm128_bn128_bk8_tm4_tn8"));
  v.push_back(k09Candidate<128, 128, 32, 4, 8>("k09_bm128_bn128_bk32_tm4_tn8"));
  v.push_back(k09Candidate<128, 256, 16, 4, 8>("k09_bm128_bn256_bk16_tm4_tn8"));
  v.push_back(k09Candidate<256, 64, 16, 8, 4>("k09_bm256_bn64_bk16_tm8_tn4"));
  v.push_back(k09Candidate<256, 128, 16, 4, 8>("k09_bm256_bn128_bk16_tm4_tn8"));
  v.push_back(k10Candidate<64, 64, 16, 32, 32, 1, 4, 8, 128>("k10_bm64_bn64_bk16_wm32_wn32_itn1_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 128, 16, 32, 32, 1, 4, 8, 256>("k10_bm64_bn128_bk16_wm32_wn32_itn1_tm4_tn8_t256"));
  v.push_back(k10Candidate<64, 128, 16, 32, 64, 2, 4, 8, 128>("k10_bm64_bn128_bk16_wm32_wn64_itn2_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 128, 16, 64, 32, 2, 4, 8, 128>("k10_bm64_bn128_bk16_wm64_wn32_itn2_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 128, 32, 32, 64, 1, 4, 8, 128>("k10_bm64_bn128_bk32_wm32_wn64_itn1_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 128, 32, 64, 32, 1, 4, 8, 128>("k10_bm64_bn128_bk32_wm64_wn32_itn1_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 256, 16, 32, 64, 1, 4, 8, 256>("k10_bm64_bn256_bk16_wm32_wn64_itn1_tm4_tn8_t256"));
  v.push_back(k10Candidate<64, 256, 16, 64, 32, 1, 4, 8, 256>("k10_bm64_bn256_bk16_wm64_wn32_itn1_tm4_tn8_t256"));
  v.push_back(k10Candidate<64, 256, 16, 64, 64, 1, 4, 8, 128>("k10_bm64_bn256_bk16_wm64_wn64_itn1_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 256, 16, 64, 64, 4, 4, 8, 128>("k10_bm64_bn256_bk16_wm64_wn64_itn4_tm4_tn8_t128"));
  v.push_back(k10Candidate<64, 256, 32, 32, 64, 2, 8, 4, 256>("k10_bm64_bn256_bk32_wm32_wn64_itn2_tm8_tn4_t256"));
  v.push_back(k10Candidate<64, 256, 32, 64, 32, 2, 8, 4, 256>("k10_bm64_bn256_bk32_wm64_wn32_itn2_tm8_tn4_t256"));
  v.push_back(k10Candidate<64, 256, 32, 64, 64, 2, 8, 4, 128>("k10_bm64_bn256_bk32_wm64_wn64_itn2_tm8_tn4_t128"));
  v.push_back(k10Candidate<128, 64, 16, 32, 32, 2, 4, 4, 256>("k10_bm128_bn64_bk16_wm32_wn32_itn2_tm4_tn4_t256"));
  v.push_back(k10Candidate<128, 64, 16, 32, 64, 4, 4, 4, 128>("k10_bm128_bn64_bk16_wm32_wn64_itn4_tm4_tn4_t128"));
  v.push_back(k10Candidate<128, 64, 16, 64, 32, 4, 4, 4, 128>("k10_bm128_bn64_bk16_wm64_wn32_itn4_tm4_tn4_t128"));
  v.push_back(k10Candidate<128, 64, 32, 32, 64, 1, 8, 8, 128>("k10_bm128_bn64_bk32_wm32_wn64_itn1_tm8_tn8_t128"));
  v.push_back(k10Candidate<128, 64, 32, 64, 32, 1, 8, 8, 128>("k10_bm128_bn64_bk32_wm64_wn32_itn1_tm8_tn8_t128"));
  v.push_back(k10Candidate<128, 128, 16, 32, 64, 1, 8, 8, 256>("k10_bm128_bn128_bk16_wm32_wn64_itn1_tm8_tn8_t256"));
  v.push_back(k10Candidate<128, 128, 16, 64, 32, 1, 8, 8, 256>("k10_bm128_bn128_bk16_wm64_wn32_itn1_tm8_tn8_t256"));
  v.push_back(k10Candidate<128, 128, 16, 64, 64, 1, 8, 8, 128>("k10_bm128_bn128_bk16_wm64_wn64_itn1_tm8_tn8_t128"));
  v.push_back(k10Candidate<128, 128, 32, 32, 64, 1, 4, 4, 256>("k10_bm128_bn128_bk32_wm32_wn64_itn1_tm4_tn4_t256"));
  v.push_back(k10Candidate<128, 128, 32, 64, 32, 1, 4, 4, 256>("k10_bm128_bn128_bk32_wm64_wn32_itn1_tm4_tn4_t256"));
  v.push_back(k10Candidate<128, 128, 32, 64, 64, 1, 4, 4, 128>("k10_bm128_bn128_bk32_wm64_wn64_itn1_tm4_tn4_t128"));
  v.push_back(k10Candidate<128, 128, 32, 64, 64, 4, 4, 4, 128>("k10_bm128_bn128_bk32_wm64_wn64_itn4_tm4_tn4_t128"));
  v.push_back(k10Candidate<128, 256, 16, 64, 64, 2, 4, 8, 256>("k10_bm128_bn256_bk16_wm64_wn64_itn2_tm4_tn8_t256"));
  v.push_back(k10Candidate<128, 256, 32, 64, 64, 1, 8, 4, 256>("k10_bm128_bn256_bk32_wm64_wn64_itn1_tm8_tn4_t256"));
  v.push_back(k10Candidate<128, 256, 32, 64, 64, 4, 8, 4, 256>("k10_bm128_bn256_bk32_wm64_wn64_itn4_tm8_tn4_t256"));
}
