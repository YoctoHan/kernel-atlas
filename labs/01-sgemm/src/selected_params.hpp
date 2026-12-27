// 主榜 K9、K10 使用的分块参数。
// 当前值取自上游 src/runner.cu 注释里的 A100 设置，尚未在 A800 上调参确认。
// 调参并独立复测后用 tools/tune_select.py --apply 改写。
#pragma once
// K9: BM, BN, BK, TM, TN
#define K09_SELECTED 64, 64, 16, 4, 4
// K10: BM, BN, BK, WM, WN, ITN, TM, TN, THREADS
#define K10_SELECTED 64, 128, 16, 32, 64, 1, 4, 4, 128
