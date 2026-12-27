// 主榜 K9、K10 使用的分块参数，由 tools/tune_select.py apply 根据独立复测写入。
#pragma once
// K9: BM, BN, BK, TM, TN
#define K09_SELECTED 64, 64, 16, 4, 4
// K10: BM, BN, BK, WM, WN, ITN, TM, TN, threads
#define K10_SELECTED 64, 64, 16, 32, 32, 1, 4, 4, 128
