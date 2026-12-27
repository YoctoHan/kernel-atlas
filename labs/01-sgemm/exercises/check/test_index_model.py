import unittest

import index_model as m


class IndexModel(unittest.TestCase):
    def test_global_sectors(self):
        self.assertEqual(m.sectors(m.naive_warp_A(4096)), 32)
        self.assertEqual(m.sectors(m.coalesced_warp_B(4096)), 4)

    def test_unaligned_start_costs_one_more_sector(self):
        self.assertEqual(m.sectors([a + 4 for a in m.coalesced_warp_B(4096)]), 5)

    def test_bank_conflicts(self):
        want = {"K5 As": 2, "K6 As": 1, "K5/K6 Bs": 4, "K7 Bs": 1, "K8 Bs": 4}
        for kind, degree in want.items():
            for k in range(8):
                for i in range(8):
                    self.assertEqual(m.conflict_degree(m.reads(kind, k=k, i=i)), degree, kind)

    def test_k7_layout_is_a_permutation(self):
        """K7 的装载公式与读取公式必须描述同一种布局。"""
        BN, TN = 128, 8
        for row in range(8):
            for c4 in range(BN // 4):
                for e in range(4):
                    col = c4 * 4 + e
                    store = ((c4 % 2) * 4 + row * 8 + e) * 16 + c4 // 2
                    load = (row * TN + col % TN) * (BN // TN) + col // TN
                    self.assertEqual(store, load)

    def test_k10_covers_every_cell_once(self):
        for p, t in ((dict(BM=128, BN=128, WM=64, WN=64, ITN=4, TM=8, TN=4), 128),
                     (dict(BM=64, BN=128, WM=32, WN=64, ITN=1, TM=4, TN=4), 128),
                     (dict(BM=64, BN=64, WM=32, WN=32, ITN=1, TM=4, TN=4), 128)):
            cells = m.k10_output_cells(threads=t, **p)
            legal = {(r, c) for r in range(p["BM"]) for c in range(p["BN"])}
            self.assertEqual(set(cells), legal)
            self.assertEqual(set(cells.values()), {1})
            self.assertTrue(m.covers_exactly(cells, p["BM"], p["BN"]))

            # 反例：整体偏移后个数和次数都不变，只有坐标集合能发现。
            shifted = {(r + 1, c): n for (r, c), n in cells.items()}
            self.assertEqual(len(shifted), p["BM"] * p["BN"])
            self.assertEqual(set(shifted.values()), {1})
            self.assertFalse(m.covers_exactly(shifted, p["BM"], p["BN"]))

    def test_lane_permutation_keeps_conflicts_but_stagger_removes_them(self):
        """练习 8.1：重排 lane 不改变地址集合，错开读取次序才会。"""
        p = dict(BM=128, BN=128, WM=64, WN=64, ITN=4, TM=8, TN=4)
        q = {k: p[k] for k in ("BM", "WM", "WN", "ITN", "TM", "TN")}
        plain = [m.k10_reads("As", i=i, **p) for i in range(8)]
        stagger = [m.k10_as_staggered(i=i, **q) for i in range(8)]
        for a, s in zip(plain, stagger):
            permuted = [a[(lane * 5 + 3) % 32] for lane in range(32)]
            self.assertNotEqual(permuted, a)
            self.assertEqual(set(permuted), set(a))
            self.assertEqual(m.conflict_degree(permuted), 2)
            self.assertNotEqual(set(s), set(a))
            self.assertEqual(m.conflict_degree(s), 1)
        for lane in range(32):  # 每个 lane 最终读到的值不变
            self.assertEqual({a[lane] for a in plain}, {s[lane] for s in stagger})

    def test_uneven_loading(self):
        """第 03 章：192 个线程、BK=8，每轮 24 行，128 除不尽。"""
        full = set(range(128))
        over = set(m.rows_loaded("offset < BM", 128, 8, 192))
        miss = set(m.rows_loaded("offset + step <= BM", 128, 8, 192))
        self.assertEqual(over - full, set(range(128, 144)))
        self.assertEqual(full - miss, set(range(120, 128)))
        self.assertEqual(set(m.rows_loaded("r < BM", 128, 8, 192)), full)
        for form in ("offset < BM", "offset + step <= BM", "r < BM"):
            self.assertEqual(m.rows_loaded(form, 128, 8, 256), {r: 1 for r in full})

    def test_exercise_3_4_configurations(self):
        for tm, threads in ((1, 1024), (2, 512), (4, 256), (8, 128)):
            self.assertEqual(32 * 32 // tm, threads)
            self.assertEqual(m.elements_loaded(32 * 8, threads), {e: 1 for e in range(256)})
            cells = [(t // 32 * tm + i, t % 32) for t in range(threads) for i in range(tm)]
            self.assertEqual(sorted(cells), [(r, c) for r in range(32) for c in range(32)])

    def test_swizzle_is_a_bijection(self):
        for rows, cols, sw in ((3, 5, 2), (32, 32, 4), (7, 9, 8), (4, 3, 8)):
            got = {m.swizzle_tile(i, rows, cols, sw) for i in range(rows * cols)}
            self.assertEqual(got, {(r, c) for r in range(rows) for c in range(cols)})

    def test_resources(self):
        self.assertEqual(m.smem_bytes(32, 32, 32), 8192)
        self.assertEqual([m.intensity(b, b) for b in (32, 64, 128)], [8, 16, 32])
        self.assertAlmostEqual(m.intensity(256, 64), 25.6)  # 面积同 128x128，强度更低
        self.assertEqual(m.occupancy(1024, 8192, 40, **m.CC80)[0], 1)
        self.assertEqual(m.occupancy(1024, 8192, 32, **m.CC80)[0], 2)
        self.assertEqual(m.blocks_in_grid(128, 128, 128, 128), 1)

    def test_shared_memory_limit(self):
        """每块另占 1 KB；单块上限 163/99 KB 与每 SM 的 164/100 KB 分开检查。"""
        def blocks(kb, cc):
            return m.occupancy(32, kb * 1024, 8, **cc)[1]["smem"]
        self.assertEqual([blocks(kb, m.CC80) for kb in (8, 12, 32, 64)], [18, 12, 4, 2])
        self.assertEqual([blocks(kb, m.CC86) for kb in (8, 12)], [11, 7])
        self.assertEqual([blocks(kb, m.CC80) for kb in (163, 164)], [1, 0])
        self.assertEqual([blocks(kb, m.CC86) for kb in (99, 100)], [1, 0])

    def test_candidates_keep_every_rejection(self):
        all_ = list(m.k9_candidates())
        self.assertEqual(len(all_), 576)
        ok = [p for p, reason in all_ if reason is None]
        self.assertIn(dict(BM=128, BN=128, BK=16, TM=8, TN=8, NT=256), ok)
        self.assertIsNotNone(m.k9_reject_reason(128, 128, 64, 8, 8, 256))


if __name__ == "__main__":
    unittest.main()
