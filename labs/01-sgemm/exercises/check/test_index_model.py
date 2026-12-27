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
                     (dict(BM=64, BN=128, WM=32, WN=64, ITN=1, TM=4, TN=4), 128)):
            cells = m.k10_output_cells(threads=t, **p)
            self.assertEqual(len(cells), p["BM"] * p["BN"])
            self.assertEqual(set(cells.values()), {1})

    def test_swizzle_is_a_bijection(self):
        for rows, cols, sw in ((3, 5, 2), (32, 32, 4), (7, 9, 8), (4, 3, 8)):
            got = {m.swizzle_tile(i, rows, cols, sw) for i in range(rows * cols)}
            self.assertEqual(got, {(r, c) for r in range(rows) for c in range(cols)})

    def test_resources(self):
        self.assertEqual(m.smem_bytes(32, 32, 32), 8192)
        self.assertEqual([m.intensity(b, b) for b in (32, 64, 128)], [8, 16, 32])
        self.assertEqual(m.occupancy(1024, 8192, 40)[0], 1)
        self.assertEqual(m.occupancy(1024, 8192, 32)[0], 2)
        self.assertEqual(m.blocks_in_grid(128, 128, 128, 128), 1)

    def test_candidates_keep_every_rejection(self):
        all_ = list(m.k9_candidates())
        self.assertEqual(len(all_), 576)
        ok = [p for p, reason in all_ if reason is None]
        self.assertIn(dict(BM=128, BN=128, BK=16, TM=8, TN=8, NT=256), ok)
        self.assertIsNotNone(m.k9_reject_reason(128, 128, 64, 8, 8, 256))


if __name__ == "__main__":
    unittest.main()
