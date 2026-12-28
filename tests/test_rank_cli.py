"""End-to-end checks for the offline, synthetic comparison."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.rank_candidates import rank

ROOT = Path(__file__).resolve().parents[1]


def run_cli(path):
    return subprocess.run(
        [sys.executable, "-BS", str(ROOT / "tools/rank_candidates.py"), str(path)],
        text=True, capture_output=True,
    )


class RankCLI(unittest.TestCase):
    def test_synthetic_example(self):
        result = run_cli(ROOT / "examples/synthetic.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertIs(report["synthetic"], True)
        self.assertEqual(report["winner"], "specialized")
        self.assertAlmostEqual(report["ranking"][0]["speedup"], 28 / 21)
        self.assertEqual(report["eliminated"][0]["name"], "partial")
        regression = report["non_target"]["specialized"]["regressions"][0]
        self.assertEqual((regression["shape"], regression["speedup"]), ("7x2048", 0.5))

    def test_rounding_does_not_create_a_winner(self):
        report = rank({
            "targets": {"x": 3, "y": 1},
            "baseline_us": {"x": 0.1, "y": 0.1},
            "candidates": {"tie": {"x": {"us": 0.12, "correct": True},
                                   "y": {"us": 0.04, "correct": True}}},
        })
        self.assertIsNone(report["winner"])
        self.assertEqual(len(report["ranking"]), 1)

    def test_invalid_name_does_not_hide_other_candidates(self):
        row = {"x": {"us": 1, "correct": True}}
        report = rank({"targets": {"x": 1}, "baseline_us": {"x": 2},
                       "candidates": {" ": row, "fast": row}})
        self.assertEqual(report["winner"], "fast")
        self.assertEqual(report["eliminated"][0]["reasons"][0]["code"], "invalid_name")

    def test_duplicate_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"targets":{"x":1,"x":2}}', encoding="utf-8")
            result = run_cli(path)
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate key", result.stderr)
            self.assertFalse(result.stdout)
