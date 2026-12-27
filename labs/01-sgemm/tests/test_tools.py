"""分析脚本的单元测试。所有数字都是人工构造的，只用来检查脚本逻辑，不是性能数据。"""
import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

LAB = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "tools"))
import bank_model  # noqa: E402
import sass_count  # noqa: E402
import stats  # noqa: E402

HEAD = "variant,path,m,n,k,status,round,order,sample,launches,ms_per_launch,gflops,max_err_ratio,note\n"


def write(path, speeds, sizes=(1024, 2048), failed=()):
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEAD)
        for s in sizes:
            for v, g in speeds.items():
                bad = v in failed
                f.write(f"{v},fast,{s},{s},{s},{'FAILED' if bad else 'VERIFIED'},,,,,,,1,\n")
                for i in range(0 if bad else 11):
                    f.write(f"{v},fast,{s},{s},{s},SAMPLE,0,0,{i},1,1,{g + i - 5},,\n")


def tool(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True).stdout


class Tools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_quantiles_and_ratio(self):
        write(self.dir / "s.csv", {"k00": 200, "k05": 100})
        rows, _ = stats.summarize(self.dir / "s.csv")
        r = next(r for r in rows if r["variant"] == "k05" and r["m"] == 1024)
        self.assertEqual((r["p10_gflops"], r["median_gflops"], r["p90_gflops"]), (96, 100, 104))
        self.assertEqual(r["ratio_to_cublas"], 0.5)

    def test_candidates_are_current(self):
        tool(LAB / "tools/gen_candidates.py", "--check")

    def test_selection_uses_retest_and_drops_failures(self):
        with open(LAB / "src/tune/candidates.csv", encoding="utf-8") as f:
            ids = [r["id"] for r in csv.DictReader(f) if r["status"] == "candidate"]
        k9 = [i for i in ids if i.startswith("k09")][:4]
        k10 = [i for i in ids if i.startswith("k10")][:2]
        screen, retest = self.dir / "a.csv", self.dir / "b.csv"
        # k9[0] 最快但结果错误；k9[1] 初筛领先，复测输给 k9[2]
        write(screen, {"k00": 1000, k9[0]: 990, k9[1]: 900, k9[2]: 880, k9[3]: 100, k10[0]: 800, k10[1]: 700}, failed=[k9[0]])
        write(retest, {"k00": 1000, k9[1]: 850, k9[2]: 890, k10[0]: 800, k10[1]: 700})
        short = tool(LAB / "tools/tune_select.py", "shortlist", screen, "--top", 2).strip().split(",")
        self.assertNotIn(k9[0], short)
        self.assertEqual(short[:2], [k9[1], k9[2]])
        tool(LAB / "tools/tune_select.py", "final", screen, retest, "--out", self.dir / "t.csv", "--json", self.dir / "t.json")
        with open(self.dir / "t.csv", encoding="utf-8") as f:
            status = {r["id"]: r["status"] for r in csv.DictReader(f)}
        self.assertEqual([status[i] for i in k9], ["rejected_incorrect", "rejected_retest", "selected", "rejected_screen"])
        self.assertTrue(json.loads((self.dir / "t.json").read_text())["k09"]["id"] == k9[2])
        tool(LAB / "tools/tune_select.py", "apply", self.dir / "t.json", "--header", self.dir / "p.hpp")
        self.assertIn("#define K10_SELECTED", (self.dir / "p.hpp").read_text(encoding="utf-8"))

    def test_fast_math_is_refused(self):
        script = LAB / "cmake/forbid_fast_math.cmake"
        run = lambda f: subprocess.run(["cmake", f"-DCHECK_FLAGS={f}", "-P", str(script)], capture_output=True).returncode
        for bad in ("--use_fast_math", "-use_fast_math", "-O3 -ffast-math", "-Ofast", "--ftz=true", "-ftz true",
                    "--prec-div=false", "-prec-sqrt=false", "-funsafe-math-optimizations"):
            self.assertNotEqual(run(bad), 0, bad)
        for good in ("-O3 -DNDEBUG", "--ftz=false", "--prec-div=true", ""):
            self.assertEqual(run(good), 0, good)

    def test_bank_model(self):
        self.assertEqual(bank_model.passes(bank_model.LAYOUTS["K6 原始"], 1), (4, 1))
        self.assertEqual(bank_model.passes(bank_model.LAYOUTS["K7 线性化"], 1), (1, 1))
        self.assertEqual(bank_model.passes(bank_model.LAYOUTS["K8 垫 5 列"], 1), (4, 1))

    def test_sass_parser(self):
        text = "Function : foo\n /*0010*/  LDG.E.128 R4 ;\n /*0020*/ @P0 LDS R1 ;\n /*0030*/ FFMA R1 ;\n"
        self.assertEqual(dict(sass_count.parse(text)["foo"]), {"LDG.128": 1, "LDS": 1, "FFMA": 1})


if __name__ == "__main__":
    unittest.main()
