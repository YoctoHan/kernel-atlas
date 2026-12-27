#!/usr/bin/env python3
"""用 Python 3.8+ 离线核对首卷数据。python3 verify.py [结果目录] > summary.md"""
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import geometric_mean, quantiles

book = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else book
rerun = (root / "validated").is_dir()

def source(file):
    # run-all.sh 保留了阶段原名。已出版的数据按读者的阅读顺序排列。
    if rerun:
        for prefix, directory in [
            ("main/correctness_full.csv", "validated/test-full/correctness_full.csv"),
            ("main/", "validated/bench/"), ("checks/k12/", "validated/sanitize-k12/"),
            ("checks/", "validated/sanitize/"), ("extra/", "validated/bench-extra/"),
        ]:
            if file.startswith(prefix):
                return root / (directory + file[len(prefix):])
    return root / file

sizes = (128, 256, 512, 1024, 2048, 4096)
core = [f"k{i:02d}" for i in range(11)]
extra = "k06_none k06_t k06_v k06_tv k09_a6000 k10_a6000 k10_sw1 k10_sw2 k10_sw4 k10_sw8 k10_split2 k10_split4 k10_split8".split()

def check(ok, detail):
    if not ok:
        raise SystemExit(f"核对失败，{detail}")

def rows(file):
    with source(file).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def measurements(file, dims, rounds, count):
    values, paths = {}, {}
    indices = set(product(range(rounds), range(count)))
    for line, r in enumerate(rows(file), 2):
        where = f"{file} 第 {line} 行"
        v, n = r["variant"], int(r["n"])
        shape = int(r["m"]), n, int(r["k"])
        dimension = shape if isinstance(dims[0], tuple) else n
        key = v, dimension
        check(dimension in dims and (isinstance(dimension, tuple) or shape == (n,n,n)) and r["path"] in (("fast", "cublas") if v=="k00" else ("fast", "edge")), where)
        if r["status"] == "VERIFIED":
            check(key not in values and 0 <= float(r["max_err_ratio"]) <= 128, where)
            paths[key], values[key] = r["path"], {}
            continue
        check(r["status"] == "SAMPLE" and paths.get(key) == r["path"], where)
        idx = int(r["round"]), int(r["sample"])
        check(idx in indices and idx not in values[key] and int(r["launches"]) > 0, where)
        ms, g = float(r["ms_per_launch"]), float(r["gflops"])
        check(0 < ms < math.inf and 0 < g < math.inf, where)
        # 时间保留六位、吞吐三位。按两者最后一位的半单位核对 2MNK。
        check(abs(ms * g - 2 * math.prod(shape) / 1e6) <= 5e-7 * g + 5e-4 * ms + 3e-10, where)
        values[key][idx] = g
    variants = {v for v, _ in values}
    check("k00" in variants and set(values) == set(product(variants, dims)), file + " 缺少尺寸或基线")
    for key, data in values.items():
        check(data.keys() == indices, f"{file} 样本不全 {key}")
    stats = {k: quantiles(a.values(), n=10, method="inclusive") for k, a in values.items()}
    ratios = {(v, n): q[4] / stats["k00", n][4] for (v, n), q in stats.items()}
    return variants, stats, ratios, paths

meta = json.loads(source("main/meta.json").read_text())
check((meta["alpha"], meta["beta"], str(meta["tf32_override"]), meta["rounds"], meta["samples_per_round"]) == (1, 0, "0", 3, 20), "主榜设置")
variants, stats, ratios, paths = measurements("main/samples.csv", sizes, 3, 20)
check(set(core + extra + ["k11"]) == variants, "主榜变体不符")
check(meta["git_sha"] == "2fa80297152faceda453bb72edb4e829d3183da3" and meta["git_dirty"] == "false", "代码版本")
tested, rejected = set(), set()
shapes = {(n, n, n) for n in sizes} | {(1, 1, 1), (256, 128, 64), (128, 256, 192), (33, 65, 17),
    (129, 127, 131), (100, 200, 300), (130, 126, 250), (5, 300, 7), (384, 128, 512), (255, 257, 259),
    (256, 2048, 1024), (2048, 256, 128), (128, 128, 4096), (1023, 1025, 1021), (4095, 130, 67)}
for r in rows("main/correctness_full.csv"):
    v, path = r["variant"], r["path"]
    if r["status"] == "EXCLUDED":
        check(v == "k12" and v not in variants and r["note"], r)
        continue
    shape = tuple(int(r[d]) for d in "mnk")
    cpu = math.prod(shape) <= 40000000
    check(shape in shapes and (v != "k00" or cpu) and r["reference"] == ("cpu_fp64" if cpu else "cublas_fp32"), r)
    sc = r["data"], float(r["alpha"]), float(r["beta"])
    check(sc in {("int", 1, 0), ("int", 2, -3), ("real", 1, 0), ("real", .5, 3)}, r)
    key = v, shape, sc, path
    check(key not in tested and key not in rejected and path in (("cublas",) if v == "k00" else ("fast", "edge")), r)
    if r["status"] == "REJECTED":
        check(v not in core[:3] and path == "fast" and r["note"], r)
        rejected.add(key)
        continue
    check(r["status"] == "PASS" and int(r["non_finite"]) == int(r["bad_elements"]) == 0, r)
    limit = 0 if sc[0] == "int" else 2 * min(shape[2] + 4, 64)
    check(0 <= float(r["max_err_ratio"]) <= float(r["limit_ratio"]) == limit and 0 <= float(r["max_abs_err"]) < math.inf, r)
    tested.add(key)
for (v, n), path in paths.items():
    if v != "k00" or n**3 <= 40000000:
        check((v, (n, n, n), ("real", 1, 0), path) in tested, f"{v} {n} 测速路径未通过全量检查")
for v in variants | {k[0] for k in tested | rejected}:
    fast = [k for k in tested | rejected if k[0] == v and k[3] in ("fast", "cublas")]
    check(len(fast) == (52 if v == "k00" else 84) and any(k in tested for k in fast), v)
    for _, s, sc, _ in fast:
        if v not in ("k00", "k01", "k02", "k12") and (math.prod(s) <= 40000000 or (v, s, sc, "fast") in rejected):
            check((v, s, sc, "edge") in tested, f"{v} 缺少尾块核对 {s}")

chosen = json.loads((root / "tuning/tuning_selected.json").read_text())
actual = {r["variant"]: r for r in rows("main/kernel_info.csv") if r["path"]=="fast"}
pinned = json.loads((book / "tuning/tuning_selected.json").read_text()) if rerun else chosen
check(set(chosen) == set(pinned) == {"k09","k10"}, "调参结果不全")
for family, selection in pinned.items():
    params = dict(p.split("=", 1) for p in actual[family]["params"].split())
    check(all(int(params.get(k,-1)) == v for k,v in selection["params"].items()), family + " 计时参数与调参记录不一致")
scores = []
for phase, rounds, count in [("screen", 2, 5), ("retest", 5, 20)]:
    ids, _, ratio, _ = measurements(f"tuning/tune_{phase}.csv", sizes[-3:], rounds, count)
    scores.append({v: geometric_mean(ratio[v, n] for n in sizes[-3:]) for v in ids - {"k00"}})
screen, retest = scores
check(retest.keys() <= screen.keys(), "复测出现未初筛的候选")
selection = []
for family, total in [("k09", 54), ("k10", 218)]:
    ranked = sorted((v for v in screen if v.startswith(family + "_")), key=screen.get, reverse=True)
    check(len(ranked) == total and set(ranked[:5]) <= retest.keys(), family + " 初筛或复测覆盖")
    winner = chosen[family]["id"]
    params = chosen[family]["params"]
    fields = "BM BN BK TM TN" if family == "k09" else "BM BN BK WM WN ITN TM TN threads"
    suffix = "_".join(("t" if k == "threads" else k.lower()) + str(params[k]) for k in fields.split())
    check(winner == family + "_" + suffix, winner + " 参数")
    check(winner in ranked and retest[winner] == max(retest[v] for v in ranked if v in retest), winner)
    check(round(retest[winner], 4) == chosen[family]["retest_score"], winner + " 得分")
    selection.append(f"- `{winner}` 的复测得分为 {retest[winner]:.2%}。")
    if rerun:
        agreement = "一致" if winner == pinned[family]["id"] else "不同"
        selection.append(f"  本次优胜参数与首卷{agreement}。主榜仍使用首卷参数 `{pinned[family]['id']}`。")

print(f"# A800 首卷数据核对\n\n{meta['gpu']}，代码 `{meta['git_sha']}`。FP32，α=1，β=0，关闭 TF32。")
print(f"\n正确性通过 {len(tested)} 项，快速路径显式拒绝 {len(rejected)} 项，失败 0 项。主榜共 {len(variants)} 个变体，每个尺寸各 60 个样本。")
print("\n## 4096 方阵吞吐（GFLOP/s）\n\n| 内核 | 路径 | p10 | 中位数 | p90 | 相对 K0 |\n|---|---|---:|---:|---:|---:|")
for i, v in enumerate(core):
    q = stats[v, 4096]
    print(f"| K{i} | {paths[v,4096]} | {q[0]:.1f} | {q[4]:.1f} | {q[8]:.1f} | {ratios[v,4096]:.2%} |")
print("\n## 相对同尺寸 cuBLAS 中位吞吐\n\n| 方阵边长 | K9 | K10 |\n|---:|---:|---:|")
for n in sizes:
    print(f"| {n} | {ratios['k09',n]:.2%} | {ratios['k10',n]:.2%} |")
print(f"\n初筛 {len(screen)} 个候选，独立复测 {len(retest)} 个。按 1024、2048、4096 三档相对吞吐的几何平均值，各组最高分如下。\n")
print(*selection, sep="\n")

check(source("main/correctness_full.csv").read_bytes() == (root/"replay/correctness_full.csv").read_bytes(), "复跑正确性明细不同")
check(json.loads((root/"replay/meta.json").read_text()) == meta, "复跑配置不同")
variants2, stats2, ratios2, paths2 = measurements("replay/samples.csv", sizes, 3, 20)
check(variants2 == variants and paths2 == paths, "复跑路由不同")
for stage, data, ratio in [("main", stats, ratios), ("replay", stats2, ratios2)]:
    seen = set()
    for r in rows(stage + "/summary.csv"):
        key = r["variant"], int(r["n"])
        check(key not in seen and r["m"] == r["n"] == r["k"] and r["path"] == paths[key] and r["samples"] == "60", r)
        seen.add(key)
        for name, idx in zip(("p10_gflops","median_gflops","p90_gflops"), (0,4,8)):
            check(abs(float(r[name])-data[key][idx]) <= .00005001, r)
        check(abs(float(r["ratio_to_cublas"])-ratio[key]) <= .00005001, r)
    check(seen == set(data), stage + " 缺少汇总")
isolated = {}
for r in rows("replay/correctness_k12.csv"):
    key = (tuple(int(r[d]) for d in "mnk"), r["data"], float(r["alpha"]), float(r["beta"]))
    check(key[0] in shapes and key not in isolated and r["variant"] == "k12" and r["path"] == "fast", r)
    isolated[key] = r["status"]
    if r["status"] == "PASS":
        check(int(r["non_finite"]) == int(r["bad_elements"]) == 0 and 0 <= float(r["max_err_ratio"]) <= float(r["limit_ratio"]), r)
    else:
        check(r["status"] == "REJECTED" and r["note"], r)
check(len(isolated) == 84 and list(isolated.values()).count("PASS") == 48, "K12 覆盖")
for directory, group in [("checks", "all"), ("checks/k12", "k12")]:
    check(source(directory+"/sanitizer.csv").read_text().splitlines() == [f"{tool},{group},PASS" for tool in ("memcheck","racecheck","synccheck")], group)
print("\n## 新容器复跑\n\n编译配置和全量正确性明细一致。两次主榜各 9,000 个样本，均已从原始记录重算并核对汇总。下表只取 4096 方阵，吞吐单位为 GFLOP/s。\n")
print("| 变体 | 首次中位数 | 复跑中位数 | 吞吐变化 | 首次相对 K0 | 复跑相对 K0 |\n|---|---:|---:|---:|---:|---:|")
for v in ("k00", "k06", "k09", "k10", "k10_a6000", "k11"):
    key = v, 4096
    a, b = stats[key][4], stats2[key][4]
    print(f"| {v} | {a:.1f} | {b:.1f} | {b/a-1:+.2%} | {ratios[key]:.2%} | {ratios2[key]:.2%} |")
print("\nK12 单独测试通过 48 项，显式拒绝 36 项。常规组与 K12 独立组的 memcheck、racecheck、synccheck 均报告通过。K12 未计时。")

rect = ((256,2048,1024), (2048,256,1024), (1023,1025,1021), (2047,2049,2045))
small = ((64,128,64), (64,128,1024), (64,128,4096), (128,128,1024), (128,128,8192), (256,256,4096), (512,512,4096))
for group,dims,expected in [("rect", rect, variants), ("small", small, {"k00","k05","k09","k10","k10_split2","k10_split4","k10_split8"})]:
    check(json.loads(source(f"extra/meta_{group}.json").read_text()) == meta, group+" 配置")
    ids, _, _, _ = measurements(f"extra/samples_{group}.csv", dims, 3, 20)
    check(ids == expected, group+" 变体")
print("\n补充实验已核对 4 种长方形与尾块的 6,000 个样本，以及 7 种小矩阵的 2,940 个样本。")
if rerun:
    with (book/"main/summary.csv").open(encoding="utf-8", newline="") as f:
        original = {(r["variant"],int(r["n"])):float(r["median_gflops"]) for r in csv.DictReader(f)}
    print("\n## 与首卷首次实测的差异\n\n比较本次主榜和首卷主榜，正值表示本次吞吐更高。\n")
    print("| 边长 | cuBLAS | K9 | K10 |\n|---:|---:|---:|---:|")
    for n in sizes:
        delta = [round(stats[v,n][4], 4)/original[v,n]-1 for v in ("k00","k09","k10")]
        print(f"| {n} | {delta[0]:+.2%} | {delta[1]:+.2%} | {delta[2]:+.2%} |")
