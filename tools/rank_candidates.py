"""Rank kernel candidates by weighted execution time for an explicit workload."""

import argparse
import json
import math
from pathlib import Path


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _positive_map(data, field):
    raw = data.get(field)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{field} must be a non-empty object")
    result = {}
    for shape, value in raw.items():
        number = _positive(value)
        if not isinstance(shape, str) or not shape.strip() or number is None:
            raise ValueError(f"{field}[{shape!r}] requires a shape and a finite positive number")
        result[shape] = number
    return result


def _weighted(targets, times):
    terms = [weight * times[shape] for shape, weight in targets.items()]
    if any(_positive(term) is None for term in terms):
        return None
    try:
        return _positive(math.fsum(terms))
    except OverflowError:
        return None


def _inspect(rows, targets, baseline):
    times, reasons, regressions, issues = {}, [], [], []
    for shape in sorted(targets.keys() - rows.keys()):
        reasons.append({"shape": shape, "code": "missing_target"})

    for shape, row in rows.items():
        errors = reasons if shape in targets else issues
        if not isinstance(row, dict):
            errors.append({"shape": shape, "code": "invalid_row"})
            continue
        if row.get("correct") is not True:
            errors.append({"shape": shape, "code": "not_correct"})
            continue
        latency = _positive(row.get("us"))
        if latency is None:
            errors.append({"shape": shape, "code": "invalid_us"})
        elif shape in targets:
            times[shape] = latency
        elif shape not in baseline:
            issues.append({"shape": shape, "code": "no_baseline"})
        elif latency > baseline[shape]:
            regressions.append({
                "shape": shape, "baseline_us": baseline[shape],
                "candidate_us": latency, "speedup": baseline[shape] / latency,
            })
    return times, reasons, regressions, issues


def rank(data):
    """Invalid comparisons raise ValueError. Bad individual candidates are isolated."""
    if not isinstance(data, dict):
        raise ValueError("expected an object")
    targets = _positive_map(data, "targets")
    baseline = _positive_map(data, "baseline_us")
    candidates = data.get("candidates")
    if not isinstance(candidates, dict):
        raise ValueError("candidates must be an object")
    missing = sorted(targets.keys() - baseline.keys())
    if missing:
        raise ValueError(f"baseline_us missing target shapes: {missing}")
    baseline_total = _weighted(targets, baseline)
    if baseline_total is None:
        raise ValueError("weighted baseline outside floating-point range")

    ranking, eliminated, non_target = [], [], {}
    for name, rows in candidates.items():
        if not isinstance(name, str) or not name.strip():
            eliminated.append({
                "name": str(name), "reasons": [{"shape": None, "code": "invalid_name"}],
            })
            continue
        if not isinstance(rows, dict):
            eliminated.append({
                "name": name, "reasons": [{"shape": None, "code": "invalid_candidate"}],
            })
            continue
        times, reasons, regressions, issues = _inspect(rows, targets, baseline)
        if regressions or issues:
            non_target[name] = {"regressions": regressions, "issues": issues}

        if not reasons:
            total = _weighted(targets, times)
            speedup = _positive(baseline_total / total) if total else None
            if speedup is None:
                reasons.append({"shape": None, "code": "numeric_range"})
            else:
                ranking.append({
                    "name": name,
                    "speedup": speedup,
                    "weighted_baseline_us": baseline_total,
                    "weighted_candidate_us": total,
                })
        if reasons:
            eliminated.append({"name": name, "reasons": reasons})

    ranking.sort(key=lambda item: (item["weighted_candidate_us"], item["name"]))
    eliminated.sort(key=lambda item: item["name"])
    winner = None
    if ranking:
        best = ranking[0]["weighted_candidate_us"]
        # Guard only against rounding. Repeatability must be established separately.
        if best < baseline_total and not math.isclose(best, baseline_total, rel_tol=1e-12):
            winner = ranking[0]["name"]
    return {"winner": winner, "ranking": ranking,
            "eliminated": eliminated, "non_target": non_target}


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate key: {key}")
        data[key] = value
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="comparison JSON")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        report = rank(data)
        if data.get("synthetic") is True:
            report["synthetic"] = True
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
