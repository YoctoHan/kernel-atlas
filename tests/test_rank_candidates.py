"""Acceptance checks for rank(): scoring, eligibility, ties, non-target reports, bad input.

Every number in this file is synthetic, written by hand to exercise the selection
rules. None of it is a measurement and none of it says anything about a kernel.
"""

import json
import unittest

from tools.rank_candidates import rank

A, B = "syn-a", "syn-b"
OFF_SLOWER, OFF_FASTER, OFF_SAME = "syn-off-slower", "syn-off-faster", "syn-off-same"
OFF_WRONG, OFF_NAN, OFF_UNMEASURED = "syn-off-wrong", "syn-off-nan", "syn-off-unmeasured"

# Not a finite positive number. bool is an int in Python and 10**400 overflows a float.
BAD_NUMBERS = (float("nan"), float("inf"), float("-inf"), 0, 0.0, -5.0,
               True, False, None, "50", 10**400)
# Anything but the literal True. 1 == True in Python, so equality is not enough.
NOT_TRUE = (False, None, 0, 1, 1.0, "true", "pass", [True])


def ok(us):
    return {"us": us, "correct": True}


def comparison(targets, baseline_us, candidates):
    return {"synthetic": True, "targets": targets,
            "baseline_us": baseline_us, "candidates": candidates}


def names(report):
    return [row["name"] for row in report["ranking"]]


def speedup(report, name):
    return next(row["speedup"] for row in report["ranking"] if row["name"] == name)


def off_target(report, name, kind):
    return sorted(item["shape"] for item in report["non_target"].get(name, {}).get(kind, []))


class RankContract(unittest.TestCase):
    def report(self, targets, baseline_us, candidates):
        """Run rank() and check what has to hold for every accepted comparison."""
        report = rank(comparison(targets, baseline_us, candidates))
        json.dumps(report, allow_nan=False)
        ranked = names(report)
        dropped = [row["name"] for row in report["eliminated"]]
        self.assertEqual(sorted(ranked + dropped), sorted(candidates),
                         "each candidate is either ranked or eliminated, once")
        speedups = [row["speedup"] for row in report["ranking"]]
        self.assertEqual(speedups, sorted(speedups, reverse=True))
        for row in report["eliminated"]:
            self.assertTrue(row["reasons"], row)
        if report["winner"] is not None:
            self.assertEqual(report["winner"], ranked[0])
            self.assertGreater(speedups[0], 1)
        for found in report["non_target"].values():
            for item in found["regressions"] + found["issues"]:
                self.assertNotIn(item["shape"], targets)
        return report

    def assertEliminated(self, report, name, shape):
        reasons = {row["name"]: row["reasons"] for row in report["eliminated"]}
        self.assertIn(name, reasons)
        self.assertIn(shape, json.dumps(reasons[name], ensure_ascii=False),
                      "the reason should name the shape")


class Scoring(RankContract):
    def test_speedup_is_the_ratio_of_weighted_total_time(self):
        # Weighted baseline: 9*100 + 1*900 = 1800.
        # A mean of per-shape speedups would rank these in the opposite order
        # (1.2, 1.25, 1.88). Ignoring the weights would report 2.5, 1.25, 0.83.
        report = self.report(
            targets={A: 9, B: 1},
            baseline_us={A: 100.0, B: 900.0},
            candidates={
                "even": {A: ok(80.0), B: ok(720.0)},          # 720 + 720 = 1440
                "cheap_calls": {A: ok(50.0), B: ok(1150.0)},  # 450 + 1150 = 1600
                "costly_call": {A: ok(100.0), B: ok(300.0)},  # 900 + 300 = 1200
            },
        )
        self.assertEqual(names(report), ["costly_call", "even", "cheap_calls"])
        self.assertAlmostEqual(speedup(report, "costly_call"), 1.5)
        self.assertAlmostEqual(speedup(report, "even"), 1.25)
        self.assertAlmostEqual(speedup(report, "cheap_calls"), 1.125)
        self.assertEqual(report["winner"], "costly_call")

    def test_weights_decide_the_winner(self):
        baseline = {A: 10.0, B: 1000.0}
        candidates = {"tunes_a": {A: ok(5.0), B: ok(1000.0)},
                      "tunes_b": {A: ok(10.0), B: ok(500.0)}}
        self.assertEqual(self.report({A: 1, B: 1}, baseline, candidates)["winner"], "tunes_b")
        self.assertEqual(self.report({A: 1000, B: 1}, baseline, candidates)["winner"], "tunes_a")

    def test_only_relative_weights_matter(self):
        for targets in ({A: 9, B: 1}, {A: 0.9, B: 0.1}, {A: 9e6, B: 1e6}):
            with self.subTest(targets=targets):
                report = self.report(targets, {A: 100.0, B: 900.0},
                                     {"cheap_calls": {A: ok(50.0), B: ok(1150.0)}})
                self.assertAlmostEqual(speedup(report, "cheap_calls"), 1.125)


class Eligibility(RankContract):
    def test_candidate_missing_a_target_is_eliminated(self):
        report = self.report(
            targets={A: 1, B: 1},
            baseline_us={A: 100.0, B: 100.0},
            candidates={
                "partial": {A: ok(1.0)},                 # 100x on the one shape it has
                "complete": {A: ok(80.0), B: ok(80.0)},  # 200 / 160
            },
        )
        self.assertEqual(names(report), ["complete"])
        self.assertEqual(report["winner"], "complete")
        self.assertEliminated(report, "partial", B)

    def test_correct_must_be_exactly_true(self):
        rows = [{"us": 1.0, "correct": flag} for flag in NOT_TRUE] + [{"us": 1.0}]
        for row in rows:
            with self.subTest(row=row):
                report = self.report({A: 1}, {A: 100.0},
                                     {"claims": {A: row}, "checked": {A: ok(50.0)}})
                self.assertEqual(names(report), ["checked"])
                self.assertEqual(report["winner"], "checked")
                self.assertEliminated(report, "claims", A)

    def test_one_incorrect_target_is_enough(self):
        report = self.report(
            targets={A: 99, B: 1},
            baseline_us={A: 100.0, B: 100.0},
            candidates={
                "wrong_on_b": {A: ok(10.0), B: {"us": 10.0, "correct": False}},
                "checked": {A: ok(80.0), B: ok(80.0)},
            },
        )
        self.assertEqual(names(report), ["checked"])
        self.assertEqual(report["winner"], "checked")
        self.assertEliminated(report, "wrong_on_b", B)

    def test_unusable_candidate_latency_is_eliminated_without_raising(self):
        rows = [{"us": bad, "correct": True} for bad in BAD_NUMBERS] + [{"correct": True}]
        for row in rows:
            with self.subTest(row=repr(row)[:48]):
                report = self.report({A: 1}, {A: 100.0},
                                     {"broken": {A: row}, "sound": {A: ok(50.0)}})
                self.assertEqual(names(report), ["sound"])
                self.assertEqual(report["winner"], "sound")
                self.assertEliminated(report, "broken", A)

    def test_no_winner_when_every_candidate_is_eliminated(self):
        report = self.report({A: 1}, {A: 100.0},
                             {"wrong": {A: {"us": 1.0, "correct": False}}, "absent": {}})
        self.assertIsNone(report["winner"])
        self.assertEqual(report["ranking"], [])


class Winner(RankContract):
    def test_equal_weighted_time_is_not_a_win(self):
        # 1*400 + 3*100 = 700 = 1*100 + 3*200: slower on A, faster on B, no net gain.
        report = self.report({A: 1, B: 3}, {A: 100, B: 200},
                             {"reshuffled": {A: ok(400), B: ok(100)}})
        self.assertIsNone(report["winner"])
        self.assertEqual(names(report), ["reshuffled"])
        self.assertAlmostEqual(speedup(report, "reshuffled"), 1.0)
        self.assertEqual(report["eliminated"], [])

    def test_slower_candidates_stay_ranked_but_do_not_win(self):
        report = self.report({A: 1}, {A: 100},
                             {"quarter_speed": {A: ok(400)}, "half_speed": {A: ok(200)}})
        self.assertIsNone(report["winner"])
        self.assertEqual(names(report), ["half_speed", "quarter_speed"])
        self.assertAlmostEqual(speedup(report, "half_speed"), 0.5)
        self.assertAlmostEqual(speedup(report, "quarter_speed"), 0.25)

    def test_a_small_real_gain_still_wins(self):
        # Whether 0.1% is above the noise is for a retest to decide, not for rank().
        report = self.report({A: 1}, {A: 1000.0}, {"slightly_faster": {A: ok(999.0)}})
        self.assertEqual(report["winner"], "slightly_faster")

    def test_equal_scores_are_ordered_by_name(self):
        targets, baseline = {A: 1, B: 1}, {A: 100, B: 100}
        zeta = {A: ok(60), B: ok(40)}   # 100
        alpha = {A: ok(40), B: ok(60)}  # 100
        report = self.report(targets, baseline, {"zeta": zeta, "alpha": alpha})
        self.assertEqual(names(report), ["alpha", "zeta"])
        self.assertEqual(report["winner"], "alpha")
        self.assertEqual(speedup(report, "alpha"), speedup(report, "zeta"))
        # The score comes first. The name only breaks ties.
        report = self.report(targets, baseline,
                             {"zeta": zeta, "mu": {A: ok(25), B: ok(25)}, "alpha": alpha})
        self.assertEqual(names(report), ["mu", "alpha", "zeta"])


class NonTarget(RankContract):
    def test_regression_is_reported_but_not_scored(self):
        report = self.report(
            targets={A: 1},
            baseline_us={A: 100.0, OFF_SLOWER: 100.0, OFF_FASTER: 100.0, OFF_SAME: 100.0},
            candidates={
                "narrow": {A: ok(50.0), OFF_SLOWER: ok(400.0),
                           OFF_FASTER: ok(25.0), OFF_SAME: ok(100.0)},
                "plain": {A: ok(80.0), OFF_SLOWER: ok(90.0),
                          OFF_FASTER: ok(90.0), OFF_SAME: ok(90.0)},
            },
        )
        # Scoring every shape would put "narrow" at 400 / 575 and hand the win to "plain".
        self.assertEqual(names(report), ["narrow", "plain"])
        self.assertEqual(report["winner"], "narrow")
        self.assertAlmostEqual(speedup(report, "narrow"), 2.0)
        self.assertEqual(off_target(report, "narrow", "regressions"), [OFF_SLOWER])
        self.assertEqual(off_target(report, "narrow", "issues"), [])
        self.assertEqual(off_target(report, "plain", "regressions"), [])

    def test_uncomparable_shapes_are_issues_and_do_not_eliminate(self):
        report = self.report(
            targets={A: 1},
            baseline_us={A: 100.0, OFF_WRONG: 100.0, OFF_NAN: 100.0},
            candidates={"narrow": {
                A: ok(50.0),
                OFF_WRONG: {"us": 400.0, "correct": False},
                OFF_NAN: {"us": float("nan"), "correct": True},
                OFF_UNMEASURED: ok(400.0),  # no baseline to compare with
            }},
        )
        self.assertEqual(report["winner"], "narrow")
        self.assertEqual(off_target(report, "narrow", "issues"),
                         sorted([OFF_WRONG, OFF_NAN, OFF_UNMEASURED]))
        self.assertEqual(off_target(report, "narrow", "regressions"), [])


class BadReference(RankContract):
    SOUND = {"sound": {A: ok(50.0), B: ok(50.0)}}

    def assertRejected(self, targets, baseline_us):
        with self.assertRaises(ValueError):
            rank(comparison(targets, baseline_us, self.SOUND))

    def test_the_same_comparison_with_good_numbers_is_accepted(self):
        report = self.report({A: 1, B: 1}, {A: 100.0, B: 100.0}, self.SOUND)
        self.assertEqual(report["winner"], "sound")

    def test_bad_weight_raises(self):
        for bad in BAD_NUMBERS:
            with self.subTest(weight=repr(bad)[:24]):
                self.assertRejected({A: 1, B: bad}, {A: 100.0, B: 100.0})

    def test_no_targets_raises(self):
        self.assertRejected({}, {A: 100.0, B: 100.0})

    def test_bad_baseline_raises(self):
        for bad in BAD_NUMBERS:
            with self.subTest(baseline_us=repr(bad)[:24]):
                self.assertRejected({A: 1, B: 1}, {A: 100.0, B: bad})

    def test_baseline_missing_a_target_raises(self):
        self.assertRejected({A: 1, B: 1}, {A: 100.0})

    def test_bad_baseline_raises_even_off_target(self):
        self.assertRejected({A: 1, B: 1}, {A: 100.0, B: 100.0, OFF_SLOWER: float("nan")})


if __name__ == "__main__":
    unittest.main()
