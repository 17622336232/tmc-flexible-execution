import unittest

from research.flexible_scheduling.paired_policy_value import Outcome, choose, summarize


class PairedPolicyValueTest(unittest.TestCase):
    def test_early_failure_charges_deadline_and_fractional_tail(self):
        v = summarize([Outcome(10, True), Outcome(20, True), Outcome(1, False)],
                      deadline=50, alpha=.5)
        self.assertAlmostEqual(v.restricted_s, 80 / 3)
        self.assertAlmostEqual(v.success, 2 / 3)
        self.assertAlmostEqual(v.cvar_s, 60 / 1.5)

    def test_unseen_service_variant_cannot_choose_a_different_policy_in_advance(self):
        groups = {g: {p: {"same-task": Outcome(s, True)} for p, s in times.items()}
                  for g, times in {"fast": {"wait": 50, "batch": 20, "overlap": 40},
                                   "slow": {"wait": 50, "batch": 80, "overlap": 40}}.items()}
        selected, details, _ = choose(groups, fallback="wait", legal=tuple(groups["fast"]),
                                      deadline=100, min_gain=1, max_success_loss=0)
        self.assertEqual(selected, "overlap")
        self.assertEqual(details["batch"]["gain_lower_s"], -30)

    def test_mean_time_gain_does_not_override_required_success(self):
        groups = {"g": {"wait": {"a": Outcome(95, True), "b": Outcome(95, True)},
                        "batch": {"a": Outcome(10, True), "b": Outcome(10, False)}}}
        selected, details, _ = choose(groups, fallback="wait", legal=("wait", "batch"),
                                      deadline=100, min_gain=1, max_success_loss=0)
        self.assertEqual(selected, "wait")
        self.assertGreater(details["batch"]["gain_lower_s"], 0)
        self.assertFalse(details["batch"]["eligible"])

    def test_incomplete_counterfactual_group_is_rejected(self):
        groups = {"g": {"wait": {"a": Outcome(20, True)}, "batch": {"b": Outcome(18, True)}}}
        with self.assertRaisesRegex(ValueError, "paired scenario"):
            choose(groups, fallback="wait", legal=("wait", "batch"),
                   deadline=100, min_gain=1, max_success_loss=0)
