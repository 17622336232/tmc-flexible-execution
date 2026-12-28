"""Checks for the offline report independent of model and flight software."""
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch
from scripts import flexed_v8_offline as report


class PublicEvidence(TestCase):
    def test_history_eligibility_does_not_imply_a_choice(self):
        initial = dict(historical=True,training_source="past",changed=False,selected="each")
        initial.update({k:dict(ok=True) for k in ("reference","proof","stream")})
        row = dict(initial=initial,observed=[["S1"]])
        self.assertEqual(report.panel.opening_status(row), (True, False, False))
        self.assertRaises(ValueError,report.panel.approved_80,row)
        initial.update(changed=True,selected="together")
        self.assertEqual(report.panel.opening_status(row), (True, True, False))
        self.assertRaises(ValueError,report.panel.approved_80,row)
        row["observed"] = [["S1","S2","S3","S4"]]
        self.assertEqual(report.panel.approved_80(row),1)

    def test_paired_cost_bound_remains_a_diagnostic(self):
        data = report.panel.read_panel()
        bounds = list(report.panel.upper(data,"flexed"))
        self.assertEqual(len(bounds),8)
        self.assertLessEqual(bounds[0]["max_saving_s"],.02)
        self.assertFalse(bounds[0]["lower_than_return_sr"])
        for n in bounds[1:]:
            allowed = any(v["eligible"] for v in data if v["task"] == n["task"])
            if not allowed:
                self.assertEqual(n["max_saving_s"],0)

    def test_fatal_shocks_keep_the_original_failure(self):
        r = dict(weight=1,flexed_passed=1,flexed_cost=100,flexed_calls=2)
        law = report.panel.pressure
        self.assertEqual(law([r],"flexed",0.),(1.,100.))
        self.assertEqual(law([r],"flexed",1.),(0.,720.))
        self.assertEqual(law([r],"flexed",.5),(.25,565.))
        self.assertEqual(law([r],"flexed",.5,shared=True),(.5,410.))
        self.assertEqual(law([dict(r,flexed_passed=0)],"flexed",0.),(0.,720.))
        self.assertRaises(ValueError,law,[r],"flexed",-.1)

    def test_symmetric_risk_can_reverse_the_order(self):
        data = report.panel.read_panel()
        def gap(risk,shared=False):
            def avg(m):
                return report.panel.pressure(data,m,risk,shared=shared)[1]
            return avg("flexed") - avg("srdrone")
        self.assertLess(gap(0.),0.)
        self.assertGreater(gap(.001),0.)
        self.assertLess(gap(.001,shared=True),0.)

    def test_works_without_private_archive(self):
        with patch.object(report, "census", side_effect=AssertionError("private read")), \
                redirect_stdout(StringIO()) as output:
            real, role, extra = report.verify()
            report.show(real, role, extra)
        self.assertIn("490", output.getvalue())
        self.assertEqual(sum(int(r["positions"]) for r in real), 68)
        self.assertEqual(sum(int(r["attempts"]) for r in real), 341)
        self.assertEqual(sum(int(r["passed"]) for r in real if r["version"] == "mission-03"), 9)
        self.assertEqual(role["all", 0, "flexed"]["grouped"], "80")
        self.assertLess(float(extra[0,"srdrone"]["return_s"]), float(role["all",0,"flexed"]["total_s"]))

    def test_changed_group_or_weight(self):
        original = report.table("ROLE_RESULTS")
        def check(rows):
            return report.totals(rows, (*report.METHODS, "ideal"))
        for rows in (original[1:], original+[original[1]], [original[1], *original[1:]]):
            self.assertRaises(ValueError, check, rows)
        for key, value in (("success","489"),("total_s","54"),("wait","nan"),
                           ("calls","-1"),("grouped","490"),("algorithm_ms","0")):
            self.assertRaises(ValueError, check, [dict(original[0], **{key:value}), *original[1:]])

    def test_unchanged_comparator_accounting(self):
        ordinary = report.table("ORDINAL_RESULTS")
        limited = report.table("ROLE_RESULTS")
        pairs = report.table("PEER_ORDER")
        for key, value in (("return_s","52"),("replaceable","491"),("less_ideal_s","-2")):
            altered = [dict(pairs[0], **{key:value}), *pairs[1:]]
            self.assertRaises(ValueError, report.comparison, limited, ordinary, altered)

    def test_preserve_unsuccessful_calibration(self):
        panels = report.table("SPLIT_READS")
        ready = report.split_evidence(panels)
        self.assertEqual(ready["blocked"], {66,82})
        self.assertEqual(ready["cracked"], {63,78,85})
        self.assertRaises(ValueError, report.split_evidence, panels[:-1])
        self.assertRaises(ValueError, report.split_evidence, panels+[panels[17]])
        self.assertRaises(ValueError, report.split_evidence,
                          [dict(panels[0], width="4"), *panels[1:]])

    def test_reject_service_usage_or_relaxed_gate(self):
        read = report.table
        for key, edit in (("ROLE_WALL",dict(requests="1")),("ROLE_ADMISSION",dict(selected="survey")),
                          ("OFFLINE_COVERAGE", dict(overlap="1"))):
            def corrupt(name, folder):
                rows = read(name, folder)
                if name == key:
                    rows[0].update(edit)
                return rows
            with patch.object(report,"table",side_effect=corrupt), redirect_stdout(StringIO()):
                self.assertRaises(ValueError, report.verify)
