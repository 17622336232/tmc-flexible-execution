"""Public checks for the recorded plan, the request and the resulting evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from contextlib import redirect_stdout
from io import StringIO

from scripts.flexed_v8_cohort_report import GROUPS,PUBLIC,check_public,save_table,report


class ContinuationAccounting(TestCase):
    def setUp(self):
        with redirect_stdout(StringIO()):
            self.rows=check_public(PUBLIC)
        self.assertEqual(len(self.rows),4*len(GROUPS))

    def reject(self,rows):
        with TemporaryDirectory() as d:
            path=Path(d)/"public.csv"
            save_table(path,rows)
            with redirect_stdout(StringIO()),self.assertRaises(ValueError):
                check_public(path)

    def test_all_groups_stay_and_failure_uses_the_registered_cap(self):
        x=report(self.rows)["all_tasks"]
        self.assertEqual(len(x["groups"]),len(GROUPS))
        for r in self.rows:
            if r["passed"]=="False":
                self.assertIn(r["group"],x["arms"][r["method"]]["failures"])
                self.assertNotIn(r["group"],x["shared"])
                self.assertEqual(float(r["restricted_s"]),float(r["cap_s"]))
        self.reject(self.rows[:-1])
        self.reject(self.rows[4:])
        self.reject(self.rows+[self.rows[0]])

    def test_cannot_invent_authority_or_a_successful_change(self):
        r=next(v for v in self.rows if v["method"]=="flexed" and v["selection"]=="kept")
        for item in (dict(first_group_grant=False),dict(first_group_requested=False),dict(selection="changed"),
                     dict(whole_adopted=True),dict(adopted_detail=-1),dict(same_next_goal=99),
                     dict(candidate_gain_seconds=10),dict(first_plan="free text"),dict(later_wait_s=999)):
            with self.subTest(item=item):
                self.reject([dict(v,**item) if v is r else v for v in self.rows])

    def test_grouped_request_alone_is_not_material_adoption(self):
        eligible=[v for v in self.rows if v["whole_request"]=="whole_read" and v["whole_adopted"]=="False"]
        self.assertTrue(eligible)
        for r in eligible:
            self.reject([dict(v,whole_request="no_whole",whole_adopted="True")
                         if v is r else v for v in self.rows])

class FollowUpAccounting(TestCase):
    def test_typed_reading_and_action_are_different_outcomes(self):
        from scripts.flexed_v8_cohort_report import FOLLOW_TABLE
        with redirect_stdout(StringIO()):
            rows=check_public(FOLLOW_TABLE,follow_up=True)
        self.assertEqual(len(rows),16)
        status=report(rows)
        self.assertEqual(status["all_tasks"]["arms"]["typefly"]["timeouts"],2)
        self.assertEqual(status["all_tasks"]["arms"]["flexed"]["pass_count"],4)
        primary=[v for v in rows if v["method"]=="flexed"]
        self.assertEqual(sum(int(v["stage_reads"]) for v in primary),1)
        self.assertEqual(sum(int(v["stage_followed"]) for v in primary),0)
        for key,value in [("stage_followed","5"),("direct_leg_evaluations","99"),("delegation","bad")]:
            old=primary[0]
            bad=[dict(v,**{key:value}) if v is old else v for v in rows]
            with TemporaryDirectory() as d:
                path=Path(d)/"check.csv"
                save_table(path,bad)
                with redirect_stdout(StringIO()),self.assertRaises(ValueError):
                    check_public(path,follow_up=True)
