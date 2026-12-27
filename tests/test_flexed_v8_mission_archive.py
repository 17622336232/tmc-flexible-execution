"""Checks that require only the published aggregate tables."""
from csv import DictReader
from pathlib import Path
import unittest

from scripts.flexed_v8_mission_outage import (verify_state,confirmed)
from scripts.flexed_v8_mission_protocol import PLACES,study
from scripts.flexed_v8_joint_report import verify
from scripts.flexed_v8_mission_results import COHORT,TASKS
from scripts.flexed_v8_mobile_resume import admissible


def table(k):
    return Path("docs/FLEXED_V8_MISSION_"+k+".csv")


def records(k):
    with table(k).open(encoding="utf8") as f:
        return list(DictReader(f))


class TestMissionArchive(unittest.TestCase):
    def test_review_never_advances_a_partial_position(self):
        previous=[(i,m,"sealed",int(r["dispatched"]))
                  for i in PLACES for m in study(i)["order"] for r in records("METRICS")
                  if r["method"]==m and r["group"]==study(i)["id"]]
        self.assertEqual(len(previous),12)
        verify_state(previous[:-1]+[(97,"typefly","new",0)])
        for stage,used in (("active",1),("sealed",6)):
            with self.assertRaises(ValueError):
                verify_state(previous[:-1]+[(97,"typefly",stage,used)])
        self.assertFalse(admissible([2,4,5],"checked","checked"))
        with self.assertRaises(ValueError):
            confirmed({"prefix":"not-reviewed"},1.,10.,"none")

    def test_drive_and_wait(self):
        arms=verify(table("METRICS"),PLACES,variant=COHORT,names=TASKS)
        calls=records("CALLS")
        self.assertEqual(len(calls),46)
        self.assertEqual(len(arms),12)
        self.assertEqual(sum(r["passed"]=="True" for r in arms),9)
        for x in arms:
            rows=[q for q in calls if (x["group"],x["method"])==(q["group"],q["method"])]
            self.assertEqual([int(q["call"]) for q in rows],list(range(1,1+int(x["dispatched"]))))
            self.assertAlmostEqual(sum(float(q["wait_s"]) for q in rows),float(x["wait_s"]),4)
            if x["passed"]!="True":
                self.assertEqual(float(x["restricted_s"]),720.)
                self.assertEqual(rows[-1]["error"],"timeout")
                self.assertFalse(rows[-1]["write_s"])
        for q in records("PAIRS"):
            if q["both"]=="True":
                self.assertAlmostEqual(float(q["time_saved"]),sum(float(q[n]) for n in
                     ("body_saved","service_saved","overlap_extra","other_saved")),4)
            else:
                self.assertFalse(q["time_saved"])

    def test_no_unseen_first_response_in_offline_results(self):
        coverage=records("COVERAGE")
        self.assertEqual(sum(int(q["run"]) for q in coverage),1440)
        self.assertEqual([q["new_layout"] for q in coverage if q["missing_first"]],["97"])
        self.assertEqual({q["new_layout"] for q in records("TRANSFER")},{"0","95","96"})
        cross=records("SOURCE")
        self.assertEqual(sum(int(q["old"]) for q in cross),320)
        self.assertEqual(sum(int(q["new"]) for q in cross),320)
        top=[q for q in records("CROSS") if q["weight"]=="design" and q["task"]=="0" and q["clock"]=="all"]
        self.assertEqual(sum(int(q["delivered"]) for q in top),639)
        self.assertEqual(sum(int(q["rows"]) for q in top),640)
