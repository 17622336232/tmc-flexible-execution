"""Public, no-model checks on the relative-clock and authority tables."""
from csv import DictReader
from pathlib import Path
from unittest import TestCase

from scripts.flexed_v8_completion_delta import COHORTS,contrast
from scripts.flexed_v8_discovery_trace import opportunities
from scripts.flexed_v8_flight_clocks import (
    load,validate,check_cpu,percentiles,FORECAST_GROUPS)
from scripts.flexed_v8_material_protocol import trial
from scripts.flexed_v8_results_view import build


def table(k):
    with Path("docs/FLEXED_V8_"+k+".csv").open(newline="") as f:
        return list(DictReader(f))


class OutputTests(TestCase):
    def test_public_timings(self):
        spans,flights=load()
        self.assertEqual((len(spans),len(flights)),(308,16))
        self.assertEqual(sum(x["kind"]=="model" for x in spans),91)
        self.assertEqual(sum(x["role"]=="failed" for x in spans),2)
        self.assertEqual(sum(x["passed"]=="True" for x in flights),13)
        self.assertEqual(sum(x["strict_use"]=="True" for x in table("FORECAST_MOVES")),16)
        self.assertEqual(sum(x["dispatched"]=="True" for x in table("FORECAST_MOVES")),18)
        cpu=table("FORECAST_CPU")
        check_cpu(cpu,flights)
        q=percentiles(cpu)
        self.assertEqual((q["count"],q["late"]),(75,0))
        self.assertLess(q["maximum"],40)
        broken=[dict(r) for r in spans]
        broken[0]["end"]=broken[0]["start"]
        with self.assertRaises(ValueError):
            validate(broken,flights)
        self.assertIn("下图显示实际经历",build(spans,flights,table("FORECAST_MOVES"),table("LOCAL_MATERIAL")))

    def test_observation_permissions_are_not_flight_or_success(self):
        no_answer={}
        self.assertEqual(opportunities(trial(62),"S1",no_answer),{"P","G"})
        self.assertEqual(opportunities(trial(65),"S1",no_answer),{"G"})
        self.assertEqual(opportunities(trial(65),"S4",{k:{"box_count":2} for k in ("S1","S2","S3")}),set())
        rows=[r for r in table("DISCOVERY_TRACE") if int(r["group"]) in FORECAST_GROUPS]
        self.assertEqual([sum(int(r[k]) for r in rows) for k in
                          ("surveys","three_comparable","P_available","P_issued","P_strict_use",
                           "G_available","G_issued","G_strict_use")],[16,11,12,3,1,14,12,12])
        local=[r for r in table("LOCAL_MATERIAL") if int(r["group"]) in FORECAST_GROUPS]
        self.assertEqual(len(local),3)
        self.assertEqual([int(r["attachments"]) for r in local],[1,0,0])
        self.assertGreater(float(local[0]["photo_minus_verdict_s"]),0.)
        self.assertLess(float(local[1]["photo_minus_verdict_s"]),0.)
        self.assertEqual(local[2]["photo"],"False")

    def test_contrasts(self):
        rows=list(contrast([c for c in COHORTS if c[2]=="forecast-01"]))
        self.assertEqual([{k:str(v) for k,v in x.items()} for x in rows],table("FORECAST_DELTAS"))
        self.assertEqual(len(rows),12)
        self.assertEqual(sum(r["paired"] for r in rows),9)

    def test_comparison_without_other_flights(self):
        rows=table("MOTION_SUPPORT")
        self.assertEqual(len(rows),190)
        def gap(g,alt,source):
            a=[r for r in rows if (r["group"],r["at"],r["alternative"],r["clocks"])==
               (str(g),"S4",alt,source)]
            self.assertEqual(len(a),1)
            return a[0]["difference_s"]
        self.assertAlmostEqual(float(gap(62,"W","all")),float(gap(62,"W","flexed-only")),places=4)
        self.assertFalse(gap(63,"W","no-srdrone"))
        self.assertFalse(gap(63,"G-defer","no-srdrone"))
        self.assertFalse(gap(62,"G-defer-known","all"))
        self.assertTrue(all(bool(r["difference_s"])==(r["status"]=="conditional") for r in rows))
        replay=table("MATCHED_EVIDENCE")
        self.assertTrue(all(bool(r["elapsed"])==(r["status"]=="conditional") for r in replay))
        self.assertFalse(any(r["elapsed"] and r["online_pass"]!="True" for r in replay))
