from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.mobile import Costs
from research.flexed_v8.frontier_batches import propose
from research.flexed_v8.role_timing import empirical_scenarios,robust
from test_flexed_v8_fronts import S
from test_flexed_v8_released_order import evidence,OPT,POSES


def corpus():
    h=evidence()
    h.update(ordered_fronts=[dict(count=6,status="single",group=str(i),duration=[7.]*6,credit=1.)
              for i in range(4)],
        terminal_triples=[dict(group=str(i),source="fixed",terminal=True,duration=6.,ok=True)
                        for i in range(4)])
    return h


class ClockTests(TestCase):
    def test_rule_out_pseudoreplication_and_partial_results(self):
        h=corpus()
        self.assertTrue(empirical_scenarios(S,h,4))
        for tbl in ("terminal_triples","ordered_fronts"):
            j=deepcopy(h)
            for v in j[tbl]:
                v["group"]="same"
            j[tbl]*=50
            self.assertIsNone(empirical_scenarios(S,j,4))
        h["terminal_triples"][0]["ok"]=False
        self.assertIsNone(empirical_scenarios(S,h,4))
        self.assertEqual(robust(dict(a=[0.],b=[10.],c=[10.]*50)),5.)

    def test_same_options_clock_conditioned_choice(self):
        h=corpus()
        def choose(mode="flexed",opt=None,grant=True):
            return propose(S,Costs(POSES,h),dict(OPT,ordered_services=True,**(opt or {})),mode,grant)
        p=choose()
        self.assertEqual(p["selected"],"combine")
        self.assertGreater(p["value"]["gain_s"],0.)
        self.assertTrue(p["value"]["timing_scenarios"])
        q=choose("without-history",dict(earliest_group=True))
        self.assertEqual(list(map(len,q["proof"]["packets"])),[1,3,2])
        self.assertEqual(choose("without-history",dict(earliest_group=True),False)["selected"],"single")
        self.assertEqual(choose(opt=dict(front_extra_risk=1.e-6))["selected"],"single")
        for row in h["ordered_fronts"]:
            row.update(duration=[2.]*6,credit=1.)
        self.assertEqual(choose()["selected"],"single")
        self.assertEqual(choose("without-history")["selected"],"combine")

    def test_late_grant_slices_all_paired_paths(self):
        h=corpus()
        p=propose(replace(S,at="S3",facts=dict(S1=False,S2=True),sends=11),
                   Costs(POSES,h),dict(OPT,resume_width=True,ordered_services=True),"flexed",True)
        self.assertTrue(p["estimates"])
        self.assertTrue(all(sum(r["widths"])==4 for r in p["estimates"]))
