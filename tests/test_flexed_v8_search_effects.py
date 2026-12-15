"""Causal checks for estimated clocks. No online labels or real grants."""
from dataclasses import replace
from itertools import permutations
from statistics import median
from unittest import TestCase

from research.flexed_v8.decision_clocks import stopping_costs
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import State,Costs,select
from research.flexed_v8.search_effects import EventClock,Permissions,paths
from scripts.flexed_v8_search_effects import contrasts
from test_flexed_v8_target import CASES,SITES,clocks,MAP

POL=CASES[0]["policy"]
YES=Permissions(True,True,True)
TIME=EventClock(6.,(6.,)*4,(6.,)*4,6.)


def model(scene="campus",home=None):
    return dict(stations(scene,4),H=home or MAP["H"])


class Controlled(TestCase):
    def test_same_service_no_label_advantage(self):
        for scene in ("campus","warehouse"):
            poses=model(scene)
            h=clocks()
            for order in (SITES,SITES[::-1],("S2","S1","S4","S3")):
                grid=contrasts(order,poses,h,POL,TIME)
                for i in range(4):
                    ref=grid["ordinary"][i]
                    self.assertTrue(ref["completed"])
                    self.assertEqual(ref["calls"],i+2)
                    self.assertEqual(ref,dict(grid["reading"][i],read_only=False))
                    self.assertEqual(grid["advance"][i],dict(grid["reading_advance"][i],read_only=False))
                    self.assertEqual(grid["uncertain"][i],dict(grid["reading_uncertain"][i],read_only=False))
                    self.assertAlmostEqual(grid["extra_submit"][i]["restricted_s"]-ref["restricted_s"],
                                           6.+median(h["photos"]))

    def test_joint_future_not_needed_to_pick_first_hop(self):
        poses=model()
        h=clocks()
        for mode in ("registered","uncertain"):
            for order in (SITES,SITES[::-1]):
                def case(services):
                    return paths(order,poses,h,POL,replace(TIME,ordinary=services),YES,
                                 mode=mode,service="control")
                a=case((6.,)*4)
                b=case((6.,45.,5.,5.))
                c=case((9.,6.,6.,6.))
                self.assertEqual(a[0],b[0])
                self.assertEqual(a[0]["committed"],c[0]["committed"])
                self.assertEqual([v["completed"] for v in b],[True,False,False,False])
                self.assertTrue(all(v["restricted_s"]==720. for v in b[1:]))
                self.assertEqual(a[0]["committed"],tuple(i for i in a[3]["committed"] if i==0))
                self.assertLessEqual(a[0]["overlap_s"],6.)

    def test_three_grants_are_separate(self):
        poses=model()
        h=clocks()
        slow=replace(TIME,ordinary=(9.,)*4)
        def run(grant,**kw):
            return paths(SITES,poses,h,POL,slow,grant,mode="registered",service="read",**kw)
        off=run(Permissions(False,False,False))
        active=run(Permissions(False,True,False))
        for i,(base,short) in enumerate(zip(off,active)):
            self.assertAlmostEqual(base["restricted_s"]-short["restricted_s"],3.*(i+1))
            self.assertFalse(base["committed"])
            self.assertEqual(base["calls"],i+3)
            self.assertTrue(short["terminal"])
        self.assertFalse(any(q["completed"] for q in run(YES,limit=1)))
        self.assertFalse(any(q["completed"] for q in run(YES,budget=2.)))
        self.assertFalse(any(q["completed"] for q in run(YES,deadline=2.)))
        self.assertFalse(any(q["committed"] for q in run(YES,limit=2)))
        with self.assertRaises(ValueError):
            run(Permissions(1,False,True))
        with self.assertRaises(ValueError):
            paths(SITES,poses,h,POL,replace(TIME,reading=(6.,)),YES,mode="off",service="read")

    def test_extra_flight_changes_where_return_starts(self):
        poses=model()
        h=clocks()
        p=Costs(poses,h)
        normal=paths(SITES,poses,h,POL,TIME,YES,mode="off",service="control")
        adaptive=paths(SITES,poses,h,POL,TIME,YES,mode="registered",service="control")
        first=adaptive[0]
        self.assertGreater(first["unused_hop_s"],0.)
        self.assertAlmostEqual(first["overlap_s"],first["unused_hop_s"])
        self.assertAlmostEqual(first["restricted_s"]-normal[0]["restricted_s"],
                               p.travel("S2","H")-p.travel("S1","H"))
        self.assertGreater(first["restricted_s"],normal[0]["restricted_s"])
        self.assertLess(adaptive[-1]["restricted_s"],normal[-1]["restricted_s"])

    def test_bound_requires_both_outcomes_and_keeps_the_same_reserve(self):
        policy=dict(POL,single_target=True,single_pass_camera=True)
        support=clocks()
        for scene in ("warehouse","campus"):
            costs=Costs(model(scene),support)
            for order in permutations(SITES):
                s=State(order,{},order[0],.01,680.,12,2,215.,verified_finish=True,collective_tails=((),))
                old=select(s,costs,policy)
                protected=select(s,costs,dict(policy,unknown_position=True))
                self.assertEqual(protected["proof"],old["proof"])
                if "endpoint_scores" not in protected:
                    self.assertEqual(protected["selected"],"wait")
                    continue
                flags=protected["endpoint_scores"]
                self.assertEqual(old["scores"],protected["blind_comparison"])
                self.assertEqual(protected["selected"]!="wait",all(t["accepted"] for t in flags.values()))
                if protected["selected"]!="wait":
                    for n in range(11):
                        self.assertGreater(n/10*flags["hit"]["gain_s"]+(1-n/10)*flags["miss"]["gain_s"],
                                           policy["margin"])
        # For a target that can be identified early, the cheapest stopping
        # point is a lower bound, not the expected cost under a uniform draw.
        for row in ([6.]*4,[2.,20.,4.,10.]):
            args=(SITES,[dict(series=[row])],[4.,3.,2.],[5.,4.,3.,2.])
            self.assertLessEqual(next(stopping_costs(*args,unknown=True)),next(stopping_costs(*args)))
