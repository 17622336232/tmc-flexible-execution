from dataclasses import replace
from unittest import TestCase
from research.flexed_v8.frontier_batches import scope,catalogue,propose
from research.flexed_v8.mobile import Costs
from test_flexed_v8_fronts import S,OPT
from test_flexed_v8_released_order import evidence,POSES


class Late(TestCase):
    def test_only_contiguous_remaining_work(self):
        o=dict(OPT,resume_width=True)
        p=replace(S,facts=dict(S1=True),at="S2",sends=12)
        self.assertFalse(scope(p,OPT))
        self.assertTrue(scope(p,o))
        for facts,at in ((dict(S1=None),"S2"),(dict(S1=False,D1="bad"),"S2"),(dict(S1=True,D1=""),"S2"),
                         (dict(S1=False,S3=False),"S2"),(dict(S2=True),"S1"),(dict(S1=True),"S3")):
            self.assertFalse(scope(replace(S,facts=facts,at=at),o))
        trial=propose(p,Costs(POSES,evidence()),o,"without-history",True)
        self.assertEqual(trial["selected"],"combine")
        self.assertEqual(trial["target"],"S3")
        self.assertEqual([k for g in trial["proof"]["packets"] for k in g],list(S.order[1:]))
        self.assertEqual(propose(p,Costs(POSES,evidence()),o,"without-history",False)["selected"],"single")
        for used,owed in zip(catalogue(replace(p,facts=dict(p.facts,D1="ID")),o),catalogue(p,o)):
            self.assertEqual(used["sends"]+1,owed["sends"])

    def test_boundaries_hold_after_late_permission(self):
        o=dict(OPT,resume_width=True)
        p=replace(S,facts=dict(S1=False,S2=True,S3=True),at="S4")
        selected=next(v for v in catalogue(p,o) if len(v["packets"])==1)
        self.assertTrue(selected["ok"])
        for change in (dict(remaining=selected["seconds"]),dict(motion_left=selected["motion"]),
                       dict(sends=selected["sends"]-1)):
            cells=catalogue(replace(p,**change),o)
            self.assertFalse(next(v for v in cells if len(v["packets"])==1)["ok"])
