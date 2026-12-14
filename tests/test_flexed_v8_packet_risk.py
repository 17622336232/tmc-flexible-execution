"""Pure decision tests. No images, simulator, service, or stored trials."""
from copy import deepcopy
from unittest import TestCase

from research.flexed_v8.packet_risk import counts,stress,validated
from research.flexed_v8.frontier_batches import propose
from research.flexed_v8.mobile import Costs
from test_flexed_v8_role_timing import corpus,S,OPT,POSES


def mixed():
    h=corpus()
    for n,key in ((2,"adjacent_surveys"),(3,"triple_surveys")):
        for j in range(6):
            h[key].append(dict(group=str(j),source_kind="returned-packet",sources=list(range(n)),
                duration=5.,ok=True,status="bound",binding=True,returned=True))
    return h


def deadline(row):
    row.update(status="deadline",returned=False,binding=None,ok=False,duration=45.)


class Interrupted(TestCase):
    def test_timeouts_move_into_loss_not_elapsed_forecast(self):
        h=mixed()
        deadline(h["triple_surveys"][-1])
        prior,by=validated(h,4)
        self.assertEqual(max(v["duration"] for v in prior["triple_surveys"]),7.)
        a=counts(by)
        self.assertEqual((a[0][1][3],a[0][2][3]),(6,1))
        self.assertEqual((a[0][1][2],a[0][2][2]),(6,0))
        self.assertEqual(stress((2,2,2),a)["maximum"],0.)
        self.assertAlmostEqual(stress((3,3),a)["maximum"],1-.8**2)
        self.assertEqual(h["triple_surveys"][-1]["duration"],45.)

    def test_partial_reply_stale_source_or_unaccounted_dispatch_veto(self):
        h=mixed()
        deadline(h["adjacent_surveys"][-1])
        for field,value in (("returned",True),("binding",False),("duration",44.),("duration",float("nan")),
                            ("sources",[1,1]),("group",None)):
            bad=deepcopy(h)
            bad["adjacent_surveys"][-1][field]=value
            self.assertIsNone(validated(bad,4))
        del h["triple_surveys"][-1]["binding"]
        self.assertIsNone(validated(h,4))
        h=mixed()
        h["mobile"][0].update(status="timeout",outcome=True)
        self.assertIsNone(validated(h,4))

    def test_delete_all_observations_from_each_layout_together(self):
        h=mixed()
        for r in h["triple_surveys"]:
            if "group" in r:
                r["group"]="same"
        cases=counts(validated(h,4)[1])
        self.assertFalse(stress([3,3],cases)["supported"])
        self.assertTrue(stress([2,2,2],cases)["supported"])
        self.assertRaises(ValueError,stress,[3,0],cases)
        self.assertRaises(ValueError,stress,[1],[(None,{1:8},{1:9})])

    def test_choice_is_conditional_and_preserves_nonhistorical_controls(self):
        h=mixed()
        opt=dict(OPT,ordered_services=True,symmetric_packets=True)
        def go(mode="flexed",**kw):
            return propose(S,Costs(POSES,h),dict(opt,**kw),mode,True)
        self.assertEqual(go()["selected"],"combine")
        deadline(h["adjacent_surveys"][-1])
        deadline(h["triple_surveys"][-1])
        ref=go()
        self.assertEqual(ref["selected"],"single")
        self.assertTrue(ref["estimates"])
        self.assertTrue(all(p["risk_delta"]>0 for p in ref["estimates"]))
        self.assertEqual(go("without-history")["selected"],"combine")
        self.assertEqual(go("without-history",earliest_group=True)["why"],"first-ready-group")
        self.assertEqual(go(pool_group_outages=True)["why"],"insufficient-support")
