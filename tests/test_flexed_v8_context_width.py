"""Use only the prior images and the current camera at the decision."""
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.attachments import ordinary_width
from research.flexed_v8.detail_pair import live_support,select
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_after_receipt import delay_leg
from scripts.flexed_v8_mobile_view import first_detail
import test_flexed_v8_detail_route as prior


def pose(i,x,yaw=0.):
    return dict(image_id="onboard_%04d"%i,position=dict(x=x,y=0.,z=0.),yaw=yaw)


class Inputs(TestCase):
    def test_anchor_and_latest_and_untrimmed_history(self):
        v=pose(0,0)
        a,b,c=pose(1,1),pose(2,2),pose(3,3)
        self.assertEqual(ordinary_width([a,b,c],v),3)
        self.assertEqual(ordinary_width([a,pose(2,2,4),c],v),4)
        self.assertEqual(ordinary_width([a,pose(2,3),c],v),4)
        for history in ([],[b,c],[a,a,c],[a,pose(2,float("nan"))],[a,{}],
                        [pose(i,1) for i in range(1,14)],None):
            self.assertIsNone(ordinary_width(history,v))

    def test_unsupported_width_never_borrows_or_drops_a_reserve(self):
        h=prior.OnlineEvidence().histories()
        opt=read("config/flexed_v8_pressure_07.json")["policy"]
        s=State(prior.SITES,{k:k in ("S1","S4") for k in prior.SITES},"D4",0.,520.,9,3,220.)
        def pick(images):
            c=Costs(prior.POSES,h)
            c.travel=lambda a,b:3.2
            return select(replace(s,images=images),c,opt,"flexed",via="S2")
        self.assertEqual(pick(3)["selected"],"combine")
        self.assertEqual(pick(4)["why"],"no-ordinary-support")
        self.assertEqual(pick(None)["why"],"unknown-single-context")
        for r in h["read_pairs"]:
            r["images"]=[4,3]
        self.assertEqual(pick(3)["selected"],"single")
        self.assertEqual(pick(4)["selected"],"combine")
        self.assertFalse(live_support(h,4)["supported"])
        self.assertTrue(live_support(h,4,first_images=4)["supported"])
        a=replace(s,at="D2",facts={k:k in ("S1","S2") for k in prior.SITES},images=None,sends=5)
        result=select(a,Costs(prior.POSES,h),opt,"flexed")
        self.assertEqual(result["why"],"joint-continuation")
        self.assertNotIn("value",result)

    def test_charge_only_actual_overlap_and_display_reached_poses(self):
        a=[(0.,2.,"move","D3"),(3.,7.,"move","D1")]
        for t,stage in ((3.,"after"),(5.,"flying"),(7.,"arrived")):
            self.assertEqual(first_detail(a,["D3","D1"],2.,t,{("D1",7.)}),("D1",stage))
        self.assertEqual(first_detail(a,["D1"],2.,4.,set()),(None,None))
        self.assertEqual(delay_leg(3.,7.,5.),2.)
        self.assertEqual(delay_leg(3.,7.,8.),4.)
        with self.assertRaises(ValueError):
            delay_leg(3.,7.,3.)
