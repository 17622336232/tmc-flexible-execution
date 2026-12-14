"""Public tests. No private pictures, output labels or inference calls."""
from dataclasses import replace
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import pending_evidence as p,leg_transfer
from research.flexed_v8.inbound import hops
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_attached_controls import CONFIG,run,revocations
from scripts.flexed_v8_leg_support import errors
from scripts.flexed_v8_pending_coverage import matched_times
from test_flexed_v8_many_released import evidence
from test_flexed_v8_survey_loop import SITES,POSES

OPT=dict(read(CONFIG)["policy"],compute_ms=80)
S=State(SITES,{k:k in ("S5","S6") for k in SITES},"D5",0.,650.,7,3,180.)


def history():
    h=evidence()
    h["release_routes"]["6"]["D5>H"]=dict(groups=3,min=12.,max=13.)
    h["released_detail_pairs"]=[dict(group=i,ok=True,duration=5.+i*.2) for i in range(6)]
    return h


class Attached(TestCase):
    def test_joint_reserve_includes_all_three_repairs(self):
        value=p.reserve(S,OPT)
        self.assertEqual((value["seconds"],value["motion"],value["sends"]),(344.25,76,5))
        for key in ("seconds","motion","sends"):
            attr={"seconds":"remaining","motion":"motion_left","sends":"sends"}[key]
            x=value[key]-(1 if key=="sends" else 0)
            self.assertFalse(p.reserve(replace(S,**{attr:x}),OPT)["ok"])
        for a in SITES:
            for b in SITES:
                if a==b:
                    continue
                left={"D"+a[1:],"D"+b[1:]}
                z=replace(S,facts={t:t in (a,b) for t in SITES},at="D"+a[1:],motion_left=240.)
                q=p.reserve(z,OPT)
                for seq in product(left,repeat=3):
                    count=sum(hops(x,y) for x,y in zip((z.at,)+seq,seq))
                    self.assertLessEqual(count*9+22,q["motion"])
        paid=p.reserve(replace(S,age=3.),OPT,paid=True)
        self.assertEqual((paid["sends"],paid["seconds"]),(4,341.25))
        for change in (dict(age=48.),dict(shutter=False),dict(facts=dict(S.facts,S5=False)),
                       dict(facts=dict(S.facts,S1=None)),dict(remaining=float("nan"))):
            self.assertFalse(p.reserve(replace(S,**change),OPT,paid=True)["ok"])

    def test_censoring_and_adverse_outcome(self):
        h=history()
        val=lambda s,h,opt=OPT:p.price(s,"D6",Costs(POSES,h),opt)
        self.assertGreater(val(S,h)["gain_s"],OPT["margin"])
        self.assertEqual(val(replace(S,age=5.21),h)["live"],4)
        self.assertNotIn("gain_s",val(replace(S,age=5.6),h))
        self.assertNotIn("gain_s",val(S,dict(h,released_detail_pairs=h["released_detail_pairs"]*2)))
        self.assertLess(val(S,h,dict(OPT,attached_extra_risk=.01))["gain_s"],0)
        for v in h["released_detail_pairs"][:3]:
            v["ok"]=False
        self.assertLess(val(S,h)["gain_s"],0)

    def test_revoke_in_the_middle_of_a_repair(self):
        intact,owed,order=revocations()
        # Both fields were originally omitted. A later ordinary record
        # cannot reuse the one-shot permission from that pair.
        self.assertEqual(intact["action"],dict(type="record"))
        self.assertEqual(intact["remaining"],["D6"])
        for row in (owed,order):
            self.assertEqual(row["action"],dict(type="record"))
            self.assertFalse(row["auto_remaining"])
            self.assertEqual(row["remaining"],["D6"])
            self.assertTrue(row["may_visit"])
        self.assertFalse(any(v["may_home"] for v in (intact,owed,order)))

    def test_identical_explicit_questions_and_different_movements(self):
        h=history()
        early=run(h,4,mode="advance",delay=.07)
        held=run(h,4,delay=.07)
        self.assertTrue(all(v["complete"] and v["found"] for v in (early,held)))
        self.assertEqual(early["questions"],held["questions"])
        self.assertFalse(early["held"])
        self.assertTrue(held["held"])
        self.assertEqual(early["route"][-3:],["D5","D6","H"])
        self.assertEqual(held["route"][-2:],["D5","H"])
        recovery=run(h,4,("previous",),delay=.07)
        self.assertTrue(recovery["complete"] and recovery["held"])
        self.assertEqual(recovery["questions"][-1],["D6"])
        self.assertTrue(any(x.get("remaining")==["D6"] for x in recovery["actions"]))
        self.assertFalse(run(h,4,case="withdraw",delay=.07)["found"])

    def test_bad_source_does_not_create_a_pair(self):
        original=p.bound
        for field,replacement in (("epoch","expired"),("camera_begin",-1),("position",dict(x=91.,y=1.,z=0.))):
            def wrong(r,name,entry):
                photo=original(r,name,entry)
                if photo and name.startswith("onboard_lag") and photo["key"]=="D6":
                    return dict(photo,**{field:replacement})
                return photo
            with patch.object(p,"bound",wrong):
                result=run(history(),4,delay=.06)
                self.assertFalse(result["found"] or result["held"])
                self.assertTrue(result["complete"])

    def test_only_supported_translations(self):
        h=history()
        h["legs"].extend(dict(returning=False,meters=d,seconds=d+1.6) for d in (4.1,2.2) for _ in range(6))
        routes=h["release_routes"]["6"]
        routes["D6>D3"]=dict(n=6,groups=2,min=9.4,max=9.85)
        def calc(h,a="D4",b="D1"):
            return leg_transfer.estimate(a,b,SITES,POSES,h,OPT)
        v=calc(h)
        self.assertEqual(v["via"],["D4","S2","D1"])
        self.assertGreaterEqual(v["stress_s"],v["via_s"]+.5)
        self.assertIsNone(calc(h,"D1","D4")["stress_s"])
        self.assertIsNone(calc(h,"D4","H"))
        routes["D6>D3"]["groups"]=1
        self.assertIsNone(calc(h)["stress_s"])
        routes["D4>D1"]=dict(failed=1)
        self.assertIsNone(calc(h))

    def test_unknowns_and_failures_are_retained(self):
        row=dict(group="development",completed=True,actual=9.,
                 exact_max=None,travel=8.5,via=9.,shifted=None,stress=None)
        table=errors([row,dict(row,completed=False)])
        self.assertEqual(table["attempts"],2)
        self.assertEqual(table["failed"],1)
        self.assertEqual(table["predictions"]["stress"]["n"],0)
        self.assertEqual(table["predictions"]["travel"]["short"],1)
        self.assertEqual(matched_times(dict(reason="failed"),{},None,None)["why"],"uncompleted")
