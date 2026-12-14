"""Exercise real controller hooks using local deterministic test data only."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.detail_pair import witness,select
from research.flexed_v8.detail_route import cover
from research.flexed_v8.frontier_batches import resumed,catalogue
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_detail_route_lab import exercise
from scripts.flexed_v8_mobile_prior import settled_turn
from scripts.flexed_v8_turn_boundary import check
from test_flexed_v8_return_join import history
from test_flexed_v8_survey_loop import POSES,SITES

OPT=read("config/flexed_v8_mobile_19.json")["policy"]


class Integrated(TestCase):
    def test_same_pair_both_legs_and_denial_with_real_return(self):
        h=history()
        for position in (1,3):
            for case in ("live","no-grant","immediate","cancel-order","cancel-owed",
                         "cancel-pair","revoke-order","revoke-owed","revoke-pair"):
                q=exercise(h,OPT,case,first=position)
                self.assertTrue(q["complete"] and not q["violation"],q)
                self.assertEqual(q["paired"],case=="live" or case.startswith("revoke-"))
                if case.startswith("revoke-"):
                    self.assertEqual(q["after_withdrawal"],"D%d"%position)
                    self.assertIn("fresh",q["actions"])
                if q["paired"] and position==1:
                    self.assertEqual(len(q["rejected"]),7)
        q=exercise(h,OPT,"second-denied")
        self.assertTrue(q["complete"] and not q["paired"])
        self.assertEqual(q["paths"],[dict(step=4,via="S2",restored=True)])
        self.assertEqual(q["questions"][-2:],[["D4"],["D1"]])
        self.assertEqual(q["blocked"],["S2"])
        self.assertEqual(len(q["rejected"]),7)
        far=exercise(h,OPT,"live",first=1,last=6)
        self.assertFalse(far["paired"])

    def test_joint_refusal_instead_of_unfunded_return(self):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,444.,5,3,167.)
        self.assertTrue(witness(s,(("D4","D1"),),OPT)["ok"])
        self.assertEqual(cover(s,"S2",OPT)["why"],"requests")
        p=replace(s,sends=6)
        q=cover(p,"S2",OPT)
        self.assertTrue(q["ok"])
        self.assertEqual((q["seconds"],q["motion"],q["sends"]),(443.,166.,6))
        for st in (replace(p,remaining=q["seconds"]),replace(p,motion_left=q["motion"]),
                   replace(p,facts=dict(p.facts,S4=False)),replace(p,age=.1),
                   replace(p,remaining=float("nan"))):
            self.assertFalse(cover(st,"S2",OPT)["ok"])
        self.assertFalse(cover(p,"S5",OPT)["ok"])

    def test_the_via_caps_first_question_overlap(self):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,520.,9,3,220.)
        h=history()
        h.update(released_detail_pairs=[dict(group=i,duration=6.,ok=True) for i in range(6)],
             mobile=[dict(block=str(i)+"/common",role="D",n=3,status="complete",duration=5.5)
                     for i in range(6) for _ in range(2)])
        c=Costs(POSES,h)
        c.travel=lambda a,b:3.2 if b=="S2" else 9.
        c.shots=[.4]
        before=select(s,c,OPT,"flexed")
        after=select(s,c,OPT,"flexed",via="S2")
        self.assertEqual((before["selected"],after["selected"]),("single","combine"))
        self.assertEqual(after["proof"],before["proof"])
        self.assertAlmostEqual(after["value"]["body_s"],3.2)
        self.assertFalse(after["value"]["includes_shutter"])
        self.assertTrue(before["value"]["includes_shutter"])

    def test_survey_resumptions_bill_the_actual_photos(self):
        s=State(SITES,dict(S1=True,S2=False,S3=False,D1="read"),"S4",0,640.,9,3,179.)
        old,=[q for q in catalogue(s,OPT) if list(map(len,q["packets"]))==[3]]
        for n,res,delta in ((0,[],6.25),(1,[],0.),(1,["S4"],-6.25),(2,["S4","S5"],-27.75)):
            p,=resumed(s,OPT,SITES[3:],n,res)
            self.assertAlmostEqual(p["seconds"],old["seconds"]+delta)
            self.assertEqual(p["motion"],old["motion"]-9*int(n==2))
            self.assertFalse(resumed(replace(s,remaining=p["seconds"]),OPT,SITES[3:],n,res))
        for n,res in ((0,["S4"]),(1,["S5"]),(2,["S5"]),(2,["S4"]),(3,[])):
            self.assertFalse(resumed(s,OPT,SITES[3:],n,res))
        for stop,n in (("held-first",0),("move-S5",1),("move-S6",2)):
            r=check(history(),stop,"urgent",fix=True,reprice=True)
            self.assertTrue(r["complete"] and not r["violation"])
            self.assertEqual(r["recovery_verified"],{4:n})
            self.assertEqual(len(r["rejected"]),12)

    def test_no_foreknowledge_of_returned_classification(self):
        row=dict(facts=dict(cracked=True),object_id="S6",evidence_image_id="first")
        q=dict(input=dict(geometry=dict(station="S6")),output=dict(records=[row],action=dict(type="record")))
        receipt=dict(conflict=[],violations=[],accepted=["S6"],remaining=["D6"],source_ids=["first"])
        data=dict(geometry=dict(station="S6"),current_image_id="second",records=[row])
        self.assertTrue(settled_turn(data,q,receipt))
        for key,value in (("conflict",["S6"]),("violations",[1]),("source_ids",[]),
                          ("remaining",["S6"]),("accepted",[])):
            self.assertFalse(settled_turn(data,q,dict(receipt,**{key:value})))
        for extra in (dict(records=[]),dict(current_image_id="first"),dict(pending_recheck={"station":"S6"})):
            self.assertFalse(settled_turn(dict(data,**extra),q,receipt))
        copy=deepcopy(q)
        copy["output"]["action"]["type"]="observe"
        self.assertFalse(settled_turn(data,copy,receipt))
