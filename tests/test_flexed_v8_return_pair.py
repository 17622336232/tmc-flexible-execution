"""A delayed visit and the next question must be executable together."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.return_pair import decide
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_repair_loop import Answers
from test_flexed_v8_survey_loop import SITES,Row,Timeline,SURVEY,POSES,HISTORY,EXAMPLES

CONFIG=read("config/flexed_v8_mobile_12.json")
SETTINGS=dict(CONFIG,policy=dict(CONFIG["policy"],joint_return=True,compute_ms=65))
STATE=State(SITES,{"S1":False,"S2":True,"S3":False},"S4",0.,690.,10,3,220.,verified_finish=True)


def history(duration=6.):
    # One closed deadline miss contributes to failure risk. No outcome
    # and no live service time are supplied to the future controller.
    return dict(HISTORY,adjacent_surveys=[dict(q,duration=duration) for q in EXAMPLES],
        mobile=[dict(block=str(i),n=3,status="complete",role=k,duration=5.1,outcome=(k=="D" or i%3==0))
                for i in range(25) for k in ("S","D")]+[
                    dict(block="late",n=3,status="timeout",role="S",duration=45.,outcome=None)])


class Prices(TestCase):
    def test_scope_risk_and_full_tail(self):
        o=SETTINGS["policy"]
        c=Costs(POSES,history())
        a=decide(STATE,"D2",c,o)
        self.assertEqual(a["selected"],"pair-later",a)
        self.assertEqual(a["proof"]["sends"],10)
        self.assertTrue(a["single_risk_delta"]>0.)
        self.assertTrue(a["gain_s"]>.25)
        self.assertLessEqual(a["risk_delta"],0.)
        self.assertGreater(decide(STATE,"D2",c,o,additional_error=.001)["risk_delta"],0.)
        self.assertEqual(decide(STATE,"D2",c,o,additional_error=.001)["selected"],"follow")
        for change in (dict(sends=9),dict(remaining=a["proof"]["seconds"]),dict(shutter=False),
                       dict(motion_left=a["proof"]["motion"]),dict(images=4),dict(at="S5"),
                       dict(facts=dict(STATE.facts,D2="done")),dict(facts=dict(STATE.facts,S2=False))):
            self.assertEqual(decide(replace(STATE,**change),"D2",c,o)["selected"],"follow")
        self.assertEqual(decide(STATE,"D2",Costs(POSES,history(19.)),o)["selected"],"follow")
        self.assertEqual(decide(STATE,"D2",c,dict(o,compute_ms=0.))["why"],"calculation-limit")
        c.prior["adjacent_surveys"][0]["ok"]=False
        self.assertEqual(decide(STATE,"D2",c,o)["why"],"no-quality-support")

    def test_do_not_collect_another_photo_when_single_is_better(self):
        h=history(7.)
        h["mobile"]=h["mobile"][:-1]
        s=replace(STATE,facts=dict(S1=True,S2=False,S3=False))
        a=decide(s,"D1",Costs(POSES,h),SETTINGS["policy"])
        self.assertEqual(a["selected"],"single-later",a)
        self.assertGreater(a["single_gain_s"],a["gain_s"])

    def test_rebind_only_the_actual_known_anchor(self):
        from experiments.task_attack.runtime import write_json
        with TemporaryDirectory() as d:
            root=Path(d)
            b=b"departure"
            source=dict(sha256=sha256(b).hexdigest(),key="H",epoch="original",
                        ros_stamp=1.,position=dict(x=1),yaw=1.)
            robot=SimpleNamespace(root=root,epoch="original",fresh=lambda:True,
                                  flight=SimpleNamespace(frames={"raw":source}))
            pic="onboard_0001"
            write_json(root/(pic+".json"),dict(source,image_id=pic,exposure="raw"))
            (root/(pic+".jpg")).write_bytes(b)
            anchor=dict(image_id=pic,position=source["position"],yaw=1.,capture_ros=1.)
            query=dict(current_image_id="next",view_history=[anchor],recent_images=[dict(image_id="held")])
            joint=dict(query,recent_images=[anchor]+query["recent_images"])
            def attach():
                return control.bound_pair_images(robot,query,[dict(data=b"first"),dict(data=b"last")],joint)
            self.assertEqual([r["data"] for r in attach()],[b,b"first",b"last"])
            (root/(pic+".jpg")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                attach()


class WantsVisit(Answers):
    def __init__(self,variant):
        super().__init__((False,True,False,False,True,False),0,.08)
        self.scope=dict(SURVEY,on_owed="on_return")
        self.variant=variant
        self.guard=False

    def request(self,prompt,data,images):
        r=super().request(prompt,data,images)
        if self.calls==4:
            if self.variant=="revoke":
                r["work"]=dict(self.scope,on_owed="cancel")
            if self.variant=="refuse":
                self.guard=True
            r["action"]=dict(type="move",goal="D2",immediate=self.variant=="immediate")
        return r


class EndToEnd(TestCase):
    def run_one(self,variant):
        with TemporaryDirectory() as d,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            base=Path(d)
            actor=WantsVisit(variant)
            plane=Row(base/"camera")
            plane.visited={}
            def check(goal):
                if actor.guard and plane.active=="S4" and goal==plane.goals["S5"]:
                    raise ValueError("Not directly admitted")
            plane.platform.check_goal=check
            robot=control.RowRobot(plane,history(),SETTINGS,base)
            robot.costs.update=lambda *a,**kw:None
            job=control.run(robot,SETTINGS["instruction"],base,lambda *a,**kw:None,720.,
                        model=actor,trace=Timeline(base/"timing.jsonl"),method="flexed",
                        settings=SETTINGS,started=monotonic())
            report=job[0]
            self.assertEqual(report["outcome"],"accepted")
            self.assertFalse(robot.ledger.violations)
            self.assertEqual(plane.route[-1],"H")
            self.assertEqual(len(report["records"]),8)
            self.assertIn("D2",robot.ledger.facts)
            return actor.requests,lines(base/"scheduler.jsonl"),plane.route,report

    def test_one_decision_leads_to_one_real_input(self):
        calls,events,path,result=self.run_one("enabled")
        self.assertEqual([x["geometry"]["station"] for x in calls[:4]],["H","S1","S2","S3"])
        self.assertEqual(path[3:6],["S4","S5","S6"])
        self.assertEqual(len([x for x in events if x["event"]=="postponed"]),1)
        pair=calls[4]["pending_surveys"]
        self.assertEqual([item["station"] for item in pair],["S4","S5"])
        self.assertTrue({p["image_id"] for p in pair}<={r["evidence_image_id"] for r in result["records"]})
        self.assertTrue(any("asset_id" in r["facts"] and r["object_id"]=="S2" for r in result["records"]))
        self.assertEqual(sum(x["event"]=="collect-before-send" and x["step"]==5 for x in events),1)

    def test_fall_back_before_displacing_an_unavailable_option(self):
        for v in ("revoke","immediate","refuse"):
            with self.subTest(variant=v):
                calls,events,path,_=self.run_one(v)
                self.assertEqual(path[3:5],["S4","D2"])
                self.assertNotIn("pending_surveys",calls[4])
                self.assertFalse(any(e["event"]=="postponed" for e in events))
