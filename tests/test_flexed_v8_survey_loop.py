"""Six real controller turns driven by scripted receipts, without any service."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.pair_schedule import capacity,select,overlap
from research.flexed_v8.referee import read,lines
from test_flexed_v8_mobile import Flight,Replies,SOURCE,record,Timeline,MAP

CFG=read("config/flexed_v8_mobile_06.json")
OPT=dict(CFG["policy"],pair_survey=True,compute_ms=85)
SITES=tuple("S%d"%i for i in range(1,7))
SURVEY=dict(sweep=list(SITES),finish="H",detail_if="cracked",on_record="local_detail",on_finish="return_verified")
POSES={k+str(i):dict(x=2*i-7,y=y,z=1.2,yaw=1.57) for i in range(1,7)
       for k,y in (("S",-.42),("D",.55))}
POSES["H"]=MAP["H"]
EXAMPLES=[dict(case=i,sources=[i,i+1],duration=6.,ok=True) for i in range(5)]
MOBILE=[dict(block=str(i//2),role="S",outcome=False,status="complete",duration=6.,n=3)
        for i in range(16)]
HISTORY=dict(SOURCE,mobile=MOBILE,adjacent_surveys=EXAMPLES,leg_span=4.5)
S=State(SITES,dict(S1=False,S2=False),"S3",0,690.,11,3,200.,verified_finish=True)


class SurveyOptions(unittest.TestCase):
    def test_pair_is_not_an_unsafe_free_retry(self):
        price=Costs(POSES,HISTORY)
        a=select(S,price,OPT,"flexed")
        self.assertEqual(a["selected"],"combine")
        self.assertEqual(a["proof"]["sends"],11)
        self.assertEqual(a["proof"]["branches"],16)
        self.assertEqual(a["proof"]["seconds"],645.+2*(OPT["move_bound"]+OPT["check_bound"]))
        for other in (replace(S,sends=10),replace(S,remaining=644.99),replace(S,remaining=663.50),replace(S,shutter=False),
                      replace(S,at="S4"),replace(S,motion_left=5.)):
            self.assertFalse(capacity(other,OPT)["ok"])
        self.assertFalse(capacity(replace(S,facts=dict(S1=True,S2=False)),OPT)["ok"])
        after=replace(S,at="S4",sends=10,remaining=675.,age=.01)
        q=overlap(after,("S3","S4","S5"),OPT)
        self.assertEqual(q["target"],"S5")
        self.assertEqual(q["proof"]["sends"],10)
        self.assertEqual(overlap(after,("S3","S4","D3"),OPT)["selected"],"wait")
        last=replace(S,facts=dict(S1=False,S2=False,S3=True,S4=False),at="S5")
        self.assertFalse(capacity(last,OPT)["ok"])

    def test_same_candidates_different_timing_decisions(self):
        slow=Costs(POSES,dict(HISTORY,adjacent_surveys=[dict(x,duration=15.) for x in EXAMPLES]))
        self.assertEqual(select(S,slow,OPT,"flexed")["selected"],"single")
        self.assertEqual(select(S,slow,OPT,"without-history")["selected"],"combine")
        for change in (dict(mobile=[]),dict(adjacent_surveys=[]),
                       dict(adjacent_surveys=[dict(v,ok=v["case"]!=2) for v in EXAMPLES])):
            c=Costs(POSES,dict(HISTORY,**change))
            self.assertEqual(select(S,c,OPT,"flexed")["selected"],"single")
        fast=Costs(POSES,HISTORY)
        fast.feedback.extend([("S1",1.),("S2",1.)])
        self.assertEqual(select(S,fast,OPT,"flexed")["selected"],"single")


class Row(Flight):
    def __init__(self,p):
        super().__init__(p)
        self.goals=POSES
        self.until=monotonic()+720.

    def snapshot(self):
        v=POSES[self.active]
        return dict(position={k:v[k] for k in "xyz"},yaw=v["yaw"])

    def photograph(self):
        name=super().photograph()
        self.frames[name]["after"]=self.frames[name]["ros_stamp"]-.001
        return name


class Ordinary(Replies):
    def __init__(self,discard=()):
        super().__init__("flexed")
        self.request_budget.limit=14
        self.done={}
        self.discard=discard
        self.requests=[]

    def request(self,prompt,data,images):
        self.calls+=1
        if self.calls>14:
            raise AssertionError("Unaccounted request")
        self.requests.append(data)
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.11)
        if self.calls==1:
            return dict(work=SURVEY,action=dict(type="move",goal="S1"))
        current=data["geometry"]["station"]
        pair=data.get("pending_surveys")
        visible={v["station"]:v["image_id"] for v in pair} if pair else {current:data["current_image_id"]}
        if pair:
            if len(images)!=3 or len(visible)!=2 or current!=pair[1]["station"]:
                raise AssertionError("Invalid survey dispatch")
            if any(x["object_id"] in visible for x in data["records"]):
                raise AssertionError("Previously answered field in survey")
        entries=[]
        for k,source in visible.items():
            if pair and k in self.discard:
                continue
            if k.startswith("D"):
                if self.done.get("S"+k[1:]) is not True:
                    raise AssertionError("No release")
                value="EQ-26"
            else:
                value=k in ("S3","S5")
            self.done[k]=value
            entries.append(record(k,value,source))
        missing=[k for k in SITES if k not in self.done]
        due=["D"+k[1:] for k in reversed(SITES) if self.done.get(k) is True and "D"+k[1:] not in self.done]
        destination=(missing+due+["H"])[0]
        return dict(records=entries,action=dict(type="move",goal=destination))


class ActualLoop(unittest.TestCase):
    def trial(self,method,discard=(),prior_seconds=10.):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Row(root/"raw")
            cfg=dict(CFG,policy=OPT)
            # A scripted reply takes 110 ms. With a six-second historical
            # prior these two short observations should turn combining OFF.
            history=dict(HISTORY,mobile=[dict(v,duration=prior_seconds) for v in MOBILE])
            bot=control.RowRobot(flight,history,cfg,root)
            model=Ordinary(discard)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="Local test")):
                output,stats=control.run(bot,cfg["instruction"],root,lambda *a,**k:None,720,
                    model=model,trace=Timeline(root/"timeline.jsonl"),method=method,
                    settings=cfg,started=monotonic())
            self.assertEqual(output["outcome"],"accepted")
            self.assertEqual(len(output["records"]),8)
            self.assertFalse(bot.ledger.violations)
            self.assertEqual(flight.route[-1],"H")
            self.assertEqual(stats["calls"],len(model.requests))
            evidence={k:read(root/(r["evidence_image_id"]+".json"))["exposure"] for k,r in bot.ledger.rows.items()}
            return flight.route,lines(root/"scheduler.jsonl"),model.requests,evidence

    def test_reaches_correct_pose_and_reports_each_actual_source(self):
        route,log,req,evidence=self.trial("flexed")
        self.assertEqual(route,list(SITES)+["D5","D3","H"])
        self.assertEqual(len(req),8)
        one=next(r for r in log if r["event"]=="paired-input")
        reply=next(r for r in log if r["event"]=="paired-receipt")
        advance=next(r for r in log if r["event"]=="advance" and r["step"]==one["step"])
        self.assertEqual(advance["site"],"S5")
        self.assertEqual(one["exposures"],[evidence["S3"],evidence["S4"]])
        self.assertLess(one["t"],advance["sent"])
        self.assertLess(advance["sent"],advance["t"])
        self.assertLess(advance["t"],reply["t"])
        self.assertEqual(reply["missing"],[])
        separate,_,other,_=self.trial("without-merge")
        self.assertEqual(separate,route)
        self.assertEqual(len(other),9)
        self.assertFalse(any("pending_surveys" in q for q in other))

    def test_fast_actual_receipts_change_the_decision(self):
        route,log,req,_=self.trial("flexed",prior_seconds=6.)
        self.assertFalse(any("pending_surveys" in q for q in req))
        self.assertTrue(any(q["event"]=="survey-choice" and q["why"]=="preserve" for q in log))

    def test_missing_one_or_both_never_counts_as_done(self):
        for drop in (("S3",),("S3","S4")):
            route,log,req,evidence=self.trial("flexed",drop)
            partial=next(r for r in log if r["event"]=="paired-receipt")
            self.assertEqual(set(partial["missing"]),set(drop))
            self.assertGreaterEqual(route.count("S3"),2)
            self.assertGreater(len(req),8)
            self.assertNotEqual(evidence["S3"],next(r for r in log if r["event"]=="paired-input")["exposures"][0])
