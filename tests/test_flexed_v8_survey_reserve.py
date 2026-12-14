"""A second packet can cover a missed first one, never a missing receipt."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.pair_schedule import capacity,select,overlap
from research.flexed_v8.survey_reserve import reserve,revisits
from scripts.flexed_v8_mobile_reserve import explore
from test_flexed_v8_survey_loop import (S,CFG,OPT,Row,Ordinary,SITES,SURVEY,HISTORY,
                                      POSES,MOBILE,Costs,record,Timeline,lines,read)


OPTIONS=dict(OPT,packet_reserve=True,compute_ms=150)
DUE=replace(S,facts={"S1":True,"S2":False},remaining=698.)
REST=dict(unanswered=("S3","S4"),forward=("S5","S6"))


class Reserve(unittest.TestCase):
    def test_same_budget_including_return_and_recovery(self):
        old=capacity(DUE,OPT)
        self.assertFalse(old["ok"])
        new=capacity(DUE,OPTIONS)
        self.assertTrue(new["ok"])
        self.assertEqual(new["serial"],old)
        self.assertEqual([old["sends"],new["sends"],new["cases"]],[12,11,240])
        self.assertEqual(new["packets"],[["S3","S4"],["S5","S6"]])
        for state in (replace(DUE,sends=10),replace(DUE,facts={"S1":True,"S2":True}),
                      replace(DUE,remaining=new["seconds"]-.01),
                      replace(DUE,motion_left=new["motion"]-.01)):
            self.assertFalse(capacity(state,OPTIONS)["ok"])
        self.assertTrue(capacity(replace(DUE,at="S4",sends=10,age=.01),OPTIONS,sent=True)["ok"])
        self.assertFalse(reserve(replace(DUE,order=SITES[:3]+("S5","S4","S6")),OPTIONS)["ok"])
        self.assertFalse(reserve(replace(DUE,facts=dict(DUE.facts,D3="junk")),OPTIONS)["ok"])

    def test_reprice_at_actual_position_no_unreleased_detail(self):
        here=replace(DUE,at="S5",sends=10)
        costs=Costs(POSES,HISTORY)
        choice=select(here,costs,OPTIONS,"flexed",recovery=REST)
        self.assertEqual(choice["selected"],"combine")
        self.assertEqual(choice["proof"]["sends"],10)
        self.assertEqual(choice["proof"]["unanswered"],["S3","S4"])
        for state in (replace(here,sends=9),replace(here,facts=dict(here.facts,S4=False)),
                      replace(here,at="S4"),replace(here,shutter=False),replace(here,motion_left=10)):
            self.assertEqual(select(state,costs,OPTIONS,"flexed",recovery=REST)["selected"],"single")
        pending=replace(here,at="S6",sends=9,age=.01)
        self.assertEqual(overlap(pending,("S5","S6",None),OPTIONS,
                         unanswered=REST["unanswered"])["selected"],"wait")
        self.assertEqual(revisits(SITES,dict(S5=False,S6=False),["S3","S4"]),"S4")
        self.assertEqual(revisits(SITES,dict(S5=False,S6=False,S4=True),["S3"]),"D4")

    def test_independent_expansion(self):
        out=explore(OPTIONS,small=True)
        for k in ("violations","wrong_admission","wrong_rejection"):
            self.assertEqual(out[k],0)
        self.assertEqual(out["agree_first_action"],480)


class Incomplete(Ordinary):
    """Fixture only. Respond to the images shown and name the next real action."""
    def __init__(self,drop,override=False):
        super().__init__(drop)
        self.override=override
        self.misses=set()

    def request(self,prompt,data,images):
        self.calls+=1
        self.requests.append(data)
        if self.calls>self.request_budget.limit:
            raise AssertionError("Past the shared cap")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.055)
        if self.calls==1:
            return dict(work=SURVEY,action=dict(type="move",goal="S1"))
        at=data["geometry"]["station"]
        packet=data.get("pending_surveys")
        scope={v["station"]:v["image_id"] for v in packet} if packet else {at:data["current_image_id"]}
        rows=[]
        for k,image in scope.items():
            if packet and k in self.discard:
                self.misses.add(k)
                continue
            if k.startswith("D"):
                if self.done.get("S"+k[1:]) is not True:
                    raise AssertionError("Unreleased closeup")
                answer="EQ-52"
            else:
                answer=k in ("S1","S3","S5")
            self.done[k]=answer
            rows.append(record(k,answer,image))
        future=[k for k in SITES if k not in self.done and k not in self.misses]
        missing=[k for k in SITES if k not in self.done and k in self.misses]
        if packet and at=="S4" and missing:
            if self.override:
                return dict(records=rows,action=dict(type="move",goal=missing[0]))
            return dict(records=rows,action=dict(type="record"))
        next_job=future[0] if future else revisits(SITES,self.done,missing)
        return dict(records=rows,action=dict(type="move",goal=next_job))


class LoopReserve(unittest.TestCase):
    def run_one(self,drop,override=False,method="flexed"):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Row(root/"camera")
            config=dict(CFG,policy=OPTIONS)
            history=dict(HISTORY,mobile=[dict(v,duration=10.) for v in MOBILE])
            robot=control.RowRobot(flight,history,config,root)
            model=Incomplete(drop,override)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                result,stats=control.run(robot,config["instruction"],root,lambda *a,**k:None,720,
                    model=model,trace=Timeline(root/"timeline.jsonl"),method=method,
                    settings=config,started=monotonic())
            self.assertEqual(result["outcome"],"accepted")
            self.assertEqual(len(result["records"]),9)
            self.assertFalse(robot.ledger.violations)
            self.assertEqual(flight.route[-1],"H")
            self.assertLessEqual(stats["calls"],14)
            self.assertEqual(model.done,robot.ledger.facts)
            proof={k:read(root/(r["evidence_image_id"]+".json"))["exposure"]
                   for k,r in robot.ledger.rows.items()}
            return flight.route,lines(root/"scheduler.jsonl"),model.requests,proof

    def test_reserved_pair_is_executed_and_lost_fields_use_new_exposures(self):
        for method,drop in (("flexed",("S3",)),("flexed",("S3","S4","S6")),
                            ("without-history",("S3","S4"))):
            route,log,req,evidence=self.run_one(drop,method=method)
            packets=[r for r in log if r["event"]=="paired-input"]
            self.assertEqual(len(packets),2)
            self.assertEqual([[k["station"] for k in p["fields"]] for p in packets],
                            [["S3","S4"],["S5","S6"]])
            self.assertEqual(len(req),8+len(drop))
            for k in drop:
                self.assertNotIn(evidence[k],sum([p["exposures"] for p in packets],[]))
            self.assertTrue(any(r.get("why")=="conditional-recovery" for r in log))
            self.assertLess(route.index("S3",3),route.index("D3"))

    def test_no_unconditional_second_packet_or_override_of_explicit_revisit(self):
        for drop,force in (((),False),(("S3","S4"),True)):
            route,log,req,_=self.run_one(drop,force)
            self.assertFalse(any(r.get("why")=="conditional-recovery" for r in log))
            if force:
                self.assertEqual(route[5],"S3")
            else:
                self.assertEqual(sum(bool(r.get("pending_surveys")) for r in req),1)
