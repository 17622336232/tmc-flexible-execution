"""No flight or inference. Exercise a real controller with a measured waypoint stub."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.arrival import via_observed,first_observed
from research.flexed_v8.mobile import distance
from research.flexed_v8.transit import capacity,ready,savings,select
from test_flexed_v8_survey_loop import (CFG,Row,Ordinary,SITES,SURVEY,HISTORY,POSES,Costs,
                                      State,record,Timeline,lines)


PRIOR=[dict(group=k//4,duration=5.+(k%2),status="continues") for k in range(16)]
OPT=dict(CFG["policy"],split_transit=True,compute_ms=100)
BOTH=State(SITES,{k:k in ("S1","S6") for k in SITES},"D6",0.,600.,6,3,180.)


class Resource(TestCase):
    def test_two_confirmed_details_and_no_unknown_survey(self):
        cert=capacity(BOTH,"D1","S4",OPT)
        self.assertTrue(cert["ok"])
        self.assertFalse(capacity(BOTH,"D1","S6",OPT)["ok"])
        self.assertFalse(capacity(BOTH,"D1","D3",OPT)["ok"])
        for s in (replace(BOTH,remaining=cert["seconds"]-.01),
                  replace(BOTH,sends=2),replace(BOTH,motion_left=cert["motion"]-.01),
                  replace(BOTH,at="S6"),replace(BOTH,shutter=False),
                  replace(BOTH,facts=dict(BOTH.facts,S6=False)),
                  replace(BOTH,facts=dict(BOTH.facts,S4=True)),
                  replace(BOTH,facts=dict(BOTH.facts,S1=None)),
                  replace(BOTH,facts=dict(BOTH.facts,D1="done"))):
            self.assertFalse(capacity(s,"D1","S4",OPT)["ok"])
        for state in (replace(BOTH,remaining=cert["seconds"]),replace(BOTH,motion_left=cert["motion"])):
            self.assertFalse(capacity(state,"D1","S4",OPT)["ok"])
        self.assertTrue(capacity(replace(BOTH,remaining=cert["seconds"]+.001,
                          sends=3,motion_left=cert["motion"]+.001),"D1","S4",OPT)["ok"])
        self.assertFalse(ready(replace(BOTH,at="S6"),"D1"))

    def test_directed_cabinet_front_may_precede_closeup(self):
        # A legal map can require returning to S6 before approving D6.
        # No earlier observed clearance implies the reverse direction.
        stops={k:POSES[k] for k in SITES}
        path=[]
        here="D6"
        def segment(goal,allowed):
            nonlocal here
            def query(p):
                if p!=POSES[allowed[here]]:
                    err=ValueError("unobserved")
                    err.code="goal_unobserved"
                    err.evidence={"map_query_reason":"not_known_free"}
                    raise err
            def move(k,p):
                nonlocal here
                query(p)
                here=k.replace("via-","")
                path.append(here)
                return p
            via_observed(POSES[here],POSES[goal],stops,query,move,lambda *a,**kw:None)
            move(goal,POSES[goal])
        segment("S4",{"D6":"S4"})
        segment("D6",{"S4":"S5","S5":"S6","S6":"D6"})
        segment("D1",{"D6":"S4","S4":"S3","S3":"S2","S2":"S1","S1":"D1"})
        self.assertEqual(path,["S4","S5","S6","D6","S4","S3","S2","S1","D1"])
        proof=capacity(BOTH,"D1","S4",OPT)
        spent=len(path)*OPT["move_bound"]+OPT["home_bound"]
        self.assertGreaterEqual(proof["branches"]["undo"]["motion"],spent)
        self.assertFalse(capacity(replace(BOTH,motion_left=spent-.01),"D1","S4",OPT)["ok"])

    def test_history_needs_support_after_observed_wait(self):
        self.assertGreater(savings(PRIOR,0,5.,5.,.04,4)["gain"],0)
        self.assertLess(savings(PRIOR,5.9,5.,5.,.04,4)["gain"],0)
        self.assertNotIn("gain",savings(PRIOR,6.,5.,5.,.04,4))
        for st in ("restore","timeout"):
            misses=[dict(r,status=st) for r in PRIOR]
            self.assertLess(savings(misses,0,5.,5.,.04,4)["gain"],0)
        c=Costs(POSES,HISTORY)
        self.assertEqual(select(BOTH,"D1","S4",c,OPT,"prefetch")["selected"],"transit")
        self.assertEqual(select(BOTH,"D1","S4",c,OPT,"flexed")["selected"],"wait")
        with self.assertRaises(ValueError):
            first_observed(POSES["D6"],POSES["D1"],{"S4":POSES["S4"]},
                           lambda q:(_ for _ in ()).throw(ValueError("real obstacle")))


class Corridor(Row):
    def __init__(self,p,seen=True):
        super().__init__(p)
        self.platform.check_goal=self.query
        self.visited={}
        self.seen=seen
        self.stops=[]
        self.photos=[]

    def query(self,p):
        if self.active in ("D6","S6","S4") and distance(POSES[self.active],p)>4.5:
            err=ValueError("Only the ordinary intermediate position is directly admitted")
            err.code="goal_unobserved"
            err.evidence={"map_query_reason":"not_known_free"}
            raise err

    def move(self,k,*,single=False,waypoint=None):
        def leg(name,pose):
            self.query(pose)
            self.active=name[4:]
            self.route.append(name)
            self.stops.append((name,monotonic()))
            return pose
        if waypoint:
            if not single or self.visited.get(k)!=waypoint:
                raise AssertionError("No route to the stored pose")
            leg("via-"+k,waypoint)
            return
        if k!="H":
            if not single:
                via_observed(POSES[self.active],POSES[k],self.visited,self.query,leg,lambda *a,**k:None)
            self.query(POSES[k])
        super().move(k,single=single)
        if k.startswith("S") and self.seen:
            self.visited[k]=POSES[k]

    def photograph(self):
        self.photos.append(self.active)
        return super().photograph()


class Feedback(Ordinary):
    def __init__(self,miss=False):
        super().__init__()
        self.miss=miss
        self.windows=[]

    def request(self,prompt,data,images):
        self.calls+=1
        now=monotonic()
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.055)
        if self.calls==1:
            return dict(work=SURVEY,action=dict(type="move",goal="S1"))
        at=data["geometry"]["station"]
        if at=="D6":
            self.windows.append((now,monotonic()))
            if self.miss:
                failure=self.miss
                self.miss=False
                if failure=="missing-move":
                    return dict(action=dict(type="move",goal="D1"))
                if failure=="missing-other":
                    return dict(action=dict(type="move",goal="S5"))
                if failure=="missing-withdraw":
                    return dict(action=dict(type="move",goal="D1"),work=None)
                return dict(action=dict(type="observe"))
        if at in self.done:
            raise AssertionError(("Unnecessary new interpretation",at))
        answer=at in ("S1","S6") if at.startswith("S") else "EQ-66"
        self.done[at]=answer
        todo=[k for k in SITES+("D6","D1","H") if k not in self.done]
        reply=dict(action=dict(type="move",goal=todo[0]),records=[record(at,answer,data["current_image_id"])])
        if todo[0]=="H":
            reply["report"]=dict(outcome="accepted",include_verified=True)
        return reply


class Controller(TestCase):
    def trial(self,method,miss=False):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Corridor(root/"images")
            cfg=dict(CFG,policy=OPT)
            robot=control.RowRobot(flight,dict(HISTORY,two_released=PRIOR),cfg,root)
            actor=Feedback(miss)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                result,stats=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,720,
                    model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=cfg,
                    started=monotonic())
            self.assertEqual(result["outcome"],"accepted")
            self.assertEqual(len(result["records"]),8)
            self.assertEqual(flight.photos.count("S4"),1)
            self.assertFalse(robot.ledger.violations)
            self.assertEqual(stats["calls"],9+int(bool(miss)))
            return flight,actor.windows,lines(root/"scheduler.jsonl")

    def test_one_leg_during_the_actual_wait_and_same_body_order(self):
        base,windows,log=self.trial("without-transit")
        self.assertGreater(base.stops[0][1],windows[0][1])
        self.assertFalse(any(x["event"]=="transit-start" for x in log))
        for method in ("flexed","prefetch","without-history"):
            flight,w,events=self.trial(method)
            self.assertEqual(flight.route,base.route)
            self.assertEqual(flight.photos,base.photos)
            self.assertEqual([v[0] for v in flight.stops],["via-S4","via-S2"])
            self.assertTrue(w[0][0]<flight.stops[0][1]<w[0][1]<flight.stops[1][1])
            self.assertEqual(sum(r["event"]=="transit-continued" for r in events),1)

    def test_observe_restores_original_before_repeat(self):
        flight,windows,events=self.trial("prefetch",True)
        self.assertEqual(flight.route[6:9],["D6","via-S4","D6"])
        self.assertEqual(flight.photos.count("D6"),2)
        self.assertTrue(any(e["event"]=="transit-restore" for e in events))

    def test_missed_read_with_outgoing_move_cannot_spend_the_route_twice(self):
        for fault in ("missing-move","missing-other","missing-withdraw"):
            with self.subTest(fault=fault):
                flight,windows,events=self.trial("prefetch",fault)
                self.assertEqual(flight.route[6:],["D6","via-S4","D6","via-S4","via-S2","D1","H"])
                self.assertEqual(flight.photos[-3:],["D6","D6","D1"])
                self.assertEqual(sum(e["event"]=="transit-start" for e in events),1)
                self.assertEqual(sum(e["event"]=="transit-recheck" for e in events),1)
                self.assertTrue(windows[1][1]<flight.stops[1][1])
