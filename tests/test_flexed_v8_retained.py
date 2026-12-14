"""The ordinary control loop must show a real, different source after an omission."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.survey_reserve import protection,reserve
from test_flexed_v8_survey_loop import (S,SITES,CFG,SURVEY,HISTORY,Row,Ordinary,control,lines,read,record,Timeline)
from test_flexed_v8_survey_reserve import DUE,OPTIONS,explore


class Bounds(TestCase):
    def test_ordinary_when_room_not_enough_time_to_take_spares(self):
        s=replace(S,at="D6",facts={k:k in ("S5","S6") for k in SITES},sends=5,motion_left=90.)
        r=protection(s,OPTIONS,3)
        self.assertEqual((r["mode"],r["target"],r["sends"]),("retain","D5",5))
        for bad in (replace(s,remaining=r["seconds"]),replace(s,motion_left=r["motion"]),replace(s,sends=4)):
            self.assertEqual(protection(bad,OPTIONS,3)["mode"],"wait")
        self.assertEqual(protection(replace(s,motion_left=185.),OPTIONS,3)["mode"],"ordinary")
        self.assertEqual(protection(replace(s,at="D4"),OPTIONS,3)["mode"],"ordinary")
        self.assertEqual(protection(replace(s,facts=dict(s.facts,S6=False)),OPTIONS,3)["mode"],"ordinary")
        self.assertEqual(protection(s,OPTIONS,0)["mode"],"ordinary")
        self.assertGreater(protection(s,dict(OPTIONS,photo_bound=20.),3)["seconds"],r["seconds"])

    def test_real_time_and_motion_budget_with_three_arbitrary_omissions(self):
        self.assertFalse(reserve(DUE,dict(OPTIONS,retained_sources=False))["ok"])
        self.assertTrue(reserve(DUE,OPTIONS)["protect_before_departure"])
        self.assertFalse(reserve(replace(DUE,remaining=719.,motion_left=260.),OPTIONS)["protect_before_departure"])
        report=explore(OPTIONS,small=True,buffered=True)
        self.assertEqual(report["missed_masks"],480)
        self.assertEqual(report["violations"]+report["wrong_admission"]+report["wrong_rejection"],0)


class TightFlight(Row):
    def __init__(self,p,tight):
        super().__init__(p)
        self.tight=tight
    def move(self,k,*,single=False):
        super().move(k,single=single)
        if self.tight and k=="D6":
            # Inject a measured remaining motion limit, not a late label.
            self.motion=150.


class Reader(Ordinary):
    def __init__(self,omissions):
        super().__init__()
        self.omissions=omissions
        self.used=[]
        self.original=None

    def request(self,prompt,data,images):
        self.calls+=1
        self.requests.append(data)
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.065)
        if self.calls==1:
            return dict(action=dict(type="move",goal="S1"),work=SURVEY)
        at=data["geometry"]["station"]
        missing=data.get("pending_recheck")
        if missing:
            assert at=="D5" and missing["station"]=="D6"
            names=control.shown_ids(data)
            assert missing["image_id"] in names[:-1] and len(images)==len(names)
            self.used.append(images[names.index(missing["image_id"])]["data"])
            if self.omissions:
                self.omissions-=1
                return dict(action=dict(type="record"))
            self.done["D6"]="EQ-16"
            return dict(action=dict(type="record"),records=[record("D6","EQ-16",missing["image_id"])])
        if at=="D6" and self.omissions:
            self.original=images[-1]["data"]
            self.omissions-=1
            return dict(action=dict(type="move",goal="D5"))
        items=data.get("pending_surveys") or [dict(station=at,image_id=data["current_image_id"])]
        rows=[]
        for item in items:
            k=item["station"]
            value=k in ("S5","S6") if k.startswith("S") else "EQ-1"+k[1:]
            self.done[k]=value
            rows.append(record(k,value,item["image_id"]))
        dest=next(k for k in SITES+("D6","D5","H") if k not in self.done)
        return dict(action=dict(type="move",goal=dest),records=rows)


class ControlledRecovery(TestCase):
    def run_omission(self,tight,count):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            cfg=dict(CFG,policy=dict(OPTIONS,packet_routing=False))
            flight=TightFlight(p/"photos",tight)
            bot=control.RowRobot(flight,HISTORY,cfg,p)
            actor=Reader(count)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                result,stats=control.run(bot,cfg["instruction"],p,lambda *a,**kw:None,720,model=actor,
                    trace=Timeline(p/"timeline.jsonl"),method="without-history",settings=cfg,started=monotonic())
            self.assertEqual(result["outcome"],"accepted")
            self.assertEqual(bot.ledger.facts,actor.done)
            self.assertEqual(len(result["records"]),8)
            self.assertTrue(bot.ledger.permits("H"))
            self.assertEqual(bot.ledger.violations,[])
            self.assertLessEqual(stats["calls"],14)
            ev=lines(p/"scheduler.jsonl")
            retained=[e["exposure"] for e in ev if e["event"]=="retain-before-departure"]
            used=[e["exposure"] for e in ev if e["event"]=="release-retained"]
            bound=read(p/(bot.ledger.rows["D6"]["evidence_image_id"]+".json"))
            self.assertTrue(all(flight.frames[k]["camera_begin"]>bot.ledger.released["S6"] for k in retained))
            self.assertTrue(all(pic!=actor.original for pic in actor.used))
            self.assertEqual(len(actor.used),len(set(actor.used)))
            self.assertEqual(len(actor.used),len(used))
            self.assertTrue(any(e["event"]=="normal-arrival" and e["site"]=="S2" for e in ev))
            self.assertTrue(any(e["event"]=="paired-input" for e in ev))
            return flight.route,retained,used,bound["exposure"],stats["calls"]

    def test_zero_to_three_omissions_do_not_add_a_return_to_D6(self):
        for count in range(4):
            with self.subTest(count=count):
                route,retained,used,source,calls=self.run_omission(True,count)
                # The fixed baseline really visits D5 while asking S6,
                # then follows the newly issued D6 move. Keep that detour.
                self.assertEqual(route,list(SITES)+["D5","D6","D5","H"])
                self.assertEqual(len(retained),3)
                self.assertEqual(used,retained[:count])
                if count:
                    self.assertEqual(source,used[-1])
                else:
                    self.assertNotIn(source,retained)
        ordinary=self.run_omission(False,0)
        self.assertFalse(ordinary[1])
        self.assertFalse(ordinary[2])
        missed=self.run_omission(False,1)
        self.assertFalse(missed[1])
        self.assertEqual(missed[0][-5:],["D6","D5","D6","D5","H"])
class AdjacentBoundary(TestCase):
    def test_ordered_rechecks_on_directed_front_before_detail(self):
        from test_flexed_v8_transit import Corridor,POSES
        class Local(Corridor):
            def query(self,p):
                if self.active=="D6" and p==POSES["D5"]:
                    e=ValueError("Check the known front first")
                    e.code="goal_unobserved"
                    e.evidence={"map_query_reason":"not_known_free"}
                    raise e
            def move(self,k,*,single=False,waypoint=None):
                super().move(k,single=single,waypoint=waypoint)
                if k=="D6":
                    self.motion=150.
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=dict(CFG,policy=OPTIONS)
            flight=Local(root/"photos")
            bot=control.RowRobot(flight,HISTORY,cfg,root)
            actor=Reader(1)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                result,_=control.run(bot,cfg["instruction"],root,lambda *a,**kw:None,720,model=actor,
                        trace=Timeline(root/"timeline.jsonl"),method="without-history",settings=cfg,started=monotonic())
            self.assertEqual(result["outcome"],"accepted")
            self.assertEqual(flight.route[-4:],["D6","via-S5","D5","H"])
            log=lines(root/"scheduler.jsonl")
            self.assertEqual(sum(e["event"]=="adjacent-first" for e in log),1)
            self.assertEqual(sum(e["event"]=="release-retained" for e in log),1)
            self.assertEqual(flight.photos.count("S5"),1)
            self.assertFalse(bot.ledger.violations)
class FinishWithoutGrant(Ordinary):
    """Maximum debt allowed by an earlier reserve, with no auto-submission."""
    def __init__(self,slow):
        super().__init__()
        self.dropped=0
        self.slow=slow
        self.packets=[]

    def request(self,prompt,data,images):
        from experiments.task_attack.model import ModelAttemptLimitExceeded
        if self.calls>=self.request_budget.limit:
            raise ModelAttemptLimitExceeded("A fifteenth question would violate the limit")
        self.calls+=1
        self.requests.append(data)
        if self.dispatch_signal and self.slow:
            self.dispatch_signal.set()
            sleep(.055)
        if self.calls==1:
            plan={k:v for k,v in SURVEY.items() if k!="on_finish"}
            return dict(work=plan,action=dict(type="move",goal="S1"))
        at=data["geometry"]["station"]
        if at=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",include_verified=True))
        if at=="D1" and self.dropped<3:
            self.dropped+=1
            return dict(action=dict(type="record"))
        packet=data.get("pending_surveys")
        if packet:
            self.packets.append([x["station"] for x in packet])
        rows=[]
        for p in packet or [dict(station=at,image_id=data["current_image_id"])]:
            k=p["station"]
            value=(k!="S2") if k.startswith("S") else "EQ-2"+k[1:]
            self.done[k]=value
            rows.append(record(k,value,p["image_id"]))
        route=SITES+("D6","D5","D4","D3","D1","H")
        dest=next(k for k in route if k not in self.done)
        return dict(action=dict(type="move",goal=dest),records=rows)


class Commitments(TestCase):
    def test_no_missing_first_pair_still_protects_final_confirmation(self):
        for slow in (False,True):
            with self.subTest(during_wait=slow),TemporaryDirectory() as tmp:
                p=Path(tmp)
                cfg=dict(CFG,policy=OPTIONS)
                flight=Row(p/"photos")
                bot=control.RowRobot(flight,HISTORY,cfg,p)
                actor=FinishWithoutGrant(slow)
                with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                    result,stats=control.run(bot,cfg["instruction"],p,lambda *a,**kw:None,720,model=actor,
                        trace=Timeline(p/"timeline.jsonl"),method="without-history",settings=cfg,started=monotonic())
                self.assertEqual(result["outcome"],"accepted",(actor.packets,stats["calls"],flight.route))
                self.assertEqual(actor.packets,[["S3","S4"],["S5","S6"]])
                self.assertEqual(stats["calls"],14)
                self.assertFalse(bot.intent.on_finish)
                self.assertEqual(actor.dropped,3)
                self.assertEqual(len(result["records"]),11)
                self.assertEqual(actor.requests[-1]["geometry"]["station"],"H")
                self.assertFalse(bot.ledger.violations)
