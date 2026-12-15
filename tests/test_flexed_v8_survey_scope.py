"""One-pass scope and real planner runtimes with scripted camera answers."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile_referee import survey_reference,survey_entry
from research.flexed_v8.choice import FIRST
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Ledger,State,Costs
from research.flexed_v8.referee import lines,read
from research.flexed_v8.survey_completion import whole
from scripts.flexed_v8_row import public_controls,fixture
from test_flexed_v8_cross import SITES,Flight,field
from test_flexed_v8_mobile import Replies,REFERENCE,PYTHON,MAP
from test_flexed_v8_short_row import mixed

CONFIGS=[read("config/flexed_v8_cross_0%d.json"%n) for n in (5,6,7,8,9)]


def example(i):
    return dict(identity="BAY-0%d"%(5-i),vehicle_present=i!=3,restricted=i in (2,3),
                box_count=i,color="red" if i%2==0 else "blue",temperature=72)


def observation(cfg,i):
    d=example(i)
    if cfg["transfer"]["scene"]=="campus":
        out=dict(asset_id=d["identity"],selected=i==2,restricted=d["restricted"],
                 vehicle_present=d["vehicle_present"])
        if d["vehicle_present"]:
            out["color"]=d["color"]
    else:
        out=dict(asset_id=d["identity"],box_count=i,color=d["color"],selected=i in (2,4))
    if cfg["transfer"]["family"]=="inventory":
        out["selected"]=True
    if cfg["transfer"]["family"]=="vehicle_search":
        out["selected"]=out.get("color")=="red" and out["vehicle_present"]
    if "provided_counts" in cfg["transfer"]:
        out["order_count"]=cfg["transfer"]["provided_counts"][d["identity"]]
        out["selected"]=d["box_count"]!=out["order_count"]
    return out


def history(single,group=8.):
    h=mixed()
    h["whole_surveys"]=[dict(group="g%d"%i,kind="multi-field",valid=True,usable=True,
                              seconds=group,single=single) for i in range(4)]
    return h


class Actor(Replies):
    def __init__(self,cfg,method,authorize):
        super().__init__(method)
        self.request_budget.limit=14
        self.cfg=cfg
        self.authorize=authorize
        self.by=public_controls(cfg)["inspection"]
        self.widths=[]
        self.known=set()
        self.miss=False
        self.first_offer=True
        self.repairs=[]

    def request(self,prompt,data,images):
        self.calls+=1
        explicit=(self.calls==1 and self.method=="flexed" and self.cfg["transfer"].get("explicit_choice",False))
        if (FIRST in prompt)!=explicit:
            raise AssertionError("First-turn contract misplaced")
        if self.calls>11:
            raise AssertionError("Unexpected extra request")
        if any(x in prompt for x in ("D2","裂纹","crack judgment","cracked")):
            raise AssertionError("Leaked two-stage instructions")
        if sorted(data["scene_conditions"]["service_poses"])!=["H",*SITES]:
            raise AssertionError("Unexpected public scope")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.05)
        if self.calls==1:
            if self.method=="typefly":
                s="".join("v('%s');"%q for q in SITES)+"p('S1|S2|S3|S4');g('H');s();"
                self.preview_queue.put('{"program":"'+s+'"}')
                sleep(.06)
                return dict(program=s)
            if self.method=="srdrone":
                path="".join("<Visit name='%s'/>"%q for q in SITES)
                return dict(xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>"+path+
                            "<Probe name='S1|S2|S3|S4'/><Goto name='H'/><Submit/></Sequence></BehaviorTree></root>")
            answer=dict(action=dict(type="move",goal="S1"))
            if self.method!="original":
                answer["work"]=(dict(sweep=list(SITES),finish="H",detail_if="none",
                                    on_finish="return_verified",on_survey="group" if self.authorize else "cancel")
                                    if self.first_offer else None)
            return answer
        here=data["geometry"]["station"]
        if here=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",records=data["records"]))
        rows=[]
        pending=data.get("pending_recheck")
        if pending:
            self.repairs.append(pending)
        tasks=([pending] if pending else []) or data.get("question_photos") or data.get("pending_surveys") or [
            dict(station=here,image_id=data["current_image_id"])]
        self.widths.append(len(tasks))
        for t in tasks:
            k=t.get("station") or t["view"]
            if self.miss and len(tasks)==4 and k=="S2":
                continue
            self.known.add(k)
            if t.get("field","reading")!="reading":
                raise AssertionError("Wrong field")
            rows.append(field(self.by,k,observation(self.cfg,int(k[1:])),t["image_id"]))
        if self.method in ("srdrone","typefly"):
            return dict(records=rows)
        if self.miss is True and len(tasks)==4:
            return dict(records=rows,action=dict(type="record"))
        dest=next((k for k in SITES if k not in self.known),"H")
        return dict(records=rows,action=dict(type="move",goal=dest))


def trial(cfg,method,single=6.,authorize=True,*,miss=False,offer=True,profile=None):
    with TemporaryDirectory() as temp:
        root=Path(temp)
        settings=public_controls(cfg)
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=flight.goals["H"])
        flight.visited={}
        robot=control.RowRobot(flight,dict(profile or history(single),leg_span=4.5),settings,root)
        actor=Actor(cfg,method,authorize)
        actor.miss=miss
        actor.first_offer=offer
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            report,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                 model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,
                 started=monotonic())
        expected_route=list(SITES)+(["S2"] if miss=="explicit" else [])+["H"]
        assert report["outcome"]=="accepted" and flight.route==expected_route
        assert not robot.ledger.conflict and not robot.ledger.violations
        assert len(report["records"])==4
        truth,instrument=survey_reference(cfg,[example(i) for i in range(1,5)])
        if miss is True:
            assert len(actor.repairs)==1 and actor.repairs[0]["station"]=="S2"
        if miss=="explicit":
            assert not actor.repairs
        seen=set()
        for r in report["records"]:
            k,v,photo=survey_entry(r,SITES,instrument,"provided_counts" in cfg["transfer"])
            assert truth[k]==v and read(root/(photo+".json"))["key"]==k
            seen.add(k)
        assert seen==set(SITES)
        return actor.widths,lines(root/"scheduler.jsonl")


class OnePass(TestCase):
    def test_receipt_is_neither_a_detail_grant_nor_global_coverage(self):
        for cfg in CONFIGS:
            self.assertIsNone(fixture(cfg))
            _,instrument=survey_reference(cfg,[example(i) for i in range(1,5)])
            schema=public_controls(cfg)["inspection"]
            book=Ledger(SITES,"v",schema=schema)
            r=field(schema,"S2",observation(cfg,2),"ok")
            shown={"ok":dict(epoch="v",received=2.,sha256="test",key="S2")}
            self.assertFalse(book.accept(dict(records=[r]),shown,1.))
            self.assertEqual(book.accept(dict(records=[r]),shown,3.),["S2"])
            self.assertEqual(book.continuations(),((),))
            self.assertFalse(book.permits("D2"))
            self.assertFalse(book.permits("H"))
            for key in r["facts"]["reading"]:
                value=dict(r["facts"]["reading"])
                del value[key]
                item=field(schema,"S2",value,"ok")
                self.assertFalse(schema.fields(item,SITES))
                self.assertIsNone(survey_entry(item,SITES,instrument,"provided_counts" in cfg["transfer"]))
            altered=dict(r["facts"]["reading"],selected=1)
            self.assertFalse(schema.fields(field(schema,"S2",altered,"ok"),SITES))
            changed=field(schema,"S2",dict(r["facts"]["reading"],selected=not r["facts"]["reading"]["selected"]),"ok")
            book.accept(dict(records=[changed]),shown,4.)
            self.assertTrue(book.conflict)
            self.assertFalse(book.continuations())

    def test_complete_survey_prices_last_read_and_checks_grants(self):
        for cfg in CONFIGS:
            poses=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
            cost=Costs(poses,history(6.))
            cost.front_duration=lambda *args:3.7
            cost.shots=[.3]
            s=State(SITES,{},"S1",0.,680.,13,3,225.,verified_finish=True,collective_tails=((),))
            grant=Intention(order=SITES,on_survey=True,on_finish=True)
            def price(state=s,permission=grant):
                return whole(state,cost,cfg["policy"],permission,"flexed")
            q=price()
            self.assertEqual(q["selected"],"combine")
            self.assertEqual(q["single_reference_s"],24.)
            self.assertAlmostEqual(q["gain_s"],3.06)
            self.assertFalse(q["permitted_terminal_overlap"])
            for partial in (replace(grant,on_finish=False),replace(grant,on_survey=False,on_owed=True)):
                self.assertEqual(price(permission=partial)["selected"],"single")
            for short in (replace(s,sends=1),replace(s,remaining=10.),replace(s,motion_left=2.)):
                self.assertEqual(price(short)["selected"],"single")
            cost.prior["whole_surveys"][1]["valid"]=False
            self.assertEqual(price()["selected"],"single")

    def test_same_controller_different_observed_costs(self):
        for cfg in CONFIGS:
            slow,_=trial(cfg,"flexed",10.)
            fast,timeline=trial(cfg,"flexed",2.)
            denied,_=trial(cfg,"flexed",10.,False)
            self.assertEqual(slow,[4])
            self.assertEqual(fast,[1,1,1,1])
            self.assertEqual(denied,[1,1,1,1])
            if cfg["transfer"].get("explicit_choice"):
                decisions=[e for e in timeline if e["event"]=="selection" and e.get("target")]
                self.assertTrue(decisions)
                self.assertTrue(all(d["proof"]["ok"] for d in decisions))
                self.assertTrue(any(e["event"]=="advance" for e in timeline))
                self.assertFalse(any(e["event"]=="advance" and e["site"]=="H" for e in timeline))

    def test_empty_suffix_is_not_an_incomplete_ranking(self):
        from research.flexed_v8.inbound import capacity
        s=State(SITES,{},"S1",.1,680.,13,2,225.,verified_finish=True,collective_tails=((),))
        cfg=CONFIGS[0]["policy"]
        o=dict(cfg,single_pass_camera=True)
        self.assertFalse(capacity(s,"S2",cfg)["ok"])
        passed=capacity(s,"S2",o)
        self.assertTrue(passed["ok"])
        self.assertEqual(passed["branches"],1)
        self.assertTrue(passed["extra_confirmation"])
        variants=(dict(sends=1),dict(remaining=2.),dict(motion_left=3.),dict(shutter=False),
                  dict(collective_tails=()),dict(collective_tails=((),("S3",))),
                  dict(facts={"S4":True}),dict(local_detail=True))
        for kw in variants:
            with self.subTest(kw=kw):
                self.assertFalse(capacity(replace(s,**kw),"S2",o)["ok"])
        self.assertFalse(capacity(s,"D2",o)["ok"])

    def test_explicit_refusal_and_missing_field(self):
        for cfg in CONFIGS[2:]:
            refused,trace=trial(cfg,"flexed",10.,offer=False)
            self.assertEqual(refused,[1]*4)
            self.assertFalse(any(e["event"]=="advance" for e in trace))
            missing,trace=trial(cfg,"flexed",10.,miss=True)
            self.assertEqual(missing,[4,1])
            revisit,_=trial(cfg,"flexed",10.,miss="explicit")
            self.assertEqual(revisit,[4,1])

    def test_original(self):
        from experiments.flexible_execution.adapters.original_controller import upstream
        try:
            upstream()
        except FileNotFoundError:
            self.skipTest("Pinned original controller not installed")
        for cfg in CONFIGS:
            self.assertEqual(trial(cfg,"original")[0],[1]*4)

    @skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"Pinned TypeFly runtime absent")
    def test_typefly_can_group_all(self):
        for cfg in CONFIGS:
            self.assertEqual(trial(cfg,"typefly")[0],[4])

    @skipUnless((REFERENCE/"SRDrone").exists(),"Pinned SRDrone runtime absent")
    def test_srdrone_can_group_all(self):
        for cfg in CONFIGS:
            self.assertEqual(trial(cfg,"srdrone")[0],[4])


if __name__=="__main__":
    import unittest
    unittest.main()
