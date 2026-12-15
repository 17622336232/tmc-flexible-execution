"""Independent two-source tasks, including crossed sites and abstention."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.dual_sensor import PairLedger,opposite,findings
from research.flexed_v8.dual_referee import reference,parse,result_list,necessary
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import authorize,certificate,decide,Plan,Window
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_generalization import config,validate,PAIRED,path
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_cross import Flight,Synthetic,SITES,REFERENCE,PYTHON

SIDES=tuple(map(opposite,SITES))
GOALS=dict(stations("campus",4),H=dict(x=-6.,y=-3.,z=1.2,yaw=1.57))
SETTINGS=public_controls(config(33))
SPEC=SETTINGS["inspection"]
OPT=SETTINGS["policy"]
P=Plan(SITES,SIDES,False,False,True,True,True,False,(("blocked",False),),"v")
PENDING=Window("S1",700.,238.,13,True)


def devices():
    return [dict(identity=identity,temperature=21,blocked=bool(i%2),
                 approach_obstructions=["car"] if i%2 else [],extinguisher_present=i in (1,2))
            for i,identity in enumerate(("CP-02","CP-03","CP-04","CP-01"))]


def observation(n,k,pic=None):
    actual=devices()[int(k[1:])-1]
    if k.startswith("S"):
        v=dict(asset_id=actual["identity"],possible=n!=34 or actual["identity"]=="CP-02")
        if n==33:
            v.update(blocked=actual["blocked"],possible=not actual["blocked"])
        f=dict(reading=v)
    else:
        present=actual["extinguisher_present"]
        f=dict(fixture=dict(extinguisher_present=present,possible=n==34 or present==(n==33)))
    return dict(object_id=k,facts=f,evidence_image_id=pic or k+"-image")


def camera(k,epoch="v"):
    return dict(epoch=epoch,key=k,camera_begin=1.,received=2.,sha256="bound")


def supported(outcome=True,duration=5.):
    return [dict(block="b%d"%i,duration=duration,status="complete",outcome=[outcome],
                 n=1,field="blocked") for i in range(6)]


def costs(history):
    from test_flexed_v8_cross import SharedSurvey
    return dict(SharedSurvey.history(6.),leg_span=4.5,two_views=history)


class Evidence(TestCase):
    def test_blind_protocol(self):
        for n in PAIRED:
            cfg=read(path(n))
            self.assertEqual(validate(cfg),n)
            controls=public_controls(cfg)
            self.assertEqual(set(controls),{"motion_budget","policy","inspection"})
            self.assertEqual(controls["inspection"].single_target,n==34)
            self.assertNotIn("predicate",str(controls))
            with self.assertRaises(ValueError):
                validate(dict(cfg,instruction="different instruction"))
            ref,truth,unpack=reference(cfg,devices(),None)
            self.assertTrue(set(ref)<=set(truth))
            for k in SITES+SIDES:
                self.assertEqual(unpack(observation(n,k),SITES)[1],truth[k])

    def test_crossed_negative_missing_and_false_claim(self):
        b=PairLedger(SITES,"v",schema=SPEC)
        a=observation(33,"S1")
        d=observation(33,"D2")
        rows=[a,d]
        shifted={a["evidence_image_id"]:camera("S2"),d["evidence_image_id"]:camera("D1")}
        self.assertEqual(b.accept(dict(records=rows),shifted,3.),[])
        self.assertFalse(b.permits("H"))
        for row in rows:
            meta={row["evidence_image_id"]:camera(row["object_id"])}
            self.assertEqual(b.accept(dict(records=[row]),meta,1.5),[])
            self.assertEqual(b.accept(dict(records=[row]),meta,3.),[row["object_id"]])
        self.assertTrue({"S2","D1"}<={q.name for q in b.outstanding})
        self.assertFalse(b.permits("H"))
        invalid=dict(d,facts=dict(fixture=dict(extinguisher_present=1,possible=True)))
        self.assertFalse(SPEC.fields(invalid,SITES))
        self.assertIsNone(parse(invalid,SITES,blocked=True))
        self.assertFalse(b.accept(dict(records=[observation(33,"D1")]),{"D1-image":camera("D1","past")},3))
        needed,_,_=reference(config(33),devices(),dict(records=rows))
        self.assertTrue({"D1","S2","S3","D3"}<=set(needed))
        self.assertNotIn("S1",needed)
        self.assertNotIn("D2",needed)
        self.assertIsNone(b.verified_records(dict(include_verified=True,outcome="accepted")))

    def test_either_negative_and_unused_rows(self):
        rows=[observation(33,k) for k in ("D1","S2","S3","D3","D4")]
        expected,_,_=reference(config(33),devices(),dict(records=rows))
        self.assertEqual(set(expected),{"D1","S2","S3","D3","D4"})
        b=PairLedger(SITES,"v",schema=SPEC)
        seen={r["evidence_image_id"]:camera(r["object_id"]) for r in rows}
        b.accept(dict(records=rows[:-1]),seen,3.)
        self.assertFalse(b.permits("H"))
        b.accept(dict(records=[rows[-1]]),seen,3.)
        self.assertTrue(b.permits("H"))
        self.assertTrue(b.verified_records(dict(include_verified=True,outcome="accepted")))
        duplicate=observation(33,"S1")
        duplicate["facts"]["reading"]["asset_id"]="CP-04"
        b.accept(dict(records=[duplicate]),{"S1-image":camera("S1")},3.)
        self.assertFalse(b.permits("H"))
        self.assertEqual(b.conflict,{"S1","S3"})

    def test_double_negative_and_optional_search_do_not_pad_the_credit(self):
        dev=devices()
        rows=[observation(33,k) for k in SITES+SIDES]
        need,truth,_=reference(config(33),dev,dict(records=rows))
        essential=necessary(need,truth,truth,False)
        self.assertEqual(len(need),5)
        self.assertFalse({"S4","D4"}&essential)
        required,expected,_=reference(config(34),dev,dict(records=[observation(34,k) for k in SITES+SIDES]))
        self.assertEqual(necessary(required,expected,expected,True),{"S1","D1"})

    def test_partial_receipt_keeps_only_bound_records(self):
        book=PairLedger(SITES,"v",schema=SPEC)
        keys=["D1","S2","S1","D3"]
        shown={k+"-image":camera(k) for k in keys}
        qs=SPEC.questions(keys,list(shown))
        good=[observation(33,k) for k in keys]
        self.assertTrue(book.matches_question(dict(records=good),qs,shown))
        for rows in (good[:-1],good[:-1]+good[:1],[*good[:-1],observation(33,"D3","D1-image")]):
            self.assertFalse(book.matches_question(dict(records=rows),qs,shown))
        self.assertEqual(book.accept(dict(records=good[:-1]),shown,3.),keys[:-1])
        self.assertFalse(book.permits("H"))

    def test_all_physical_views_and_either_order(self):
        for order,follow in ((SITES,SIDES),(SIDES,SITES)):
            for group in (True,False):
                plan=replace(P,order=order,follow=follow,batch=group,combine_follow=group)
                for bits in product((False,True),repeat=4):
                    values=dict(zip(order,bits))
                    paths=plan.route({},values,False)
                    self.assertEqual({k for batch in paths for k in batch},
                                     set(order)|{opposite(k) for k,v in values.items() if v})
                    self.assertEqual(paths[0],order if group else order[:1])

    def test_joint_budget_and_early_action_require_same_scope(self):
        proof=certificate(P,{},False,PENDING,GOALS,OPT,advance="S2")
        self.assertTrue(proof["ok"],proof)
        self.assertEqual(proof["paths"],16)
        for field,bound in (("motion",1.),("sends",4),("seconds",180.)):
            low=replace(PENDING,**{field:bound})
            self.assertFalse(certificate(P,{},False,low,GOALS,OPT,advance="S2")["ok"])
        self.assertFalse(certificate(P,{},False,replace(PENDING,at="D3"),GOALS,OPT)["ok"])

    def test_experience_changes_decision_and_counts_layouts(self):
        def result(rows,plan=P,age=.01):
            return decide(plan,{},False,PENDING,SPEC,Costs(GOALS,costs(rows)),OPT,age)
        p=replace(P,delay=False)
        miss=result(supported(True),p)
        hit=result(supported(False),p)
        self.assertEqual(miss.get("target"),"S2",miss)
        self.assertEqual(hit.get("target"),"D1",hit)
        self.assertEqual(result(supported(True)[:2])["selected"],"wait")
        self.assertEqual(result(supported(True)*2,age=5.1)["support"],0)
        self.assertEqual(result(supported(True),age=4.9)["selected"],"wait")
        self.assertEqual(result(supported(True),replace(p,filters=()))["selected"],"wait")
        self.assertEqual(result(supported(True),replace(p,advance=False))["selected"],"wait")
        clustered=[dict(row,block="same") for row in supported()]
        self.assertEqual(result(clustered)["selected"],"wait")
        self.assertEqual(result([dict(r,status="unresolved",outcome=[]) for r in supported()])["selected"],"wait")


class Actor(Synthetic):
    def request(self,prompt,data,images):
        self.calls+=1
        assert self.calls<=14
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.055)
        if self.calls==1:
            first,second=self.order,list(map(opposite,self.order))
            if self.method=="typefly":
                return dict(program="".join("v('%s');"%k for k in first)+"p('"+"|".join(first)+"');"+
                    "".join("?iv('%s')==True{i('%s');}"%(k,opposite(k)) for k in first)+"g('H');s();")
            if self.method=="srdrone":
                actions="".join("<Visit name='%s'/>"%k for k in first)+"<Probe name='"+"|".join(first)+"'/>"
                actions+="".join("<Fallback><Inverter><Visible name='%s'/></Inverter><Inspect name='%s'/></Fallback>"%
                                 (k,opposite(k)) for k in first)
                return dict(xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>"+actions+
                            "<Goto name='H'/><Submit/></Sequence></BehaviorTree></root>")
            work=dict(sweep=list(first),after_survey=second,finish="H",on_finish="return_verified",
                      on_read=self.mode,on_survey="group",on_follow=self.mode,on_pair_leg=self.leg,
                      keep_if=dict(blocked=False,extinguisher_present=True))
            if self.defect=="order":
                work["after_survey"]=second[:-1]
            return dict(action=dict(type="move",goal=first[0]),work=work)
        if not data.get("question_photos"):
            assert self.defect in ("order","missing","interrupt")
            return dict(action={"type":"submit"},report=dict(outcome="incomplete",records=[]))
        assert "crack" not in prompt and "裂纹" not in prompt
        questions=data["question_photos"]
        self.ask_widths.append(len(questions))
        assert [q["image_id"] for q in questions]==control.shown_ids(data)
        answers=[]
        for q,img in zip(questions,images):
            stem=q["image_id"]
            view=q["view"]
            meta=read(self.root/(stem+".json"))
            assert meta["key"]==q["object_id"]==view and q["field"]==self.spec.name(view)
            assert img["data"]==(self.root/(stem+".jpg")).read_bytes()
            answers.append(observation(self.task_number,view,stem))
        if self.defect=="interrupt":
            return dict(records=answers,action=dict(type="submit"))
        return dict(records=answers[:-1] if self.defect=="missing" else answers)


def trial(n,order,mode,*,method="flexed",leg="cancel",history=(),defect=None):
    cfg=config(n)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        settings=public_controls(cfg)
        flight=Flight(root/"raw")
        flight.goals=dict(GOALS,H=flight.goals["H"])
        flight.visited={}
        robot=control.RowRobot(flight,costs(history),settings,root)
        actor=Actor(method,settings["inspection"],())
        actor.task_number,actor.root,actor.order,actor.leg,actor.mode,actor.defect=n,root,order,leg,mode,defect
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="controller")):
            report,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],model=actor,
                    trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,started=monotonic())
        events=lines(root/"scheduler.jsonl")
        if defect:
            assert report["outcome"]=="incomplete" and flight.active!="H"
        else:
            assert report["outcome"]=="accepted" and flight.active=="H",(events,flight.route)
            needed,truth,typed=reference(cfg,devices(),report)
            observed={}
            for row in report["records"]:
                k,v,pic=typed(row,SITES)
                assert read(root/(pic+".json"))["key"]==k
                observed[k]=v
            assert set(needed)<=set(observed)
            assert all(truth[k]==v for k,v in observed.items())
            assert findings(robot.ledger,report)==result_list(truth)
        return flight.route,actor.ask_widths,events


class Integration(TestCase):
    def test_full_loop_either_order_and_batching(self):
        for n in PAIRED:
            for order in (SITES,SIDES):
                for mode in ("each","together"):
                    with self.subTest(task=n,primary=order[0],mode=mode):
                        route,widths,_=trial(n,order,mode)
                        self.assertEqual(sum(widths),len(route)-1)
                        if n==34 and order==SITES and mode=="each":
                            self.assertEqual(route,["S1","D1","H"])
                        if n==32 and order==SIDES:
                            self.assertEqual(set(route),{*SIDES,"S1","S4","H"})

    def test_early_arrival_unused_undo_and_adoption(self):
        route,_,events=trial(33,SITES,"each",leg="released_leg",history=supported(True))
        self.assertEqual(route[:4],["S1","S2","S1","D1"])
        self.assertTrue(any(e["event"]=="restore-after-advance" for e in events))
        _,_,matched=trial(33,SITES,"each",leg="released_leg",history=supported(False))
        self.assertTrue(any(e["event"]=="adopt-exposure" for e in matched))

    def test_reply_at_last_departure_gate_prevents_move(self):
        from research.flexed_v8.pair_transit import Superseded
        ordinary=Flight.move
        def contact(self,k,*,single=False):
            guard=getattr(self,"provisional_guard",None)
            if guard:
                guard.loop.robot.return_boundary=(guard.loop.step,monotonic())
                if not guard():
                    raise Superseded
                raise AssertionError("Command after visible receipt")
            ordinary(self,k,single=single)
        with patch.object(Flight,"gate_at_departure",True,create=True),patch.object(Flight,"move",contact):
            route,_,log=trial(33,SITES,"each",leg="released_leg",history=supported(True))
            self.assertEqual(route[:2],["S1","D1"])
            self.assertTrue(any(r["event"]=="advance-withdrawn" for r in log))
            self.assertFalse(any(r["event"] in ("advance","postponed") for r in log))

    def test_no_bootstrap_or_silent_completion(self):
        for problem in ("order","missing","interrupt"):
            with self.subTest(problem=problem):
                route,_,events=trial(33,SITES,"together",defect=problem)
                self.assertNotIn("H",route)
                self.assertFalse(any(e["event"]=="pair-follow" for e in events))
                if problem=="missing":
                    receipt=next(e for e in events if e["event"]=="receipt" and e["call"]==2)
                    self.assertEqual(receipt["accepted"],list(SITES[:3]))

    @skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"Pinned TypeFly runtime absent")
    def test_minispec(self):
        self.assertEqual(trial(33,SIDES,"together",method="typefly")[1],[4,1,1])

    @skipUnless((REFERENCE/"SRDrone").exists(),"Pinned SRDrone runtime absent")
    def test_behavior_tree(self):
        self.assertEqual(trial(33,SIDES,"together",method="srdrone")[1],[4,1,1])
