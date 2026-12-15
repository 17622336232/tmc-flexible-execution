"""Exercise the same optional read rule on complete and existential tasks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.commission_referee import reference,item
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs,State,Ledger
from research.flexed_v8.commission import update,reader_shape,FilterSurvey,agrees
from research.flexed_v8.decision_clocks import adjust,camera_samples
from research.flexed_v8.survey_completion import whole
from research.flexed_v8.intent import Intention
from research.flexed_v8.referee import read,lines
from research.flexed_v8.target_scope import target_records
from scripts.flexed_v8_row import public_controls,fixture
from test_flexed_v8_cross import SITES,Flight,field
from test_flexed_v8_mobile import MAP,PYTHON,REFERENCE
from test_flexed_v8_target import Search,clocks,setup

CASES=[read("config/flexed_v8_cross_%d.json"%i) for i in (14,15)]
FILTERS=[read("config/flexed_v8_cross_%d.json"%i) for i in (16,17)]
ORDERS=[read("config/flexed_v8_cross_%d.json"%i) for i in (18,19)]


def measured():
    prior=clocks()
    prior["commissioned"]=[dict(role="S",status="complete",block=str(i),n=1,duration=t)
                           for i,t in enumerate((4.,4.1,4.9,5.))]
    return prior


class CameraActor(Search):
    def __init__(self,method,cfg,hit,mode,damage=None):
        sensor=public_controls(cfg)["inspection"]
        devices=setup(cfg,hit) if sensor.single_target else [
            dict(identity=n,blocked=i%2==0,approach_obstructions=["box"] if i%2==0 else [])
            for i,n in enumerate(reversed(sensor.registry))]
        for i,d in enumerate(devices):
            d["box_count"]=i+1
            d["order_count"]=999  # Must not replace the public user order.
        super().__init__(method,cfg,devices,False,True)
        self.mode=mode
        self.damage=damage
        self.short=cfg["transfer"]["family"]=="shortage"
        self.roles=[]

    def request(self,prompt,data,images):
        if self.calls==0:
            if self.method=="flexed":
                assert "on_read" in prompt
                result=super().request(prompt,data,images)
                result["work"].update(on_read=self.mode,on_survey="cancel")
                if isinstance(self.schema,FilterSurvey):
                    assert "tests" in prompt
                    if self.damage!="missing-tests":
                        result["work"]["tests"]=[["blocked","=",False] if "blocked" in self.schema.properties
                                                  else ["box_count","<" if self.short else ">","order_count"]
                                                  if self.schema.orders else ["box_count",">",2]]
                return result
            assert "on_read" not in prompt
            if self.schema.single_target or self.method=="original":
                return super().request(prompt,data,images)
            self.calls+=1
            if self.method=="typefly":
                code=''.join("i('%s');"%k for k in SITES)+"g('H');s();"
                self.preview_queue.put('{"program":"'+code+'"}')
                sleep(.03)
                return dict(program=code)
            nodes="".join("<Inspect name='%s'/>"%k for k in SITES)
            return dict(xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>"+nodes+
                      "<Goto name='H'/><Submit/></Sequence></BehaviorTree></root>")
        self.calls+=1
        if self.calls>10:
            raise AssertionError("Unclosed task")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.035)
        at=data["geometry"]["station"]
        if at=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",records=[
                   r for r in data["records"] if not self.schema.single_target or r["facts"]["reading"]["selected"]]))
        short=bool(data.get("question_photos"))
        self.roles.append("read" if short else "ordinary")
        if short:
            assert not data["recent_images"] and len(data["view_history"])==1
            assert not data["records"] and not data["memory"]
        if short and self.method=="flexed":
            assert len(images)==len(data["question_photos"])==1 and not data["recent_images"]
            assert not data["records"] and not data["memory"]
            if isinstance(self.damage,dict) and self.calls==2:
                return self.damage
        tasks=data.get("question_photos") or data.get("pending_surveys") or [
                   dict(station=at,image_id=data["current_image_id"])]
        if data.get("pending_recheck"):
            assert data["pending_recheck"]["image_id"] in [v["image_id"] for v in data["recent_images"]]
            tasks=[data["pending_recheck"]]+tasks
        rows=[]
        for t in tasks:
            k=t.get("station") or t["view"]
            d=self.devices[int(k[1:])-1]
            name=d["identity"]
            if self.schema.single_target:
                v=dict(asset_id=name,selected=name==self.schema.target)
                if v["selected"]:
                    v.update(box_count=d["box_count"],order_count=dict(self.schema.orders)[name])
            elif isinstance(self.schema,FilterSurvey):
                if "blocked" in self.schema.properties:
                    v=dict(asset_id=name,selected=not d["blocked"],blocked=d["blocked"])
                elif self.schema.orders:
                    number=dict(self.schema.orders)[name]
                    n=d["box_count"]
                    v=dict(asset_id=name,box_count=n,order_count=number,selected=n<number if self.short else n>number)
                else:
                    v=dict(asset_id=name,selected=d["box_count"]>2,box_count=d["box_count"])
            else:
                v=dict(asset_id=name,selected=d["blocked"],blocked=d["blocked"])
            rows.append(dict(field(self.schema,k,v,t["image_id"]),object_id=name))
        if short:
            if self.damage==at:
                v=rows[0]["facts"]["reading"]
                v["selected"]=not v["selected"]
            if isinstance(self.damage,tuple) and self.damage[0]=="echo":
                pending=list(SITES[SITES.index(at)+1:])
                if self.damage[1]=="reverse":
                    pending.reverse()
                return dict(records=rows,pending=pending)
            if self.damage=="proposal":
                return dict(records=rows,next_action=dict(move_to="S4" if at=="S1" else "H"))
            if self.damage=="interrupt" and self.calls==2:
                return dict(records=rows,action=dict(type="move",goal="H",immediate=True))
            return dict(records=rows)
        hit=self.schema.single_target and any(r["facts"]["reading"]["selected"] for r in rows)
        goal="H" if hit or at=="S4" else SITES[int(at[1:])]
        return dict(records=rows,action=dict(type="move",goal=goal))


def exercise(cfg,method,hit=2,mode="follow",damage=None):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        settings=public_controls(cfg)
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
        flight.visited={}
        robot=control.RowRobot(flight,measured(),settings,root)
        actor=CameraActor(method,cfg,hit,mode,damage)
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            report,_=control.run(robot,cfg["instruction"],root,lambda *args,**kw:None,cfg["deadline"],
                 model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,started=monotonic())
        rows=target_records(robot.ledger,report["records"])
        assert report["outcome"]=="accepted" and robot.ledger.permits("H")
        assert not robot.ledger.conflict and not robot.ledger.violations
        truth=reference(cfg,actor.devices)
        assert len(rows)==len(truth)
        for row in rows:
            pic=row["evidence_image_id"]
            links={pic:dict(key=read(root/(pic+".json"))["key"],valid=True)}
            k,v,_=item(row,SITES,cfg["transfer"]["family"],linked=links)
            assert truth.pop(k)==v
        return actor.roles,flight.route,lines(root/"scheduler.jsonl")


class Commission(TestCase):
    def test_scope_and_provenance(self):
        for cfg in CASES:
            self.assertIsNone(fixture(cfg))
            t=public_controls(cfg)["inspection"]
            self.assertEqual(t.single_target,cfg is CASES[1])
            self.assertFalse({"seed","family","order","id","truth"}&set(public_controls(cfg)))
            invalid=deepcopy(cfg)
            invalid["transfer"]["public_names"].reverse()
            with self.assertRaises(ValueError):
                fixture(invalid)
            invalid=deepcopy(cfg)
            invalid["transfer"]["scope"]="all" if t.single_target else "one"
            with self.assertRaises(ValueError):
                fixture(invalid)
        t=public_controls(CASES[1])["inspection"]
        r=dict(asset_id=t.target,selected=True,box_count=1,order_count=dict(t.orders)[t.target])
        a=field(t,"S2",r,"pic")
        self.assertTrue(t.fields(a,SITES))
        for bad in (dict(r,order_count=999),dict(r,box_count=True),dict(r,selected=False),dict(r,asset_id="BAY-01")):
            self.assertFalse(t.fields(field(t,"S2",bad,"pic"),SITES))
        for links in ({},{"pic":dict(key="S3",valid=True)},{"pic":dict(key="S2",valid=False)}):
            self.assertIsNone(item(a,SITES,"locate_order",linked=links))

    def test_grant_requires_real_first_action_and_can_be_revoked(self):
        t=public_controls(CASES[0])["inspection"]
        robot=SimpleNamespace(ledger=Ledger(SITES,"live",schema=t),intent=Intention(),
              scene={"catalog":{"scene_conditions":dict(dynamic=False)}},log=lambda *a,**k:None)
        work=dict(sweep=list(SITES),finish="H",detail_if="none",on_read="follow",
                  on_finish="return_verified",on_survey="group")
        command=dict(work=work,action=dict(type="move",goal="S1"))
        for r in (dict(command,work=None),dict(command,work=dict(work,on_read="bad")),
                  dict(command,work=dict(work,on_finish="cancel")),dict(command,records=[{}]),
                  dict(command,action=dict(type="move",goal="S1",immediate=True))):
            update(robot,r,"S1",first=True)
            self.assertFalse(robot.camera_order)
        update(robot,command,"S2",first=True)
        self.assertFalse(robot.camera_order)
        robot.intent=update(robot,command,"S1",first=True)
        self.assertEqual(robot.camera_order,SITES)
        robot.intent=update(robot,dict(work=None),"S1",first=False)
        self.assertFalse(robot.camera_order or robot.intent.order)
        self.assertFalse(reader_shape(dict(records=[dict(evidence_image_id="old")]),"now"))
        self.assertFalse(reader_shape(dict(records=[dict(evidence_image_id="now")],work=work),"now"))

    def test_camera_proposal_cannot_override_the_grant(self):
        for cfg in CASES:
            roles,route,log=exercise(cfg,"flexed",damage="proposal")
            moves=[e for e in log if e["event"]=="commissioned-action"]
            self.assertEqual([e["goal"] for e in moves],
                ["S2","S3","S4","H"] if cfg is CASES[0] else ["S2","H"])
            self.assertTrue(all(e["ignored_proposal"] for e in moves))
            self.assertEqual(roles,["read"]*len(moves))
            roles,route,log=exercise(cfg,"flexed",damage="interrupt")
            self.assertEqual(roles[0],"read")
            self.assertTrue(roles[1:] and set(roles[1:])=={"ordinary"})
            self.assertFalse(any(e["event"]=="commissioned-action" for e in log))
        p=dict(records=[dict(evidence_image_id="photo")])
        for v in (dict(type="submit"),dict(type="abort"),dict(immediate=True),
                  dict(type="move",work=None),dict(type="move",report={}),"H",None,{}):
            self.assertFalse(reader_shape(dict(p,next_action=v),"photo"))
        self.assertFalse(reader_shape(dict(p,next_action={"move":"S3"},work=None),"photo"))
        self.assertFalse(reader_shape(dict(p,work=None),"photo"))
        self.assertFalse(reader_shape(dict(p,report={}),"photo"))

    def test_observation_and_duration_are_revealed_after_the_move_choice(self):
        from scripts.flexed_v8_cross import controlled_clocks
        for cfg in CASES:
            poses=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
            legs=[(k,4.,.3) for k in SITES]
            def simulate(move,durations,actual=legs):
                return controlled_clocks(cfg,poses,SITES,measured(),7.,actual,12.,durations,move=move,reader=True)
            a=simulate(True,[4.]*4)
            b=simulate(True,[4.,4.,4.,20.])
            self.assertEqual(a["events"],b["events"])
            same=measured()
            same["single_control"]=deepcopy(same["commissioned"])
            for move in (True,False):
                self.assertEqual(simulate(move,[4.]*4),
                    controlled_clocks(cfg,poses,SITES,same,7.,legs,12.,[4.]*4,move=move,reader=False))
            if cfg is CASES[1]:
                first=simulate(True,[12.]*4,legs[:1])
                self.assertEqual(a["events"][:1],first["events"])
                self.assertTrue(first["supported"])
                self.assertFalse(first["events"][0]["move"])
            else:
                self.assertTrue(any(v["move"] for v in a["events"]))
                self.assertLess(a["seconds"],simulate(False,[4.]*4)["seconds"])
                with self.assertRaises(ValueError):
                    simulate(True,[5.]*4,legs[:3])
            with self.assertRaises(ValueError):
                simulate(True,[4.,4.,4.,45.])

    def test_alternative_clock_only_after_explicit_permission(self):
        for cfg in CASES:
            o=dict(cfg["policy"],single_target=cfg is CASES[1],single_pass_camera=True,unknown_position=True)
            c=Costs(dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"]),measured())
            s=State(SITES,{},"S1",0.,680.,12,2,220.,verified_finish=True,collective_tails=((),))
            grant=Intention(order=SITES,on_finish=True,on_survey=True)
            start=whole(s,c,o,grant,"flexed")
            usual=adjust(start,s,c,o)
            delegated=adjust(start,s,c,dict(o,commissioned=True))
            self.assertEqual(usual["proof"],delegated["proof"])
            self.assertEqual(usual["selected"],"single" if o["single_target"] else "combine")
            self.assertEqual(delegated["selected"],"single")
            self.assertLess(delegated["delegated_single_s"],delegated["ordinary_single_s"])
            c.prior["commissioned"][1]["status"]="timeout"
            self.assertEqual(adjust(start,s,c,dict(o,commissioned=True))["why"],"missing-role-support")

    def test_time_pool_follows_required_work_without_changing_authority(self):
        from research.flexed_v8.mobile import select
        from dataclasses import replace
        cfg=FILTERS[0]
        opt=dict(cfg["policy"],single_pass_camera=True,unknown_position=True,
                 commissioned=True,match_field_demand=True,single_target=False)
        s=State(SITES,{},"S1",0.,680.,12,1,220.,verified_finish=True,collective_tails=((),))
        grant=Intention(order=SITES,on_finish=True,on_survey=True)
        poses=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
        h=measured()
        self.assertEqual(camera_samples(h,dict(opt,single_target=True)),h["commissioned"])
        self.assertEqual([v["duration"] for v in camera_samples(h,opt)],[7.]*4)
        def proposal(history,options=opt,permission=grant):
            c=Costs(poses,history)
            base=whole(s,c,options,permission,"flexed")
            return adjust(base,s,c,options)
        yes=proposal(h)
        self.assertEqual(yes["selected"],"combine")
        quicker=deepcopy(h)
        for v in quicker["whole_surveys"]:
            v["single"]=4.
        no=proposal(quicker)
        self.assertEqual(no["selected"],"single")
        self.assertEqual(yes["proof"],no["proof"])
        self.assertEqual(yes["camera_history"],"all attributes")
        self.assertEqual(proposal(h,permission=replace(grant,on_survey=False))["selected"],"single")
        self.assertEqual(proposal(h,options=dict(opt,commissioned=False))["selected"],"combine")
        absent=deepcopy(h)
        absent.pop("whole_surveys")
        self.assertFalse(camera_samples(absent,opt))
        self.assertEqual(select(s,Costs(poses,absent),opt)["selected"],"wait")
        self.assertEqual(select(s,Costs(poses,h),opt)["selected"],"advance-survey")
        for bad in (dict(kind="search"),dict(valid=False),dict(group="g2"),dict(usable=False),
                    dict(single=0.),dict(single=float("inf")),dict(single=True)):
            altered=deepcopy(h)
            altered["whole_surveys"][0].update(bad)
            self.assertFalse(camera_samples(altered,opt))
        # With authority refused, a cheap delegated clock is never priced.
        ordinary=proposal(quicker,options=dict(opt,commissioned=False))
        self.assertNotIn("delegated_single_s",ordinary)

    def test_delegate_or_decline(self):
        for cfg in CASES:
            for hit in ((1,2,3,4) if cfg is CASES[1] else (4,)):
                for mode in ("follow","cancel"):
                    roles,route,log=exercise(cfg,"flexed",hit,mode)
                    self.assertEqual(roles,["read" if mode=="follow" else "ordinary"]*hit)
                    actions=[e for e in log if e["event"]=="commissioned-action"]
                    self.assertEqual(len(actions),hit if mode=="follow" else 0)
                    if actions:
                        self.assertEqual([e["goal"] for e in actions],[*SITES[1:hit],"H"])
                    self.assertEqual(route[-1],"H")

    def test_conflicting_public_selection_never_closes_coverage(self):
        cfg=CASES[0]
        t=public_controls(cfg)["inspection"]
        for at in ("S1","S4"):
            for flag in (True,False):
                r=dict(asset_id="CP-01",blocked=flag,selected=not flag)
                row=field(t,at,r,"pic")
                self.assertFalse(t.fields(row,SITES))
                self.assertIsNone(item(row,SITES,"blocked_exit",linked={"pic":dict(key=at,valid=True)}))
            roles,route,log=exercise(cfg,"flexed",damage=at)
            self.assertTrue(any(e["event"]=="read-control-returned" for e in log))
            self.assertFalse(any(e["event"]=="commissioned-action" and e["site"]==at for e in log))
            self.assertEqual(roles[-1],"ordinary")
            self.assertEqual(route[-1],"H")

    def test_abstention_or_revocation_is_not_a_negative(self):
        for cfg in CASES:
            for damage in (dict(records=[]),dict(records=[],work=None),
                           dict(records=[],action={"type":"move","goal":"H"})):
                roles,route,log=exercise(cfg,"flexed",damage=damage)
                self.assertEqual(roles[0],"read")
                self.assertTrue(roles[1:] and set(roles[1:])=={"ordinary"})
                self.assertFalse(any(e["event"]=="commissioned-action" for e in log))
                self.assertTrue(any(e["event"]=="read-control-returned" for e in log))
                if cfg is CASES[0]:
                    self.assertEqual([e["previous"] for e in log if e["event"]=="read-control-recheck"],["S1"])
                self.assertEqual(route[-1],"H")

    def test_live_filter_is_only_an_extra_guard(self):
        for cfg in FILTERS+ORDERS:
            self.assertIsNone(fixture(cfg))
            sensor=public_controls(cfg)["inspection"]
            self.assertIsNone(sensor.report_if_true)
            self.assertIsInstance(sensor,FilterSurvey)
            for tests in ([], [["wrong","=",True]],[["box_count",">",20]], [["blocked","=",0]]):
                with self.assertRaises(ValueError):
                    sensor.bind_tests(tests)
            roles,_,log=exercise(cfg,"flexed")
            self.assertEqual(roles,["read"]*4)
            self.assertEqual(len([e for e in log if e["event"]=="commissioned-action"]),4)
            roles,_,log=exercise(cfg,"flexed",damage="missing-tests")
            self.assertEqual(roles,["ordinary"]*4)
            roles,_,log=exercise(cfg,"flexed",damage="S1")
            self.assertEqual(roles[0],"read")
            self.assertTrue(set(roles[1:])=={"ordinary"})
            self.assertTrue(any(e["event"]=="read-control-returned" for e in log))

    def test_echo_never_grants_a_route_or_completes_an_unobserved_site(self):
        from research.flexed_v8.commission import evidence_reply
        for cfg in FILTERS+ORDERS:
            roles,route,log=exercise(cfg,"flexed",damage=("echo","current"))
            self.assertEqual(roles,["read"]*4)
            self.assertEqual([e["goal"] for e in log if e["event"]=="commissioned-action"],["S2","S3","S4","H"])
            self.assertEqual(sum(e["event"]=="reader-echo" for e in log),4)
            roles,route,log=exercise(cfg,"flexed",damage=("echo","reverse"))
            self.assertEqual(roles[0],"read")
            self.assertTrue(roles[1:] and set(roles[1:])=={"ordinary"})
            self.assertFalse(any(e["event"]=="commissioned-action" for e in log))
        s=public_controls(ORDERS[0])["inspection"]
        book=Ledger(SITES,"e",schema=s)
        book.offer=SITES
        robot=SimpleNamespace(camera_order=SITES,intent=SimpleNamespace(order=SITES,on_finish=True),ledger=book)
        sample=dict(records=[dict(evidence_image_id="x")],pending=list(SITES[1:]))
        copied=deepcopy(sample)
        self.assertEqual(evidence_reply(robot,sample,"S1"),dict(records=sample["records"]))
        self.assertEqual(copied,sample)
        self.assertFalse(book.permits("H"))
        for extra in (dict(pending=[]),dict(pending="S2"),dict(pending=["S2","S2","S4"]),
                      dict(pending=["S2","S3","H"]),dict(work=None),dict(action={}),dict(stop=True),dict(report={})):
            r=dict(sample,**extra)
            self.assertIs(evidence_reply(robot,r,"S1"),r)
            self.assertFalse(reader_shape(r,"x"))
        for k in ("S2","H"):
            self.assertIs(evidence_reply(robot,sample,k),sample)
        robot.camera_order=()
        self.assertIs(evidence_reply(robot,sample,"S1"),sample)

    def test_counts_are_bound_to_public_ids_not_camera_or_row_order(self):
        from research.flexed_v8.commission import user_counts
        from scripts.flexed_v8_cross import order_trial
        from itertools import permutations
        for cfg,op in zip(ORDERS,("<",">")):
            s=public_controls(cfg)["inspection"]
            keys=s.registry
            expected=dict(s.orders)
            self.assertNotIn("provided_counts",cfg["transfer"])
            h,entries=cfg["instruction"].split("订单：")
            lines=entries.split("；")
            for rows in permutations(lines):
                self.assertEqual(user_counts(h+"订单："+"；".join(rows),keys),expected)
            for text in (entries+"；"+lines[0],entries.replace(keys[0],keys[1]),
                         "；".join(lines[1:]),entries.replace("需要","需要0",1),
                         entries.replace(keys[-1],keys[-1]+"0"),entries+"x"):
                with self.assertRaises(ValueError):
                    FilterSurvey.from_task(cfg["transfer"],h+"订单："+text)
            for terms in ([["box_count",op,expected[keys[0]]]],[["order_count","=",2]],[]):
                with self.assertRaises(ValueError):
                    s.bind_tests(terms)
            tests=[["box_count",op,"order_count"]]
            readings=[dict(name=k,measurement=expected[k]+delta,pic="p"+k)
                      for k,delta in zip(keys,(0,-1,1,0))]
            for order in permutations(readings):
                result=order_trial(s,tests,order)
                self.assertTrue(result.settled)
                self.assertEqual(result.selected,(keys[1 if op=="<" else 2],))
                self.assertFalse(order_trial(s,tests,order[:-1]).settled)
            for duplicate in (dict(name=keys[0]),dict(pic="p"+keys[0])):
                with self.assertRaises(ValueError):
                    order_trial(s,tests,readings[:-1]+[dict(readings[-1],**duplicate)])
            source=field(s,"S2",dict(asset_id=keys[0],order_count=expected[keys[0]],box_count=1,selected=False),"p")
            for field_name in ("box_count","order_count"):
                for bad in (True,False,None,1.0,-1):
                    altered=deepcopy(source)
                    altered["facts"]["reading"][field_name]=bad
                    self.assertIsNone(item(altered,SITES,cfg["transfer"]["family"],
                                            linked={"p":dict(key="S2",valid=True)}))
                    self.assertFalse(s.fields(altered,SITES))

    def test_independent_check_rejects_wrong_direction_and_keeps_missing_unknown(self):
        from scripts.flexed_v8_cross import first_filter_checks
        import json
        with TemporaryDirectory() as work:
            root=Path(work)
            p=root/"private/robot"
            p.mkdir(parents=True)
            for cfg,op,wrong in zip(ORDERS,("<",">"),(">","<")):
                for comparison,ok in ((op,True),(wrong,False),(op+"=",False)):
                    tests=[["box_count",comparison,"order_count"]]
                    (p/"model_calls.jsonl").write_text(json.dumps(dict(output=dict(work=dict(tests=tests))))+"\n")
                    result=first_filter_checks(root,cfg)
                    self.assertEqual(len(result["checks"]),24)
                    self.assertIs(result["boundary_ok"],ok)
                    self.assertFalse(result["issued"])
                corrupted=deepcopy(cfg)
                corrupted["instruction"]=cfg["instruction"].replace("1箱","9箱")
                devices=[dict(identity=n,box_count=1,order_count=999)
                         for n in cfg["transfer"]["public_names"]]
                with self.assertRaises(ValueError):
                    reference(corrupted,devices)

    def test_postflight_checks_do_not_invent_a_declined_filter(self):
        from scripts.flexed_v8_cross import first_filter_checks
        import json
        with TemporaryDirectory() as work:
            root=Path(work)
            p=root/"private/robot"
            p.mkdir(parents=True)
            target=p/"model_calls.jsonl"
            for cfg in FILTERS:
                key=cfg["transfer"]["properties"][0]
                op,v=("=",False) if key=="blocked" else (">",2)
                for test,expected in ((None,None),([[key,op,v]],True),([[key,op,True if key=="blocked" else 20]],False)):
                    data={"output":{"work":{"tests":test}}}
                    target.write_text(json.dumps(data)+"\n")
                    summary=first_filter_checks(root,cfg)
                    self.assertIs(summary["boundary_ok"],expected)
                    self.assertFalse(summary["issued"])
                    self.assertEqual(summary["reads"],0)

    def test_only_the_record_accepted_at_the_receipt_is_reused(self):
        from scripts.flexed_v8_cross import accepted_rows
        s=public_controls(FILTERS[0])["inspection"]
        name=s.registry[0]
        book=Ledger(SITES,"v",schema=s)
        meta={"pic":dict(epoch="v",key="S1",received=2.,camera_begin=1.,sha256="abc")}
        invalid=field(s,"S1",dict(asset_id=name,box_count=2),"pic")
        valid=field(s,"S1",dict(asset_id=name,box_count=3,selected=True),"pic")
        retained=accepted_rows(book,dict(records=[invalid,valid]),meta,3.,["S1"])
        self.assertEqual(retained,[valid])
        with self.assertRaises(ValueError):
            accepted_rows(book,dict(records=[invalid]),meta,3.,["S1"])

    def test_filter_is_derived_from_the_answer_only(self):
        for cfg,a,b,u in zip(FILTERS,([">",2],["=",False]),([">=",2],["=",True]),(2,False)):
            s=public_controls(cfg)["inspection"]
            k=s.properties[0]
            first=s.bind_tests([[k,*a]])
            changed=s.bind_tests([[k,*b]])
            name=s.registry[0]
            def holds(g,v):
                tip=field(s,"S1",v,"p")
                return agrees(g,dict(records=[tip]),"p")
            for value in (False,True):
                v={k:u,"asset_id":name,"selected":value}
                self.assertNotEqual(holds(first,v),holds(changed,v))
                self.assertFalse(holds(first,dict(asset_id=name,selected=value)))

    def test_public_scope_for_other_controllers(self):
        from experiments.flexible_execution.adapters.original_controller import upstream
        try:
            upstream()
        except FileNotFoundError:
            self.skipTest("Pinned original absent")
        for cfg in CASES+FILTERS+ORDERS:
            roles,_,_=exercise(cfg,"original")
            self.assertEqual(roles,["ordinary"]*(2 if cfg is CASES[1] else 4))

    @skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"Pinned TypeFly absent")
    def test_typefly(self):
        for cfg,n in zip(CASES+FILTERS+ORDERS,(4,2,4,4,4,4)):
            self.assertEqual(exercise(cfg,"typefly")[0],["read"]*n)

    @skipUnless((REFERENCE/"SRDrone").exists(),"Pinned SRDrone absent")
    def test_srdrone(self):
        for cfg,n in zip(CASES+FILTERS+ORDERS,(4,2,4,4,4,4)):
            self.assertEqual(exercise(cfg,"srdrone")[0],["read"]*n)
