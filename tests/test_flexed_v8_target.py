"""Scripted counterexamples. No simulator answer is supplied to a live planner."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.decision_clocks import adjust
from research.flexed_v8.inspection import stations
from research.flexed_v8.target_referee import named_reference,named_item
from research.flexed_v8.mobile import Ledger,State,Costs,select
from research.flexed_v8.referee import lines,read
from research.flexed_v8.survey_completion import whole
from research.flexed_v8.target_scope import target_records
from research.flexed_v8.intent import Intention
from scripts.flexed_v8_row import public_controls,fixture
from test_flexed_v8_cross import SITES,Flight,field
from test_flexed_v8_mobile import Replies,REFERENCE,PYTHON,MAP
from test_flexed_v8_survey_scope import history

CASES=[read("config/flexed_v8_cross_%d.json"%i) for i in (10,11,12,13)]


def setup(cfg,hit):
    t=public_controls(cfg)["inspection"]
    order=list(t.registry)
    order.remove(t.target)
    order.insert(hit-1,t.target)
    return [dict(identity=n,box_count=i+1,color="red",blocked=i%2==0,
                 approach_obstructions=["vehicle"] if i%2==0 else []) for i,n in enumerate(order)]


def reading(sensor,example):
    match=example["identity"]==sensor.target
    rec=dict(asset_id=example["identity"],selected=match)
    if match:
        rec.update({n:example[n] for n in sensor.properties})
    return rec


def clocks(single=7.,group=11.):
    prior=history(single,group)
    prior["decision_clocks"]=dict(blocks=[
        dict(block=i,series=[[single]*4,[single]*4],startup_failed=0,after_entry_failed=False)
        for i in range(4)],paired=[dict(block=i,valid=True,seconds=group) for i in range(2)])
    return dict(prior,leg_span=4.5)


class Search(Replies):
    def __init__(self,method,cfg,devices,group,grant):
        super().__init__(method)
        self.schema=public_controls(cfg)["inspection"]
        self.devices=devices
        self.group=group
        self.grant=grant
        self.request_budget.limit=14
        self.widths=[]

    def request(self,prompt,data,images):
        self.calls+=1
        if self.calls>8:
            raise AssertionError("Target not recognized by the controller")
        if any(k in prompt for k in ("裂纹","crack judgment","D2","cracked")):
            raise AssertionError("Wrong sensor")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.035)
        if self.calls==1:
            if self.method=="typefly":
                # Exercise the original interpreter, including a non-leading hit.
                visit=("v('S1');v('S2');_1=p('S1|S2');" if self.group else "_1=i('S1');")
                tail=SITES[2:] if self.group else SITES[1:]
                code=visit+"?iv('found')==True{g('H');s();}"+''.join(
                    "i('%s');?iv('found')==True{g('H');s();}"%s for s in tail)
                self.preview_queue.put('{"program":"'+code+'"}')
                sleep(.03)
                return dict(program=code)
            if self.method=="srdrone":
                branch="<Sequence><Visit name='S1'/><Visit name='S2'/><Probe name='S1|S2'/><Visible name='found'/></Sequence>" if self.group else ""
                branch+=''.join("<Sequence><Inspect name='%s'/><Visible name='found'/></Sequence>"%s for s in (SITES[2:] if self.group else SITES))
                return dict(xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence><Fallback>"+
                       branch+"</Fallback><Goto name='H'/><Submit/></Sequence></BehaviorTree></root>")
            result=dict(action=dict(type="move",goal="S1"))
            if self.method=="flexed":
                result["work"]=dict(sweep=list(SITES),finish="H",detail_if="none",
                                    on_finish="return_verified",on_survey="group") if self.grant else None
            return result
        k=data["geometry"]["station"]
        if k=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",
                    records=[r for r in data["records"] if r["facts"]["reading"]["selected"]]))
        tasks=data.get("question_photos") or data.get("pending_surveys") or [
            dict(station=k,image_id=data["current_image_id"])]
        self.widths.append(len(tasks))
        rows=[]
        for t in tasks:
            key=t.get("station") or t["view"]
            r=reading(self.schema,self.devices[int(key[1:])-1])
            obj=r["asset_id"] if self.schema.accept_asset_ref else key
            rows.append(dict(field(self.schema,key,r,t["image_id"]),object_id=obj))
        if self.method in ("srdrone","typefly"):
            return dict(records=rows)
        hit=any(r["facts"]["reading"]["selected"] for r in rows)
        step="H" if hit else SITES[int(k[1:])]
        return dict(records=rows,action=dict(type="move",goal=step))


def execute(cfg,method,hit,*,group=False,grant=False):
    with TemporaryDirectory() as temp:
        root=Path(temp)
        settings=public_controls(cfg)
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
        flight.visited={}
        robot=control.RowRobot(flight,clocks(),settings,root)
        actor=Search(method,cfg,setup(cfg,hit),group,grant)
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            report,_=control.run(robot,cfg["instruction"],root,lambda *args,**kw:None,cfg["deadline"],
                 model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,
                 started=monotonic())
        rows=target_records(robot.ledger,report["records"])
        assert report["outcome"]=="accepted" and len(rows)==1
        assert robot.ledger.permits("H") and not robot.ledger.conflict and not robot.ledger.violations
        truth=named_reference(cfg,actor.devices)
        k,v,pic=named_item(rows[0],SITES,cfg["transfer"]["family"])
        assert truth=={k:v} and read(root/(pic+".json"))["key"]==k
        return flight.route,actor.widths,lines(root/"scheduler.jsonl")


class Named(TestCase):
    def test_target_must_be_bound_complete_and_unique(self):
        for cfg in CASES:
            self.assertIsNone(fixture(cfg))
            t=public_controls(cfg)["inspection"]
            book=Ledger(SITES,"v",schema=t)
            data=setup(cfg,2)
            item=reading(t,data[1])
            other=reading(t,data[0])
            def put(k,r,where=None):
                reply=field(t,k,r,k)
                observed={k:dict(received=1,sha256="test",key=where or k,epoch="v")}
                return book.accept(dict(records=[reply]),observed,2.)
            for n in item:
                self.assertFalse(put("S2",{k:v for k,v in item.items() if k!=n}))
            self.assertFalse(put("S2",dict(item,selected=False)))
            self.assertFalse(put("S1",dict(other,selected=True)))
            self.assertFalse(put("S1",dict(other,blocked=True)))
            self.assertFalse(put("S2",item,"S1"))
            self.assertEqual(put("S1",other),["S1"])
            self.assertFalse(book.permits("H"))
            self.assertFalse(book.permits("D1"))
            self.assertEqual(put("S2",item),["S2"])
            self.assertTrue(book.permits("H"))
            self.assertFalse(book.permits("D2"))
            self.assertFalse(book.remaining({}))
            self.assertEqual(put("S4",item),["S4"])
            self.assertFalse(book.permits("H"))
            for instruction in (t.target+"0",t.target+" "+other["asset_id"],"未指定"):
                with self.assertRaises(ValueError):
                    public_controls(dict(cfg,instruction=instruction))
            changed=deepcopy(cfg)
            changed["transfer"]["public_names"].reverse()
            with self.assertRaises(ValueError):
                fixture(changed)

    def test_aliases_require_a_real_attachment_and_exact_name(self):
        for cfg in CASES[2:]:
            t=public_controls(cfg)["inspection"]
            item=reading(t,setup(cfg,2)[1])
            row=dict(field(t,"S2",item,"pic"),object_id=t.target)
            meta=dict(received=1,sha256="bound",key="S2",epoch="v",valid=True)
            sources={"pic":meta}
            for mod,images in [(dict(row,object_id=t.target+"x"),sources),
                               (dict(row,evidence_image_id="other"),sources),
                               (dict(row,object_id=next(n for n in t.registry if n!=t.target)),sources),
                               (row,{}),(row,{"pic":dict(meta,received=3)}),
                               (row,{"pic":dict(meta,epoch="earlier")}),
                               (dict(row,object_id="S3"),sources)]:
                b=Ledger(SITES,"v",schema=t)
                self.assertFalse(b.accept(dict(records=[mod]),images,2))
                self.assertFalse(b.permits("H"))
            b=Ledger(SITES,"v",schema=t)
            self.assertEqual(b.accept(dict(records=[row]),sources,2),["S2"])
            self.assertTrue(b.permits("H"))
            self.assertEqual(row["object_id"],t.target)
            rep=dict(outcome="accepted",include_verified=True,records=[row])
            self.assertIsNotNone(b.verified_records(rep))
            wrong=dict(row,evidence_image_id="other")
            self.assertIsNone(b.verified_records(dict(rep,records=[wrong])))
            kind=cfg["transfer"]["family"]
            self.assertIsNone(named_item(row,SITES,kind))
            self.assertIsNone(named_item(row,SITES,kind,linked={"pic":dict(meta,valid=False)}))
            self.assertEqual(named_item(row,SITES,kind,linked=sources)[0],"S2")
            # Repeated delivery and fake rows are not silently erased.
            self.assertEqual(len(target_records(b,[row,row])),2)
            self.assertEqual(target_records(b,[wrong]),[wrong])
            self.assertNotIn("S2",t.registry)

    def test_replanning_with_a_qualified_negative_requires_the_original_image(self):
        import json
        from scripts.flexed_v8_mobile_resume import bound_search_exclusion
        from research.flexed_v8.history import digest
        cfg=CASES[2]
        with TemporaryDirectory() as root:
            ep=Path(root)
            robot=ep/"private/robot"
            robot.mkdir(parents=True)
            name="onboard_0002"
            frame=robot/(name+".jpg")
            frame.write_bytes(b"fixture")
            meta=dict(key="S1",image_id=name,received=4.,sha256=digest(frame))
            (robot/(name+".json")).write_text(json.dumps(meta))
            (ep/"masks.json").write_text(json.dumps({name:dict(site="S1",valid=True,sha256=digest(frame))}))
            log=robot/"scheduler.jsonl"
            log.write_text(json.dumps(dict(event="receipt",call=3,accepted=["S1"],source_ids=[name]))+"\n")
            entry=dict(view="S1",image_id=name)
            image=dict(current_image_id=name)
            job=dict(image_sha256=[digest(frame)],input=image,dispatched_monotonic_seconds=5.)
            obs=dict(selected=False,asset_id="BAY-01")
            row=dict(object_id="BAY-01",facts=dict(reading=obs),evidence_image_id=name)
            later=dict(job,dispatched_monotonic_seconds=51.,output=dict(records=[row]))
            def check(one=entry,next_job=later):
                return bound_search_exclusion(ep,cfg,one,job,next_job,3)
            self.assertTrue(check())
            self.assertFalse(check(dict(entry,view="S2")))
            self.assertFalse(check(next_job=dict(later,image_sha256=["different"])))
            self.assertFalse(check(next_job=dict(later,input=dict(current_image_id="older"))))
            self.assertFalse(check(next_job=dict(later,output=dict(records=[]))))
            self.assertFalse(check(next_job=dict(later,output=dict(records=[row,row]))))
            self.assertFalse(check(next_job=dict(later,output=dict(records=[
                 dict(row,object_id="BAY-02")]))))
            frame.write_bytes(b"changed")
            self.assertFalse(check())

    def test_two_distinct_effects_use_the_same_frontier(self):
        # The two tasks have identical legal motion and the same role
        # clocks. An early exit changes the cost, not the permission.
        for cfg in CASES[:2]:
            o=dict(cfg["policy"],single_target=True,single_pass_camera=True)
            poses=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
            c=Costs(poses,clocks(8.,10.))
            s=State(SITES,{},"S1",0.,680.,12,2,220.,verified_finish=True,collective_tails=((),))
            grant=Intention(order=SITES,on_finish=True,on_survey=True)
            start=whole(s,c,o,grant,"flexed")
            all_rows=adjust(start,s,c,dict(o,single_target=False))
            one_row=adjust(start,s,c,o)
            self.assertEqual(all_rows["proof"],one_row["proof"])
            self.assertEqual(all_rows["selected"],"combine")
            self.assertEqual(one_row["selected"],"single")
            # Stopping cost is a live comparison, not a blanket ban on groups.
            slow=Costs(poses,clocks(24.,10.))
            yes=adjust(whole(s,slow,o,grant,"flexed"),s,slow,o)
            self.assertEqual(yes["selected"],"combine")
            no=replace(grant,on_survey=False)
            self.assertEqual(adjust(whole(s,slow,o,no,"flexed"),s,slow,o)["selected"],"single")

    def test_measured_after_target_work_is_not_all_exposed(self):
        from scripts.flexed_v8_cross import search_path
        grade=dict(required=1,adopted=[],evidence=dict(S1=dict(call=2,camera=4.,returned=8.)))
        row=dict(passed=True,elapsed_s=15.,adopted=0)
        jobs=[(0.,1.,"model",1),(5.,8.,"model",2)]
        body=[(1.,4.,"move","S1"),(4.,5.,"photo","S1"),(5.5,9.,"move","S2"),
              (9.,10.,"photo","S2"),(10.,15.,"move","H")]
        r=search_path(row,grade,jobs,body,0.)
        self.assertEqual(r["onward_sites"],["S2"])
        self.assertEqual(r["after_image_body_s"],4.5)
        self.assertEqual(r["after_image_overlap_s"],2.5)
        self.assertEqual(r["after_image_uncovered_s"],2.)
        self.assertEqual(r["home_and_report_s"],5.)
        with self.assertRaises(ValueError):
            search_path(row,grade,[(4.,8.,"model",2)],body,0.)
        self.assertNotIn("target",search_path(dict(row,passed=False),grade,jobs,body,0.))

    def test_wait_or_advance_must_depend_on_possible_early_exit(self):
        for cfg in CASES:
            o=dict(cfg["policy"],single_target=True,single_pass_camera=True)
            poses=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
            c=Costs(poses,clocks())
            s=State(SITES,{},"S1",.01,680.,12,2,220.,verified_finish=True,collective_tails=((),))
            grant=Intention(order=SITES,on_finish=True,on_survey=True)
            result=adjust(whole(s,c,o,grant,"flexed"),s,c,o)
            self.assertEqual(result["selected"],"single")
            a=select(s,c,o)
            self.assertEqual(a["selected"],"advance-survey")
            self.assertEqual(a["conditional_hit_mass"],.25)
            variants=(dict(verified_finish=False),dict(remaining=5.),dict(sends=1),dict(shutter=False),dict(age=48.))
            for delta in variants:
                self.assertEqual(select(replace(s,**delta),c,o)["selected"],"wait")
            fast=clocks()
            fast["mobile"]=[dict(v,duration=.08) for v in fast["mobile"]]
            self.assertEqual(select(s,Costs(poses,fast),o)["selected"],"wait")
            self.assertEqual(select(s,c,o,"without-early")["selected"],"wait")
            later=replace(s,facts={"S1":False,"S2":False},at="S3",images=3)
            self.assertEqual(select(later,c,o)["conditional_hit_mass"],.5)

    def examples(self,method):
        for cfg in CASES:
            for i in range(1,5):
                route,widths,log=execute(cfg,method,i)
                self.assertEqual(route,[*SITES[:i],"H"])
                self.assertEqual(widths,[1]*i)
            if method in ("typefly","srdrone"):
                route,widths,log=execute(cfg,method,2,group=True)
                self.assertEqual(route,["S1","S2","H"])
                self.assertEqual(widths,[2])

    def test_original(self):
        from experiments.flexible_execution.adapters.original_controller import upstream
        try:
            upstream()
        except FileNotFoundError:
            self.skipTest("Pinned original controller absent")
        self.examples("original")

    @skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"TypeFly runtime absent")
    def test_typefly(self):
        self.examples("typefly")

    @skipUnless((REFERENCE/"SRDrone").exists(),"SRDrone runtime absent")
    def test_srdrone(self):
        self.examples("srdrone")

    def test_ordinary_search_and_receipt(self):
        self.examples("flexed")
        for cfg in CASES:
            for i in (1,2,3,4):
                route,widths,log=execute(cfg,"flexed",i,grant=True)
                # The test robot can cover a leg almost instantly. New timing
                # feedback is allowed to reverse the advance decision.
                choices=[e for e in log if e["event"]=="selection"]
                self.assertEqual(len(choices),i)
                self.assertEqual(choices[0]["selected"],"advance-survey")
                for n,r in enumerate(choices[:3]):
                    hit=1./(4-n)
                    self.assertAlmostEqual(r["conditional_hit_mass"],hit)
                    duration=r["next_approach_s"]+r["shutter_s"]
                    # Even if every flight overlaps, paying for a longer
                    # return can forbid an early start.
                    ceiling=(1-hit)*duration+hit*(r["home_here_s"]-r["home_after_s"])
                    if ceiling<=cfg["policy"]["margin"]:
                        self.assertEqual(r["selected"],"wait")
                overshoot=choices[-1]["selected"]=="advance-survey"
                self.assertEqual(route,[*SITES[:i+int(overshoot)],"H"])
                self.assertEqual(widths,[1]*i)
                self.assertTrue(any(e["event"]=="advance" for e in log))
                self.assertEqual(any(e["event"]=="search-overrun" for e in log),overshoot)
                self.assertTrue(any(e["event"]=="authorized-home-submit" for e in log))
