"""Same survey executive with numeric triggers, negative gates and real baseline interpreters."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.inspection import Inspection,stations
from research.flexed_v8.inspection_referee import expected,item,released
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_mobile import Replies,REFERENCE,PYTHON
from test_flexed_v8_survey_loop import Row,HISTORY

CONFIGS=tuple(read("config/flexed_v8_cross_0%d.json"%i) for i in (1,2))
SITES=tuple("S%d"%i for i in range(1,5))
COHORT=read("config/flexed_v8_cross_03.json")


def field(spec,key,value,name):
    return dict(object_id=key,evidence_image_id=name,facts={spec.name(key):value})


class Contract(TestCase):
    def test_native_values_separate_from_permission(self):
        for cfg in CONFIGS:
            spec=Inspection.load(cfg["transfer"])
            for value,allow in (((2,True),(3,False),(4,False),(0,True)) if spec.first=="box_count"
                                else ((False,True),(True,False))):
                ledger=Ledger(SITES,"v",schema=spec)
                claim=field(spec,"S1",value,"first")
                shown=dict(first=dict(received=1,sha256="a",key="S1",epoch="v"))
                self.assertEqual(ledger.accept(dict(records=[claim]),shown,2),["S1"])
                self.assertIs(ledger.permits("D1"),allow)
                self.assertEqual(ledger.rows["S1"],claim)
                self.assertEqual(item(claim,SITES,cfg["transfer"]["family"]),("S1",value,"first"))
                self.assertIs(released(cfg["transfer"]["family"],value),allow)
                self.assertFalse(ledger.permits("H"))
                if not allow:
                    continue
                v=False if spec.second=="extinguisher_present" else "BAY-22"
                shot=dict(second=dict(camera_begin=3,received=4,sha256="b",key="D1",epoch="v"))
                rec=field(spec,"D1",v,"second")
                self.assertEqual(ledger.accept(dict(records=[rec]),shot,5),["D1"])
                self.assertEqual(ledger.rows,{"S1":claim,"D1":rec})
                self.assertNotIn("D1",[q.name for q in ledger.outstanding])
                self.assertEqual(item(rec,SITES,cfg["transfer"]["family"]),("D1",v,"second"))

    def test_no_self_authorization_or_type_coercion(self):
        for cfg in CONFIGS:
            spec=Inspection.load(cfg["transfer"])
            bad=True if spec.first=="box_count" else 0
            good=2 if spec.first=="box_count" else False
            a=field(spec,"S1",good,"a")
            b=field(spec,"D1",False if good is False else "BAY-03","b")
            r=field(spec,"S1",bad,"a")
            shown={k:dict(camera_begin=.9,received=1,key=q,epoch="v",sha256=k) for k,q in (("a","S1"),("b","D1"))}
            book=Ledger(SITES,"v",schema=spec)
            self.assertFalse(book.accept(dict(records=[r]),shown,2))
            self.assertIsNone(item(r,SITES,cfg["transfer"]["family"]))
            self.assertEqual(book.accept(dict(records=[a,b]),shown,2),["S1"])
            self.assertTrue(book.violations)
            self.assertFalse(book.accept(dict(records=[b]),shown,3))
            self.assertNotIn("D1",book.rows)
            self.assertEqual(spec.fields(dict(b,object_id="S1"),SITES),[])
            self.assertFalse(book.accept(dict(work=dict(sweep=list(SITES),detail_if="cracked",finish="H")),{},4))
            self.assertFalse(book.offer)

    def test_independent_reference(self):
        v=[dict(box_count=2,identity="BAY-23",blocked=True,approach_obstructions=["vehicle"],
                extinguisher_present=True),dict(box_count=3,identity="BAY-12",blocked=False,
                approach_obstructions=[],extinguisher_present=False)]
        self.assertEqual(expected(CONFIGS[0],v),dict(S1=2,S2=3,D1="BAY-23"))
        self.assertEqual(expected(CONFIGS[1],v),dict(S1=True,S2=False,D2=False))

    def test_original_experiment_stays_separate(self):
        self.assertEqual(CONFIGS[0]["policy"],CONFIGS[1]["policy"])
        self.assertEqual(read("config/flexed_v8_mobile_23.json")["policy"],CONFIGS[0]["policy"])
        for cfg in CONFIGS:
            self.assertEqual(set(public_controls(cfg)),{"inspection","motion_budget","policy"})
            self.assertEqual(set(cfg["order"]),{"typefly","srdrone","original","flexed"})


class Flight(Row):
    def snapshot(self):
        v=self.goals[self.active]
        return dict(position={k:v[k] for k in "xyz"},yaw=v["yaw"])


class Synthetic(Replies):
    def __init__(self,method,spec,bits):
        super().__init__(method)
        self.request_budget.limit=14
        self.spec=spec
        self.bits=bits
        self.done={}
        self.observed={}
        self.separate_literals=False
        self.prompts=[]
        self.explicit=False
        self.record_end=False
        self.interrupt=None
        self.empty_record=False
        self.ask_widths=[]
    def request(self,prompt,data,images):
        self.calls+=1
        if self.calls>14:
            raise AssertionError("Unbounded call count")
        self.prompts.append(prompt)
        if "cracked" in prompt or "裂纹" in prompt or "crack judgment" in prompt:
            raise ValueError("Wrong domain text")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.055)
        if self.calls==1:
            if self.method=="typefly":
                if self.spec.collective and ("_1=i('S2')" in prompt or "?iv('S2')" not in prompt):
                    raise ValueError("Example would save a stale eligibility decision")
                code="".join("_1=i('%s');?_1==True{i('D%s');}"%(k,k[1:]) for k in SITES)+"g('H');s();"
                if self.spec.collective:
                    code=("".join("v('%s');"%k for k in SITES)+"p('S1|S2|S3|S4');"+
                          "".join("?iv('%s')==True{i('D%s');}"%(k,k[1:]) for k in SITES)+"g('H');s();")
                if self.separate_literals:
                    code=code.replace("S1|S2|S3|S4","S1'|'S2'|'S3'|'S4")
                self.preview_queue.put('{"program":"'+code+'"}')
                sleep(.06)
                return dict(program=code)
            if self.method=="srdrone":
                xml="".join("<Inspect name='{0}'/><Fallback><Inverter><Visible name='{0}'/></Inverter><Inspect name='D{1}'/></Fallback>".format(k,k[1:]) for k in SITES)
                if self.spec.collective:
                    xml=("".join("<Visit name='%s'/>"%k for k in SITES)+"<Probe name='S1|S2|S3|S4'/>"+
                         "".join("<Fallback><Inverter><Visible name='{0}'/></Inverter><Inspect name='D{1}'/></Fallback>".format(k,k[1:]) for k in SITES))
                return dict(xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>"+xml+
                            "<Goto name='H'/><Submit/></Sequence></BehaviorTree></root>")
            work=dict(sweep=list(SITES),finish="H",detail_if=self.spec.rule,on_owed="on_return",
                      on_order="any_released")
            if self.explicit:
                work=dict(sweep=list(SITES),finish="H",detail_if=self.spec.rule,
                          on_survey="group",after_survey=list(reversed(SITES)))
            return dict(work=work,action=dict(type="move",goal="S1"))
        where=data["geometry"]["station"]
        if where=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",records=data["records"]))
        targets=(data.get("question_photos") or data.get("pending_surveys") or data.get("pending_details")
                 or [dict(station=where,image_id=data["current_image_id"])])
        rows=[]
        self.ask_widths.append(len(targets))
        if len(targets)==4 and self.method=="flexed":
            if (len(images)!=4 or data["view_history"][0]["image_id"] in control.shown_ids(data)
                or [t["image_id"] for t in targets]!=control.shown_ids(data)):
                raise ValueError("Four target pictures were not retained")
        for t in targets:
            key=t.get("station") or t["view"]
            if "field" in t and (t["field"]!=self.spec.name(key) or t["object_id"]!=key):
                raise ValueError("Wrong field name")
            i=int(key[1:])-1
            if key.startswith("S"):
                value=(self.bits[i] if self.spec.collective else
                       (2 if self.bits[i] else 3) if self.spec.first=="box_count" else not self.bits[i])
                self.observed[key]=value
            else:
                if self.done.get("S"+key[1:]) is not True:
                    raise ValueError("No prior release")
                value="BAY-%02d"%(i+1) if self.spec.second=="asset_id" else False
            rows.append(field(self.spec,key,value,t["image_id"]))
            self.done[key]=self.spec.matches(value) if key.startswith("S") else True
        if self.spec.collective and set(self.observed)==set(SITES):
            best=(min if self.spec.op=="all_min" else max)(self.observed.values())
            self.done.update({k:x==best for k,x in self.observed.items()})
        if self.method in ("typefly","srdrone"):
            return dict(records=rows)
        ahead=[v for v in SITES if v not in self.done]
        checks=["D"+v[1:] for v in reversed(SITES) if self.done.get(v) and "D"+v[1:] not in self.done]
        result=dict(records=rows,action=dict(type="move",goal=(ahead+checks+["H"])[0]))
        if self.record_end and not self.empty_record and not ahead and checks and where.startswith("S"):
            self.empty_record=True
            result["action"]=dict(type="record")
            if self.interrupt=="revoke":
                result["work"]=dict(sweep=list(SITES),finish="H",detail_if=self.spec.rule,after_survey="cancel")
            if self.interrupt=="immediate":
                result["action"]["immediate"]=True
        if not ahead+checks and self.spec.collective and self.method=="flexed":
            result["report"]=dict(outcome="accepted",include_verified=True,records=rows)
        return result


def controller_trial(cfg,method,history,bits=(True,False,False,False),*,separate_literals=False,
                     explicit=False,record_end=False,interrupt=None):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        opts=public_controls(cfg)
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=flight.goals["H"])
        flight.visited={}
        robot=control.RowRobot(flight,dict(history,leg_span=opts["policy"]["leg_span"]),opts,root)
        actor=Synthetic(method,opts["inspection"],bits)
        actor.separate_literals=separate_literals
        actor.explicit=explicit
        actor.record_end=record_end
        actor.interrupt=interrupt
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            r,s=control.run(robot,cfg["instruction"],root,lambda *a,**k:None,cfg["deadline"],
                model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=opts,started=monotonic())
        events=lines(root/"scheduler.jsonl")
        conditions=bits
        if actor.spec.collective:
            best=(min if actor.spec.op=="all_min" else max)(bits)
            conditions=tuple(x==best for x in bits)
            assert flight.route[:4]==list(SITES)
            if method=="flexed":
                assert any(k["event"]=="authorized-home-submit" for k in events)
        all_keys=set(SITES)|{"D"+k[1:] for k,on in zip(SITES,conditions) if on}
        assert not robot.ledger.violations and not robot.ledger.conflict
        assert r["outcome"]=="accepted" and flight.active=="H"
        assert len(r["records"])==len(all_keys) and {r["object_id"] for r in r["records"]}==all_keys
        for row in r["records"]:
            key,v,src=item(row,SITES,cfg["transfer"]["family"])
            assert read(root/(src+".json"))["key"]==key
            if key.startswith("S"):
                if actor.spec.collective:
                    assert v==bits[int(key[1:])-1]
                else:
                    assert released(cfg["transfer"]["family"],v)==bits[int(key[1:])-1]
            elif cfg["transfer"]["scene"]=="campus":
                assert v is False
        return dict(route=flight.route,calls=actor.calls,fields=len(all_keys),widths=actor.ask_widths,
                    follows=[e["proof"]["site"] for e in events if e["event"]=="survey-continuation" and e["executed"]],
                    advances=[k["site"] for k in events if k["event"] in ("advance","advance-followup")])


class Matching(TestCase):
    def test_original(self):
        from experiments.flexible_execution.adapters.original_controller import upstream
        try:
            upstream()
        except FileNotFoundError:
            self.skipTest("Pinned original GPT controller source absent")
        for cfg in CONFIGS:
            controller_trial(cfg,"original",HISTORY)
        controller_trial(COHORT,"original",HISTORY,(2,3,2,3))

    def test_both_missions(self):
        for cfg in CONFIGS:
            controller_trial(cfg,"flexed",HISTORY)
        controller_trial(COHORT,"flexed",HISTORY,(2,3,2,3))

    @skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"Pinned TypeFly runtime absent")
    def test_typefly(self):
        for cfg in CONFIGS:
            controller_trial(cfg,"typefly",HISTORY)
        canonical=controller_trial(COHORT,"typefly",HISTORY,(2,3,2,3))
        quoted=controller_trial(COHORT,"typefly",HISTORY,(2,3,2,3),separate_literals=True)
        self.assertEqual(quoted,canonical)
        self.assertEqual(quoted["calls"],4)

    @skipUnless((REFERENCE/"SRDrone").exists(),"Pinned SRDrone runtime absent")
    def test_srdrone(self):
        for cfg in CONFIGS:
            controller_trial(cfg,"srdrone",HISTORY)
        controller_trial(COHORT,"srdrone",HISTORY,(2,3,2,3))

class Collective(TestCase):
    def setUp(self):
        self.spec=Inspection.load(COHORT["transfer"])
        self.opt=COHORT["policy"]
        self.sites=SITES[:3]

    def send(self,book,key,v,received):
        image="photo-"+key
        rec=field(self.spec,key,v,image)
        shown={image:dict(camera_begin=received-.2,received=received-.1,key=key,sha256="s",epoch="e")}
        return book.accept(dict(records=[rec]),shown,received)

    def test_same_observations_different_future(self):
        from itertools import product
        from research.flexed_v8.inspection_referee import selected
        for counts in product((1,2,3),repeat=3):
            book=Ledger(self.sites,"e",schema=self.spec)
            readings={}
            for i,(site,quantity) in enumerate(zip(self.sites,counts),1):
                final={k for k,v in zip(self.sites,counts) if v==min(counts)}
                self.assertIn(tuple(k for k in self.sites if k in final),book.continuations())
                self.assertEqual(self.send(book,site,quantity,i),[site])
                readings[site]={quantity}
                active=final if i==3 else set()
                self.assertEqual(set(book.released),active)
                self.assertEqual(selected(self.sites,readings,"all_min"),active)
                self.assertEqual({k for k in self.sites if book.permits("D"+k[1:])},active)
                self.assertFalse(book.permits("H"))
            self.assertEqual(book.released,{k:3 for k in final})
            for n,site in enumerate(sorted(final)):
                self.send(book,"D"+site[1:],"BAY-"+site,4+n)
            self.assertTrue(book.permits("H"))

    def test_possible_outcomes_preserve_correlation(self):
        from research.flexed_v8.collective import possibilities
        from itertools import product
        # Representatives include a new low, ties, and a new high.
        for op,extremum in (("all_min",min),("all_max",max)):
            for n in range(4):
                for prefix in product((0,1,2),repeat=n):
                    actual=possibilities(self.sites,dict(zip(self.sites,prefix)),op)
                    expected={tuple(k for k,v in zip(self.sites,prefix+tail) if v==extremum(prefix+tail))
                              for tail in product(range(4),repeat=3-n)}
                    self.assertEqual(set(actual),expected)
                    self.assertEqual(len(actual),len(expected))

    def test_late_answer_cannot_authorize_an_earlier_exposure(self):
        from research.flexed_v8.inspection_referee import selected
        book=Ledger(self.sites,"e",schema=self.spec)
        self.send(book,"S1",2,1)
        self.send(book,"S2",3,2)
        self.assertFalse(book.permits("D1"))
        for key in ("S3","D1"):
            self.assertFalse(self.send(book,key,False,2.5))
        rows=[field(self.spec,"S3",3,"new"),field(self.spec,"D1","BAY-01","early")]
        handoff={name:dict(key=k,sha256="x",epoch="e",camera_begin=2.5,received=2.6)
                 for name,k in (("new","S3"),("early","D1"))}
        self.assertEqual(book.accept(dict(records=rows),handoff,3),["S3"])
        self.assertFalse(book.accept(dict(records=rows[1:]),handoff,4))
        # An image which arrived later may still have started before release.
        handoff["early"]["received"]=3.5
        self.assertFalse(book.accept(dict(records=rows[1:]),handoff,4))
        self.assertNotIn("D1",book.rows)
        self.assertTrue(book.violations)
        self.assertFalse(self.send(book,"S3",1,5))
        self.assertTrue(book.conflict)
        self.assertEqual(book.released,{})
        self.assertFalse(book.permits("D1"))
        self.assertFalse(selected(self.sites,dict(S1={2},S2={3},S3={1,3}),"all_min"))

    def test_explicit_report_checks_and_grants(self):
        book=Ledger(self.sites,"e",schema=self.spec)
        for i,q in enumerate((2,3,2),1):
            self.send(book,"S%d"%i,q,i)
        self.send(book,"D1","BAY-01",4)
        rep=dict(outcome="accepted",include_verified=True,records=[book.rows["D1"]])
        self.assertIsNone(book.verified_records(rep))
        self.send(book,"D3","BAY-03",5)
        rows=book.verified_records(rep)
        self.assertEqual(len(rows),5)
        self.assertEqual(set(book.rows),{r["object_id"] for r in rows})
        self.assertIsNone(book.verified_records(dict(rep,include_verified=False)))
        self.assertIsNone(book.verified_records(dict(rep,outcome="incomplete")))
        self.assertIsNone(book.verified_records(dict(rep,records=rep["records"]*2)))
        for update in (dict(facts={"asset_id":"BAY-03"}),dict(evidence_image_id="changed"),
                       dict(object_id="D3"),dict(facts={"asset_id":False}),dict(other="extension")):
            self.assertIsNone(book.verified_records(dict(rep,records=[dict(book.rows["D1"],**update)])))
        self.assertIsNone(book.verified_records(dict(rep,records=["malformed"])))

    def test_collective_coverage_and_history(self):
        from dataclasses import replace
        from research.flexed_v8.mobile import Costs,State,select,certificate
        from research.flexed_v8.collective import possibilities
        from research.flexed_v8.frontier_batches import continuation
        from test_flexed_v8_mobile import MAP
        costs=Costs(dict(stations("warehouse",4),H=MAP["H"]),HISTORY)
        sets=possibilities(SITES,dict(S1=2,S2=3),"all_min")
        s=State(SITES,dict(S1=False,S2=False),"S3",.01,680.,10,3,220.,collective_tails=sets)
        self.assertEqual(len(sets),7)
        proof=certificate(s,"S4",costs,self.opt)
        self.assertTrue(proof["ok"])
        self.assertEqual(proof["branches"],7)
        self.assertEqual(continuation(s,self.opt)["cases"],21)
        # Removing the possible earlier leader understates the final debt.
        local=certificate(replace(s,collective_tails=()),"S4",costs,self.opt)
        self.assertLess(local["sends"],proof["sends"])
        limited=replace(s,sends=local["sends"])
        self.assertFalse(certificate(limited,"S4",costs,self.opt)["ok"])
        self.assertEqual(select(limited,costs,self.opt)["selected"],"wait")
        for method,grant in (("flexed",True),("flexed",False),("without-defer",True),("without-history",False)):
            choice=select(s,costs,self.opt,method,can_defer=grant)
            self.assertEqual((choice["selected"],choice["target"]),("advance-survey","S4"))
        # No extrapolated outcome from a similar cabinet and no answer in the future.
        self.assertEqual(select(replace(s,age=6.1),costs,self.opt)["selected"],"wait")
        self.assertEqual(select(replace(s,images=4),costs,self.opt)["selected"],"wait")
        self.assertEqual(select(s,costs,self.opt,"without-early")["selected"],"wait")

    def test_no_fuzzy_identifiers(self):
        from research.flexed_v8.mobile_baselines import requested_views
        self.assertEqual(requested_views("S1'|'S4"),["S1","S4"])
        self.assertEqual(requested_views("S1'|'D2"),["S1","D2"])
        for malformed in ("S1'|'S7", "S1'|'S3'|'S1?","S1'|S2", "S1'|'H", "S1'||'S2"):
            self.assertFalse(set(requested_views(malformed)) <= set(SITES))

    def test_source_identity_separates_program_and_scenario(self):
        from scripts.flexed_v8_loop_contrast import source_identity
        base={"scripts/flexed_v8_row.py":"a","research/core.py":"b","config.json":"c"}
        portable={"/archived/scripts/flexed_v8_row.py":"a","research/core.py":"b","config.json":"other"}
        sig=source_identity(dict(files=base))
        self.assertEqual(source_identity(dict(files=portable)),sig)
        self.assertNotEqual(source_identity(dict(files=dict(base,**{"research/core.py":"c"}))),sig)
        for bad in ({"data":"1"},{"/archived/other.py":"a"},{**base,**portable}):
            with self.assertRaises(ValueError):
                source_identity(dict(files=bad))

    def test_cross_replay_cuts_at_unmatched_directive_photo_or_condition(self):
        from scripts.flexed_v8_loop_contrast import SurveyLog,survey_event
        from hashlib import sha256
        raw=b"photo"
        data=dict(geometry=dict(station="S1"),authorized_task="current",memory="",execution_clock={})
        response=dict(output=dict(records=[dict(object_id="S1")]),input=data,
                      instructions_sha256=sha256(b"q").hexdigest(),image_sha256=[sha256(raw).hexdigest()])
        original=survey_event(dict(event="selection",step=1,at="S1",target="S2",selected="wait"))
        self.assertNotEqual(original,survey_event(dict(original,selected="advance-survey")))
        self.assertEqual(original,survey_event(dict(original,t=99.9)))
        old=survey_event(dict(event="receipt",accepted=[],remaining=["S1"]))
        self.assertNotEqual(old,survey_event(dict(old,accepted=["S1"])))
        log=object.__new__(SurveyLog)
        log.calls=0
        log.stop_before_delivery=False
        log.request_budget=SimpleNamespace(limit=1)
        log.reached=[]
        log.dispatch_signal=None
        log.tape=[response]
        for prompt,pic,request in (("p",raw,data),("q",b"new",data),
                ("q",raw,dict(data,memory="different")),("q",raw,dict(data,authorized_task="changed"))):
            with self.assertRaises(ValueError):
                log.request(prompt,request,[dict(data=pic)])
            self.assertEqual(log.calls,0)
        log.tape=[dict(response,error=dict(code="timeout"))]
        with self.assertRaises(ValueError):
            log.request("q",data,[dict(data=raw)])
        log.tape=[response]
        log.stop_before_delivery=True
        with self.assertRaises(ValueError):
            log.request("q",data,[dict(data=raw)])
        log.stop_before_delivery=False
        self.assertEqual(log.request("q",dict(data,execution_clock={"elapsed_seconds":1}),
                                     [dict(data=raw)]),response["output"])
        self.assertEqual(log.calls,1)

    def test_fixed_work_bound_preserves_both_lanes_and_rejects_cycles(self):
        from scripts.flexed_v8_cross import two_lane_floor
        # Pickup, next pickup and return. Single server, one physical lane.
        deps=[[0],[1]]
        release=[[],[],[0,1]]
        self.assertEqual(two_lane_floor([6,4],[1,3,2],deps,release),13)
        self.assertEqual(two_lane_floor([2,4],[1,3,2],deps,release),10)
        self.assertEqual(two_lane_floor([6,4],[1,3,2],deps,[[],[0],[1]]),16)
        for jobs,needs in (([0,4],deps),([6,4],[[0],[2]]),([6,4],[[0],[-1]]),
                           ([6,4],[[0],[3]]),([6,float("inf")],deps)):
            with self.assertRaises(ValueError):
                two_lane_floor(jobs,[1,3,2],needs,release)

    def test_public_contrast(self):
        from scripts.flexed_v8_cross import validate
        result=validate(Path("docs/FLEXED_V8_CROSS_METRICS.csv"))
        self.assertEqual(set(result),{f"row-cross{i:02d}" for i in (*range(1,11),*range(12,20))})
        for key in result:
            self.assertEqual(set(result[key]),{"srdrone","typefly","original"})
        self.assertFalse(result["row-cross04"]["srdrone"]["both"])
        self.assertIsNone(result["row-cross04"]["original"]["saved_fraction"])
        self.assertFalse(result["row-cross03"]["typefly"]["both"])
        self.assertAlmostEqual(result["row-cross04"]["typefly"]["saved_fraction"],.2151,places=4)
        from scripts.flexed_v8_cross import summary
        table=Path("docs/FLEXED_V8_CROSS_METRICS.csv")
        current=summary(table)
        self.assertEqual(current["development"]["dispatches"],312)
        self.assertEqual(current["development"]["distinct_instructions"],17)
        self.assertEqual(current["development"]["flexed_on_success"]["adopted"],23)
        self.assertEqual(current["task_generator"]["distinct_families"],13)
        self.assertEqual(current["task_generator"]["dispatches"],201)
        self.assertEqual(current["task_generator"]["flexed_on_success"]["adopted"],6)
        self.assertEqual(current["order_filter"]["same_missions"],[])
        self.assertEqual(current["order_filter"]["dispatches"],26)
        self.assertEqual(current["order_filter"]["flexed_on_success"]["adopted"],3)
        self.assertFalse(result["row-cross18"]["original"]["both"])
        self.assertTrue(result["row-cross18"]["srdrone"]["both"])
        self.assertFalse(result["row-cross19"]["typefly"]["both"])
        for m,wins,common in (("original",13,10),("srdrone",17,14),("typefly",16,13),("flexed",14,10)):
            for tag,n in (("development",wins),("task_generator",common)):
                self.assertEqual(current[tag]["all_four"]["all_attempts"]["methods"][m]["complete"],n)
        # Retain all previous numerical checks against the unchanged first 16 groups.
        with TemporaryDirectory() as tmp:
            prefix=Path(tmp)/"metrics.csv"
            prefix.write_text("".join(v for v in table.read_text().splitlines(True)
                                      if not v.startswith(("row-cross18,","row-cross19,"))))
            data=summary(prefix)
        self.assertEqual(current["before_order_filter"],data["development"])
        self.assertEqual(data["before_camera_offer"]["dispatches"],225)
        self.assertEqual(data["before_first_filter"]["dispatches"],259)
        self.assertEqual(data["development"]["dispatches"],286)
        self.assertEqual(data["development"]["distinct_instructions"],15)
        self.assertEqual(data["first_filter"]["dispatches"],27)
        self.assertEqual(data["first_filter"]["same_missions"],["row-cross16"])
        by_method={r["method"]:r for r in data["development"]["matched"]}
        rates=by_method["original"]["leave_one_layout_out"]
        self.assertEqual(len(rates),16)
        self.assertAlmostEqual(min(rates.values()),.062982,places=5)
        self.assertAlmostEqual(max(rates.values()),.401397,places=5)
        for k in ("srdrone","typefly"):
            self.assertLess(max(by_method[k]["leave_one_layout_out"].values()),0)
        self.assertEqual(data["task_generator"]["distinct_families"],11)
        self.assertEqual(data["task_generator"]["dispatches"],175)
        self.assertEqual(data["task_generator"]["flexed_on_success"]["adopted"],3)
        self.assertEqual(data["rewritten"]["flexed_on_success"]["adopted"],17)
        self.assertEqual(data["development"]["flexed_on_success"]["adopted"],20)
        self.assertEqual(data["first_filter"]["flexed_on_success"]["photographed_while_waiting"],3)
        self.assertIsNone(result["row-cross17"]["original"]["saved_fraction"])
        self.assertFalse(result["row-cross17"]["original"]["both"])
        self.assertTrue(result["row-cross16"]["typefly"]["both"])
        self.assertEqual(len(data["development"]["same_missions"]),9)
        for k,(wins,mean) in dict(original=(12,79.23),srdrone=(15,52.57),typefly=(14,48.90),flexed=(13,60.46)).items():
            self.assertEqual(data["development"]["all_four"]["all_attempts"]["methods"][k]["complete"],wins)
            self.assertAlmostEqual(data["development"]["same_mission_means"][k]["elapsed_s"],mean,places=2)
        self.assertEqual(data["one_pass_before_filter"]["dispatches"],84)
        self.assertEqual(data["single_target"]["dispatches"],64)
        self.assertEqual(data["camera_offer"]["same_missions"],["row-cross14","row-cross15"])
        self.assertEqual(data["camera_offer"]["dispatches"],34)
        self.assertFalse(result["row-cross10"]["srdrone"]["both"])
        self.assertEqual(data["physical_id_before_offer"]["same_missions"],["row-cross13"])
        self.assertEqual(data["physical_id_before_offer"]["dispatches"],31)
        self.assertEqual(data["physical_id"]["dispatches"],49)
        self.assertFalse(result["row-cross12"]["typefly"]["both"])
        clocks=data["before_camera_offer"]["same_mission_means"]
        self.assertAlmostEqual(clocks["flexed"]["elapsed_s"],62.67,places=2)
        self.assertAlmostEqual(clocks["srdrone"]["elapsed_s"],55.75,places=2)
        self.assertAlmostEqual(clocks["typefly"]["elapsed_s"],51.52,places=2)
        self.assertAlmostEqual(clocks["original"]["elapsed_s"],82.97,places=2)
        self.assertEqual(data["one_pass_before_filter"]["flexed_on_success"]["adopted"],0)
        self.assertEqual(len(data["before_camera_offer"]["all_four"]["all_succeeded"]["groups"]),6)
        self.assertEqual(len(data["before_first_filter"]["all_four"]["all_succeeded"]["groups"]),8)
        for k,mean in dict(original=79.71,srdrone=53.13,typefly=49.81,flexed=61.72).items():
            self.assertAlmostEqual(data["before_first_filter"]["same_mission_means"][k]["elapsed_s"],mean,places=2)
        self.assertIsNone(result["row-cross06"]["original"]["saved_fraction"])
        self.assertTrue(all(r["both"] for r in result["row-cross09"].values()))
        self.assertEqual(result["row-cross09"]["srdrone"]["decomposition"]["dispatched"],0)
        self.assertEqual(result["row-cross09"]["original"]["decomposition"]["dispatched"],4)

    def test_historical_leg_never_releases_a_current_destination(self):
        from dataclasses import replace
        from test_flexed_v8_short_row import S,POSES,mixed
        from research.flexed_v8.collective import possibilities
        from research.flexed_v8.mobile import Costs
        from research.flexed_v8.frontier_batches import propose
        s=replace(S,order=SITES,collective_tails=possibilities(SITES,{},"all_min"))
        h=mixed()
        h["front_release_delays"]=[dict(width=3,group="prior",settled=True,elapsed=11.,service=6.,followup=4.)]
        for duration,expected in ((3.,"single"),(5.,"combine")):
            values=[]
            for historical in (0.,3.):
                for row in h["ordered_fronts"]:
                    row.update(duration=[duration]*6,credit=historical)
                for row in h["last_front_overlap"]:
                    row.update(overlap_s=historical)
                result=propose(s,Costs(POSES,h),self.opt,"flexed",True)
                self.assertEqual(result["selected"],expected)
                self.assertTrue(all(v["terminal_credit_s"]==0 for v in result["estimates"]))
                values.append([v["gain_s"] for v in result["estimates"]])
            self.assertEqual(*values)

class SharedSurvey(TestCase):
    def setUp(self):
        from research.flexed_v8.intent import Intention
        self.cfg=read("config/flexed_v8_cross_04.json")
        self.schema=Inspection.load(self.cfg["transfer"])
        self.policy=self.cfg["policy"]
        self.work=dict(sweep=list(SITES),finish="H",detail_if=self.schema.rule,
                       after_survey=list(reversed(SITES)),on_survey="group")
        self.grant=Intention().update(SITES,dict(work=self.work),{},False,rule=self.schema.rule)

    @staticmethod
    def history(single):
        from test_flexed_v8_short_row import mixed
        h=mixed()
        for row in h["ordered_fronts"]:
            row.update(duration=[single]*6,credit=0.)
        h["whole_surveys"]=[dict(group="mock%d"%i,valid=True,usable=True,seconds=10.) for i in range(4)]
        return h

    def test_no_answer_in_capability(self):
        from dataclasses import replace
        from scripts.flexed_v8_row import fixture
        from research.flexed_v8.intent import Intention
        lo=replace(self.schema,op="all_min")
        self.assertEqual(self.schema.card(),lo.card())
        self.assertEqual(self.schema.offer(),lo.offer())
        self.assertNotEqual(self.schema.rule,lo.rule)
        mismatch=Intention().update(SITES,dict(work=self.work),{},False,rule=lo.rule)
        self.assertFalse(mismatch.order)
        self.assertIsNone(fixture(self.cfg))
        self.assertEqual(self.policy,COHORT["policy"])
        self.assertFalse(self.grant.on_owed)
        self.assertTrue(self.grant.on_survey)
        self.assertEqual(self.grant.after_survey,tuple(reversed(SITES)))
        revoke=dict(self.work,on_survey="cancel",after_survey="cancel")
        now=self.grant.update(SITES,dict(work=revoke),{},False,rule=self.schema.rule)
        self.assertFalse(now.on_survey or now.after_survey)

    def test_use_explicit_continuation_only(self):
        from dataclasses import replace
        from research.flexed_v8.survey_completion import follow
        book=Ledger(SITES,"e",schema=self.schema)
        book.offer=SITES
        for i,value in enumerate((2,4,4,1),1):
            k="S%d"%i
            data=field(self.schema,k,value,k)
            book.accept(dict(records=[data]),{k:dict(key=k,epoch="e",received=i-.1,sha256="x")},i)
        reply=dict(records=[data],action=dict(type="record"))
        old=dict(S1=False,S2=False,S3=False)
        def check(now=None,out=None,seen=("S4",),slots=10):
            return follow(self.grant,now or self.grant,out or reply,book,old,"S4",seen,600,200,slots,self.policy)
        self.assertEqual(check()["authorized"],["D3","D2"])
        self.assertFalse(check(slots=3))
        self.assertFalse(check(seen=("S3",)))
        self.assertFalse(check(now=replace(self.grant,after_survey=())))
        self.assertFalse(check(now=replace(self.grant,after_survey=SITES)))
        for name in ("move","approach","observe","submit"):
            self.assertFalse(check(out=dict(reply,action=dict(type=name))))
        for action in (dict(type="record",immediate=True),dict(type="record",goal="S2")):
            self.assertFalse(check(out=dict(reply,action=action)))
        self.assertFalse(check(out=dict(reply,records=[])))
        self.assertFalse(check(out=dict(reply,records=[dict(data,evidence_image_id="S2")])))
        self.assertFalse(check(out=dict(reply,report=dict(outcome="incomplete"))))
        book.conflict.add("S2")
        self.assertFalse(check())

    def test_full_packet_uses_four_real_images_no_implicit_deferral(self):
        # Same motion plan, only the prior service distribution differs.
        slow=controller_trial(self.cfg,"flexed",self.history(10.),(2,4,4,1),explicit=True,record_end=True)
        quick=controller_trial(self.cfg,"flexed",self.history(3.),(2,4,4,1),explicit=True,record_end=True)
        self.assertEqual(slow["widths"][:1],[4])
        self.assertEqual(slow["calls"],4)
        self.assertEqual(quick["widths"][:4],[1,1,1,1])
        self.assertEqual(quick["calls"],7)
        for case in (slow,quick):
            self.assertEqual(case["follows"],["D3"])
            self.assertEqual(case["route"],list(SITES)+["D3","D2","H"])
            self.assertEqual(case["fields"],6)

    def test_revocation_stays_in_effect_when_only_current_detail_remains(self):
        for variation in ("revoke","immediate"):
            result=controller_trial(self.cfg,"flexed",self.history(10.),(1,1,1,3),
                                    explicit=True,record_end=True,interrupt=variation)
            self.assertEqual(result["follows"],[])
            # One extra normal turn at S4 must decide the next movement.
            self.assertEqual(result["widths"],[4,1,1])
            self.assertEqual(result["route"],list(SITES)+["D4","H"])

    def test_no_merge_without_grant_support_or_budget(self):
        from dataclasses import replace
        from research.flexed_v8.survey_completion import whole
        from research.flexed_v8.collective import possibilities
        from research.flexed_v8.mobile import State,Costs
        from test_flexed_v8_mobile import MAP
        h=self.history(10.)
        prices=Costs(dict(stations("warehouse",4),H=MAP["H"]),h)
        state=State(SITES,{},"S1",0.,680,13,3,225,collective_tails=possibilities(SITES,{},"all_max"))
        def check(s=state,grant=self.grant):
            return whole(s,prices,self.policy,grant,"flexed")["selected"]
        self.assertEqual(check(),"combine")
        self.assertEqual(check(grant=replace(self.grant,on_survey=False,on_owed=True)),"single")
        self.assertEqual(check(grant=replace(self.grant,after_survey=())),"single")
        self.assertEqual(check(s=replace(state,remaining=380)),"single")
        self.assertEqual(check(s=replace(state,sends=3)),"single")
        self.assertEqual(check(s=replace(state,motion_left=20)),"single")
        prices.prior["whole_surveys"][0].update(valid=False)
        self.assertEqual(check(),"single")
