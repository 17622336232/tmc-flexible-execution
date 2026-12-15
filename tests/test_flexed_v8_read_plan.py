"""Exercise causal role changes in the actual mission loop without a service."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.commission import update
from research.flexed_v8.commission_referee import reference,item
from research.flexed_v8.inspection import stations
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_plan_origin import authored
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_commission import CameraActor,FILTERS,ORDERS,CASES,measured
from test_flexed_v8_cross import SITES,Flight
from test_flexed_v8_mobile import MAP


class Planned(CameraActor):
    def request(self,prompt,data,images):
        if self.calls==0:
            reply=super().request(prompt,data,images)
            assert "basis" in prompt
            reply["work"].update(self.initial)
            return reply
        q=data.get("question_photos",[])
        if len(q)<2:
            if (self.damage in ("conflict","duplicate","stop") and self.calls==2
                    and not data.get("records") and data["geometry"]["station"]=="S4"):
                # This ordinary model turn chooses the new route after a
                # rejected packet. It must not inherit a fabricated reading.
                self.calls+=1
                self.roles.append("replan")
                return dict(action=dict(type="move",goal="S1"))
            return super().request(prompt,data,images)
        self.calls+=1
        self.roles.append("whole")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.035)
        assert [t["view"] for t in q]==list(SITES) and prompt==read_instruction(self.schema)
        assert len(q)==len(images)==4 and not data.get("records") and "pending_surveys" not in data
        rows=[]
        for i,t in enumerate(q):
            d=self.devices[i]
            name=d["identity"]
            if "blocked" in self.schema.properties:
                facts=dict(blocked=d["blocked"],selected=not d["blocked"])
            elif self.schema.orders:
                n,expected=d["box_count"],dict(self.schema.orders)[name]
                facts=dict(box_count=n,order_count=expected,selected=n<expected if self.short else n>expected)
            else:
                facts=dict(box_count=d["box_count"],selected=d["box_count"]>2)
            rows.append(dict(object_id=name,evidence_image_id=t["image_id"],
                             facts=dict(reading=dict(facts,asset_id=name))))
        if self.damage=="partial":
            rows.pop(1)
        if self.damage=="conflict":
            rows[1]["facts"]["reading"]["selected"]=not rows[1]["facts"]["reading"]["selected"]
        if self.damage=="duplicate":
            rows[1]=rows[0]
        if self.damage=="stop":
            return dict(records=rows,work=None)
        return dict(records=rows[::-1])


def trial(cfg,basis,group,*,single=7.,mode="probe",damage=None,invalid=False,grant="group"):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        settings=dict(public_controls(cfg),plan_access=True)
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"])
        flight.visited={}
        h=measured()
        for r in h["whole_surveys"]:
            r.update(single=single)
        h["probe_blocks"]=[[dict(seconds=group,valid=not invalid or i!=3)] for i in range(4)]
        robot=control.RowRobot(flight,h,settings,root)
        actor=Planned("flexed",cfg,2,mode,damage)
        actor.initial=dict(on_survey=grant)
        if basis:
            actor.initial.update(basis=basis)
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
            report,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                 model=actor,trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,started=monotonic())
        events=lines(root/"scheduler.jsonl")
        if damage in ("conflict","duplicate","stop"):
            assert not any(e["event"] in ("commissioned-group-complete","standing-finish") and
                           e.get("step",2)==2 for e in events)
            assert actor.roles[1]=="replan"
        assert report["outcome"]=="accepted" and robot.ledger.permits("H")
        assert not robot.ledger.conflict and not robot.ledger.violations
        truth=reference(cfg,actor.devices)
        assert len(report["records"])==len(truth)
        for row in report["records"]:
            pic=row["evidence_image_id"]
            links={pic:dict(key=read(root/(pic+".json"))["key"],valid=True)}
            k,v,_=item(row,SITES,cfg["transfer"]["family"],linked=links)
            assert truth.pop(k)==v
        return actor.roles,events


def first(events):
    return next(r.get("decision",r) for r in events if r["event"] in ("whole-declined","survey-choice"))


class ReadPlan(TestCase):
    def test_follow_gpt_or_intervene_in_either_direction(self):
        for cfg in FILTERS+ORDERS:
            for basis,sec,one,selected,why in (
                    ("each",5.,7.,"combine","change-gpt-plan"),
                    ("together",5.,7.,"combine","keep-gpt-plan"),
                    ("together",37.,4.,"single","change-gpt-plan"),
                    ("each",37.,4.,"single","keep-gpt-plan")):
                with self.subTest(cfg=cfg["id"],basis=basis,time=sec):
                    roles,events=trial(cfg,basis,sec,single=one)
                    d=first(events)
                    self.assertEqual((d["selected"],d["why"]),(selected,why))
                    self.assertEqual(roles,["whole"] if selected=="combine" else ["read"]*4)
                    self.assertEqual(d["gain_s"],d["comparison"]["alternative_gain_s"])
                    self.assertEqual(d["gain_s"]>0.25,why=="change-gpt-plan")
                    self.assertTrue(d["proof"]["ok"])
                    if selected=="combine":
                        self.assertTrue(any(e["event"]=="commissioned-group-complete" for e in events))
                        self.assertEqual(sum(e["event"]=="sweep-spare" for e in events),4)

    def test_no_default_multiview_and_no_failed_sample_deletion(self):
        roles,e=trial(FILTERS[0],None,4.,mode="follow")
        self.assertNotIn("whole",roles)
        self.assertNotIn("comparison",first(e))
        roles,e=trial(FILTERS[1],"together",4.,invalid=True)
        self.assertNotIn("whole",roles)
        self.assertEqual(first(e)["why"],"no-qualified-probe-support")

    def test_partial_can_only_complete_after_actual_revision(self):
        roles,e=trial(FILTERS[1],"together",6.,damage="partial")
        self.assertEqual(roles[0],"whole")
        self.assertIn("ordinary",roles)
        self.assertEqual([x["confirmed"] for x in e if x["event"]=="commissioned-group-incomplete"],[3])

    def test_revoke_malformed_missing_or_unauthorized(self):
        cfg=FILTERS[0]
        work=dict(sweep=list(SITES),finish="H",detail_if="none",basis="each",
                  on_survey="group",on_finish="return_verified",on_read="probe",tests=[["box_count",">",2]])
        for spec,enabled,edits in ((cfg,True,dict(on_finish="cancel")),(cfg,True,dict(on_survey="cancel")),
                (cfg,True,dict(basis=None)),(cfg,True,dict(tests=[])),(cfg,False,{}),(CASES[1],True,{})):
            b=Ledger(SITES,"epoch",schema=public_controls(spec)["inspection"])
            r=SimpleNamespace(ledger=b,intent=Intention(),plan_access=enabled,log=lambda *a,**kw:None,
                              scene=dict(catalog=dict(scene_conditions=dict(dynamic=False))))
            proposal=dict(work=dict(work,**edits),action=dict(type="move",goal="S1"))
            self.assertFalse(update(r,proposal,"S1",first=True).order)
            self.assertFalse(r.camera_order)
            self.assertIsNone(r.probe_basis)
        for damage in ("duplicate","conflict","stop"):
            roles,e=trial(cfg,"together",6.,damage=damage)
            self.assertIn("whole",roles)
            self.assertTrue(any(v["event"]=="read-control-returned" for v in e))

    def test_literal_program_is_distinct_from_execution(self):
        self.assertTrue(authored(dict(xml="<Probe name='S2|S1|S4|S3'/>"),"srdrone",SITES)["whole"])
        self.assertFalse(authored(dict(program="p('S1|S2|S3|S3');"),"typefly",SITES)["whole"])
        self.assertFalse(authored(dict(program="p('S1|S2');p('S3|S4');"),"typefly",SITES)["whole"])

class TransferDesign(TestCase):
    def test_one_version_balanced_new_layouts(self):
        from scripts.flexed_v8_generalization import GROUPS,config,validate,path,ARM
        from collections import Counter
        cases=[read(path(i)) for i in GROUPS]
        self.assertEqual(len({c["seed"] for c in cases}),8)
        self.assertEqual(cases,[config(n) for n in GROUPS])
        for cfg in cases:
            validate(cfg)
            self.assertEqual(cfg["policy"],ORDERS[0]["policy"])
            with self.assertRaises(ValueError):
                validate(dict(cfg,seed=cfg["seed"]+1))
        for subset in (cases,[c for c in cases if c["transfer"].get("scope")=="all"]):
            for role in ARM:
                self.assertEqual(set(Counter(c["order"].index(role) for c in subset).values()),{len(subset)//4})

    def test_no_label_leaks_and_real_order_reference(self):
        from scripts.flexed_v8_generalization import GROUPS,config
        for n in GROUPS:
            cfg=config(n)
            settings=public_controls(cfg)
            if cfg["transfer"].get("mode")!="survey":
                self.assertNotIn("plan_access",settings)
                continue
            self.assertEqual(set(settings),{"policy","plan_access","motion_budget","read_access",
                                           "explicit_choice","inspection"})
            sensor=settings["inspection"]
            devices=[dict(identity=k,restricted=i%2==0,vehicle_present=i<2,blocked=i==0,
                          approach_obstructions=["car"] if i==0 else [],box_count=i,color="red",order_count=999)
                     for i,k in enumerate(reversed(sensor.registry))]
            truth=reference(cfg,devices)
            self.assertEqual(len(truth),1 if sensor.single_target else 4)
            for key,values in truth.items():
                observation=dict(values)
                self.assertNotEqual(observation.get("order_count"),999)
                link={"shown":dict(key=key,valid=True)}
                row=dict(object_id=observation["asset_id"],evidence_image_id="shown",facts=dict(reading=observation))
                self.assertEqual(item(row,SITES,cfg["transfer"]["family"],linked=link),(key,values,"shown"))
                self.assertEqual(sensor.fields(sensor.source_row(row,link),SITES),[(key,observation)])
                if "color" in observation:
                    observation.pop("color")
                    self.assertIsNone(item(row,SITES,cfg["transfer"]["family"],linked=link))
                    self.assertFalse(sensor.fields(sensor.source_row(row,link),SITES))
                elif "vehicle_present" in observation:
                    observation.update(color="red")
                    self.assertIsNone(item(row,SITES,cfg["transfer"]["family"],linked=link))

    def test_two_real_predicates_decided_by_reply(self):
        from scripts.flexed_v8_generalization import config
        from research.flexed_v8.commission import agrees
        sensor=public_controls(config(20))["inspection"]
        pred=sensor.bind_tests([["vehicle_present","=",True],["restricted","=",True]])
        for occupied in (True,False):
            for restricted in (True,False):
                v=dict(asset_id=sensor.registry[0],selected=occupied and restricted,
                       vehicle_present=occupied,restricted=restricted)
                if occupied:
                    v["color"]="red"
                r=dict(records=[dict(facts=dict(reading=v),evidence_image_id="f")])
                self.assertTrue(agrees(pred,r,"f"))
                v["selected"]=not v["selected"]
                self.assertFalse(agrees(pred,r,"f"))

    def test_replay_multifield_without_filling_missing_color(self):
        from scripts.flexed_v8_cross import first_filter_checks
        from scripts.flexed_v8_generalization import config
        name="scripts.flexed_v8_cross.lines"
        answers=[[["vehicle_present","=",True],["restricted","=",True]],[["restricted","=",True]]]
        for answer,valid in zip(answers,(True,False)):
            events=[dict(event="commissioned-group"),dict(event="commissioned-group-complete")]
            calls=[dict(output=dict(work=dict(tests=answer)))]
            with patch(name,side_effect=[events,calls]):
                result=first_filter_checks(Path("example"),config(20))
            self.assertEqual((result["reads"],result["continuations"]),(1,1))
            self.assertEqual(len(result["checks"]),4)
            self.assertIs(result["boundary_ok"],valid)
