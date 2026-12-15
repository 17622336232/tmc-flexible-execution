"""Native first or later offers. Same physical conditions, no additional consultation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.task_constraints import bind_relation,relation_prompt
from research.flexed_v8.referee import lines,read
from test_flexed_v8_timing_protocol import make,Camera,clock,SITES,observation

ORIGINAL='Return ONLY a JSON object:\n{"action":{"type":"move"}}.\nOnly include fields needed by the chosen action.'


def grant(schema):
    if getattr(schema,"single_target",False):
        return dict(coverage="one",keep_if=dict(asset_id=schema.target),finish="H")
    if getattr(schema,"pair_sources",False):
        return dict(coverage="all",keep_if=dict(blocked=False,extinguisher_present=True),finish="H")
    return dict(coverage="all",detail_if=schema.rule,finish="H")


def simulate(n,first="omit",*,hit=True,flags=None,history=None):
    class Ordinary(Camera):
        def request(self,prompt,data,images):
            self.prompts.append(prompt)
            if self.calls==0:
                self.calls+=1
                msg=dict(action=dict(type="move",goal="S1"))
                if first!="omit":
                    msg.update(work=grant(self.spec) if first=="delegate" else None)
                return msg
            if self.calls==1 and first!="delegate":
                self.calls+=1
                pic=data["current_image_id"]
                if n==40:
                    obs=observation(34,"S1",pic)
                    obs["facts"]["reading"]["possible"]=True
                    goal="D1"
                elif n==42:
                    obs=observation(33,"S1",pic)
                    goal="D1"
                else:
                    obs=dict(object_id="S1",facts=dict(box_count=self.bits[0]),evidence_image_id=pic)
                    goal="D1" if n==39 and hit else "S2"
                return dict(records=[obs],work=grant(self.spec),action=dict(type="move",goal=goal))
            return super().request(prompt,data,images)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg,settings,r=make(root,n,history=history)
        settings["policy"].update(relation_binding=True,**(flags or {}))
        m=Ordinary("flexed",r.inspection,[2 if hit else 3,4,4,3])
        m.prompts=[]
        m.root,m.n=root,{40:38,42:35}.get(n,n)
        m.damage=None
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=ORIGINAL)):
            report,_=control.run(r,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],model=m,
                                trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,
                                started=monotonic())
        assert r.active()=="H" and not r.ledger.conflict and not r.ledger.violations
        return report,r.flight.route,lines(root/"scheduler.jsonl"),m.prompts


class Relations(TestCase):
    def test_compact_relation_needs_only_a_normal_move_and_public_condition(self):
        for n in (39,40,41,42):
            with TemporaryDirectory() as tmp:
                cfg,_,r=make(Path(tmp),n)
                task=cfg["instruction"]
                msg=dict(action=dict(type="move",goal="S3"),work=grant(r.inspection))
                self.assertEqual(bind_relation(r,msg,task)[0].order[0],"S3")
                self.assertIsNone(bind_relation(r,dict(action=msg["action"]),task))
                self.assertIsNone(bind_relation(r,dict(msg,work=None),task))
                for change in (dict(coverage="arbitrary"),dict(finish="S3"),dict(on_read="cancel"),
                               dict(sweep=["S1","S3"]),dict(extra=True)):
                    self.assertIsNone(bind_relation(r,dict(msg,work=dict(msg["work"],**change)),task))
                self.assertIsNone(bind_relation(r,msg,task+" Only the first location."))
                self.assertIsNone(bind_relation(r,dict(msg,action=dict(msg["action"],immediate=True)),task))
                if n==40:
                    other=next(k for k in r.inspection.registry if k!=r.inspection.target)
                    bad=dict(msg["work"],keep_if=dict(asset_id=other))
                    self.assertIsNone(bind_relation(r,dict(msg,work=bad),task))
                self.assertIn('"work":null,',relation_prompt(r.inspection,ORIGINAL))
                self.assertNotIn('"work":',ORIGINAL)

    def test_no_new_call_and_no_rewriting_of_the_first_verified_survey(self):
        for n,expected in ((39,5),(40,2),(41,6),(42,6)):
            for first in ("omit","delegate"):
                with self.subTest(n=n,first=first):
                    result,route,log,prompts=simulate(n,first)
                    self.assertEqual(result["outcome"],"accepted")
                    self.assertEqual(len(result["records"]),expected)
                    self.assertEqual(len(prompts),1+expected)
                    self.assertEqual(route.count("S1"),1)
                    self.assertIn('"work":null',prompts[0])
                    rows=[e for e in log if e["event"]=="relation-response"]
                    self.assertEqual([e["status"] for e in rows],(
                           ["omitted","confirmed"] if first=="omit" else ["confirmed"]))
                    if first=="omit":
                        self.assertEqual(rows[-1]["visible"],1)
                        self.assertEqual(route[1],"D1" if n!=41 else "S2")
                    if n==40:
                        self.assertEqual(route,["S1","D1","H"])

    def test_a_negative_does_not_release_a_detail(self):
        report,route,events,prompts=simulate(39,hit=False)
        self.assertEqual(route,["S1","S2","S3","S4","H"])
        self.assertEqual({v["object_id"] for v in report["records"]},set(SITES))

    def test_claim_bound_to_a_different_photo_cannot_authorize_handoff(self):
        with TemporaryDirectory() as tmp:
            cfg,_,r=make(Path(tmp),39)
            r.move("S1")
            obs,_=r.observe()
            row=dict(object_id="S1",facts=dict(box_count=1),evidence_image_id="bound")
            msg=dict(records=[row],action=dict(type="move",goal="D1"),work=grant(r.inspection))
            self.assertIsNone(bind_relation(r,msg,cfg["instruction"]))
            r.ledger.accept(msg,{"bound":obs},monotonic())
            self.assertEqual(bind_relation(r,msg,cfg["instruction"])[0].next(r.ledger.facts),("D1",))
            for changed in (dict(row,evidence_image_id="unbound"),dict(row,facts=dict(box_count=4))):
                self.assertIsNone(bind_relation(r,dict(msg,records=[changed]),cfg["instruction"]))

    def test_explicit_decline_stops_solicitation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg,opt,r=make(root,39)
            opt["policy"].update(relation_binding=True)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=ORIGINAL)):
                loop=control.Loop(r,root,"flexed",opt)
            prompts=[]
            def run(prompt,data,images):
                prompts.append(prompt)
                return dict(work=None,action=dict(type="move",goal="S1"))
            payload=dict(current_image_id="photo",authorized_task=cfg["instruction"])
            timeline=Timeline(root/"timeline.jsonl")
            for i in (1,2,3):
                loop.step=i
                response,_=loop.linked.ordinary(SimpleNamespace(request=run),payload,[],None,
                                                 timeline)
                self.assertEqual(response["action"]["goal"],"S1")
                self.assertFalse(loop.linked.allow_offer)
            self.assertTrue(all('"work":null' not in p for p in prompts[1:]))

    def test_prospective_public_scope_is_same_as_registered_task(self):
        from scripts.flexed_v8_material_protocol import GROUPS,RELATION_GROUPS,trial,controls
        from scripts.flexed_v8_generalization import config,path,validate
        for before,after in zip(GROUPS,RELATION_GROUPS):
            a,b=trial(before),config(after)
            self.assertEqual(b,read(path(after)))
            self.assertEqual(validate(b),after)
            self.assertFalse(controls(a)["policy"].get("relation_binding",False))
            self.assertTrue(controls(b)["policy"]["relation_binding"])
            self.assertNotEqual(a["seed"],b["seed"])
            self.assertEqual(controls(a)["inspection"].__class__,controls(b)["inspection"].__class__)
            for k in ("transfer","model","effort","per_request","execution_scope",
                      "policy","history","material_sha256","max_sends","motion_budget"):
                self.assertEqual(a[k],b[k])
            with self.assertRaises(ValueError):
                validate(dict(b,relation_binding=False))

    def test_events_use_actual_receiver_and_disjoint_slot(self):
        from scripts.flexed_v8_material_ablation import run
        from test_flexed_v8_paired import costs
        old=costs(clock("box_count",[1]*6,10))
        for m in ("full","wait","fixed","no-G","no-P"):
            r=run(39,(True,False,False,False),5.,m,old)
            self.assertEqual(r["calls"],6)
            self.assertAlmostEqual(r["wait"]+r["overlap"],31.,places=4)
            if m=="wait":
                self.assertFalse(r["G"] or r["P"] or r["overlap"])

    def test_public_coverage_and_separate_mechanical_control(self):
        import csv
        from scripts.flexed_v8_material_report import public,summary
        from scripts.flexed_v8_material_control import appendix
        records=public()
        self.assertEqual(len(records),16)
        stats=summary(records)
        self.assertEqual(stats["decisions"]["adopted"],6)
        self.assertEqual(stats["decisions"]["local_adopted"],0)
        self.assertEqual(stats["arms"]["typefly"]["complete_except_transport"],4)
        self.assertEqual(stats["arms"]["typefly"]["passed"],3)
        self.assertEqual(appendix()["feasible21"],["W","P"])
        with open("docs/FLEXED_V8_MATERIAL_ABLATIONS.csv") as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),84)
        self.assertEqual(sum(int(r["branches"]) for r in rows),1071)
