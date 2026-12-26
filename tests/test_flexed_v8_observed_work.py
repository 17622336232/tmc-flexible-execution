"""Controller-side evidence must shrink possibilities without granting permission."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.dual_sensor import opposite,PairLedger
from research.flexed_v8.observed_work import condition,refreshed,ObservedPlan
from research.flexed_v8.filter_proof import criteria,verify,NOTICE
from research.flexed_v8.task_constraints import TimingScope
from research.flexed_v8.paired_choice import Plan
from research.flexed_v8.task_constraints import bind_relation
from scripts.flexed_v8_visible_bounds import sample,instance,witness,SITES,DETAILS
from scripts.flexed_v8_field_protocol import study,controls
from test_flexed_v8_timing_protocol import make


class Remaining(TestCase):
    def setUp(self):
        task=study(86)
        self.scope=controls(task)["timing_scope"]
        self.proof=verify(task["instruction"],self.scope)
        self.assertIsNotNone(self.proof)
    def test_each_active_mask_has_a_witness_including_ties(self):
        cells=list(sample())
        self.assertEqual(len(cells),212)
        self.assertEqual(sum(v["recovered"] for v in cells),48)
        selected={(v["op"],v["action"]):v for v in cells if v["prefix"]=="0 2"}
        for op,wanted in (("all_max",7),("all_min",4)):
            self.assertEqual(selected[op,"W"]["new"],wanted)
            self.assertTrue(selected[op,"G"]["recovered"])
            self.assertEqual(selected[op,"G"]["recovery"],40.)

    def test_receipt_provenance_invalidation_and_partial_release(self):
        _,ordinary,p,b=instance(81,(0,2))
        self.assertIsInstance(p,ObservedPlan)
        self.assertEqual(len(list(p.active_bits({}))),15)
        self.assertEqual(len(list(p.active_bits({"S1":False}))),15)
        self.assertEqual(len(list(p.active_bits(b.facts))),7)
        self.assertEqual(len(list(ordinary.active_bits(b.facts))),15)
        witness(b,"S3",dict(box_count=2))
        other=refreshed(p,b)
        self.assertEqual(len(list(other.active_bits(b.facts))),3)
        self.assertFalse(any(b.permits(k) for k in DETAILS))
        witness(b,"S4",dict(box_count=2))
        single,=list(refreshed(other,b).active_bits(b.facts))
        self.assertEqual([k for k in SITES if single[k]],["S2","S3","S4"])
        self.assertEqual([k for k in DETAILS if b.permits(k)],["D2","D3","D4"])
        self.assertFalse(b.permits("H"))
        b.rows["S1"]["evidence_image_id"]="replacement"
        self.assertIsNone(refreshed(other,b))
        b.conflict.add("S1")
        self.assertIsNone(condition(ordinary,b))

    def pair(self,view,side,positive=False):
        camera=controls(study(86))["inspection"]
        ledger=PairLedger(SITES,"v",schema=camera)
        work=Plan(SITES,DETAILS,False,False,True,True,True,False,
                  (("blocked",False),("extinguisher_present",True)),"v")
        if view.startswith("S"):
            work=replace(work,order=DETAILS,follow=SITES)
            witness(ledger,view,dict(reading=dict(asset_id=camera.registry[1],blocked=side,possible=positive)))
        else:
            witness(ledger,view,dict(fixture=dict(extinguisher_present=side,possible=positive)))
        return ledger,work

    def test_observed_rejection_can_only_remove_a_complementary_question(self):
        for key,batch in product(("S2","D2"),(False,True)):
            b,source=self.pair(key,key.startswith("S"))
            p=condition(replace(source,batch=batch),b,self.proof)
            self.assertNotIn(opposite(key),p.order)
            self.assertEqual(len(p.excluded),1)
            self.assertEqual(p.excluded[0][1],key)
            self.assertIs(refreshed(p,b),p)
            self.assertNotIn(opposite(key),b.facts)
            self.assertNotIn(opposite(key),b.rows)
            self.assertEqual(len(b.outstanding),6)
            self.assertEqual(len(list(p.active_bits(b.facts))),8)
            for q in p.active_bits(b.facts):
                route=p.route(b.facts,q,False)
                queued=[k for block in route for k in block]
                self.assertNotIn(opposite(key),queued)
                self.assertEqual(set(queued),set(p.order)|{opposite(k) for k in p.order if q[k]})
            b.rows[key]["evidence_image_id"]="foreign"
            self.assertIsNone(refreshed(p,b))

    def test_missing_or_disputed_opposite_stays_live(self):
        for key in ("S2","D2"):
            for positive,claim in ((True,False),(True,True),(False,key.startswith("D"))):
                b,p=self.pair(key,claim,positive)
                self.assertIsNone(condition(p,b))
                if positive is (claim if key=="D2" else not claim):
                    self.assertIs(condition(p,b,self.proof),p)
                else:
                    self.assertIsNone(condition(p,b,self.proof))
            b,p=self.pair(key,key.startswith("S"))
            for alternate in (replace(p,filters=()),replace(p,filters=p.filters[:1])):
                self.assertIsNone(condition(alternate,b,self.proof))
            for alternate in (replace(p,named=True),replace(p,gated=True)):
                self.assertIs(condition(alternate,b),alternate)
            b.epoch="invalid"
            self.assertIsNone(condition(p,b))
            b.epoch="v"
            b.rows.clear()
            self.assertIs(condition(p,b),p)

    def test_two_matching_wrong_claims_do_not_override_task(self):
        for site,key,value in (("D2","extinguisher_present",True),("S2","blocked",False)):
            b,p=self.pair(site,value,False)
            wrong=tuple((k,not v if k==key else v) for k,v in p.filters)
            self.assertIsNone(condition(p,b,self.proof))
            self.assertIsNone(condition(replace(p,filters=wrong),b,self.proof))
            row=b.rows.pop(site)
            b.filter_proof=self.proof
            pic=row["evidence_image_id"]
            self.assertEqual(b.accept(dict(records=[row]),{
                pic:dict(key=site,epoch=b.epoch,received=1.,camera_begin=.5,sha256="bound")},2.),[])
            self.assertIn(opposite(site),[x.name for x in b.outstanding])
            self.assertNotIn(site,b.rows)

    def test_later_offer_cannot_use_a_disputed_or_duplicate_observation(self):
        for extra in (dict(uncertain=True),dict(confidence=0),dict(note="maybe")):
            b,p=self.pair("D2",False)
            b.filter_proof=self.proof
            row=b.rows.pop("D2")
            shown={row["evidence_image_id"]:dict(key="D2",epoch=b.epoch,received=1.,camera_begin=.5,sha256="valid")}
            for raw in (dict(records=[dict(row,**extra)]),dict(records=[row],**extra),dict(records=[row,row])):
                self.assertEqual(b.accept(raw,shown,2.),[])
                self.assertNotIn("D2",b.rows)
                self.assertIn("S2",condition(p,b,self.proof).order)
            self.assertEqual(b.accept(dict(records=[row]),shown,2.),["D2"])
            changed=condition(p,b,self.proof)
            self.assertEqual(b.accept(dict(records=[dict(row,**extra)]),shown,2.),[])
            self.assertIsNone(refreshed(changed,b))

    def test_full_conjunction_only_independent_of_word_order(self):
        def bound(command):
            scope=TimingScope.issued(command,self.scope.camera,parallel=True,combine=True,defer=True)
            return verify(command,scope)
        positive="报告入口畅通并且有灭火器的点位。"
        self.assertEqual(bound(positive).tests,self.proof.tests)
        self.assertNotEqual(bound("找出没有灭火器且通道被堵住的点位。").tests,self.proof.tests)
        self.assertIsNone(verify(positive,self.scope))
        for text in ("不要"+positive,positive+"都必须拍。",positive.replace("并且","或者"),
                    "报告有灭火器的点位。",positive[:-1],positive+NOTICE+"另有要求。",
                    positive.replace("入口畅通","入口不一定畅通")):
            self.assertIsNone(bound(text))
        self.assertEqual(criteria("有裂纹且有车辆",["vehicle_present","cracked"]),
                         (("cracked",True),("vehicle_present",True)))

    def test_cannot_overrule_a_conflicting_first_action_or_invent_a_new_motion(self):
        with TemporaryDirectory() as tmp:
            cfg,setup,r=make(Path(tmp),42)
            r.observation_reduction=True
            witness(r.ledger,"D2",dict(fixture=dict(extinguisher_present=False,possible=False)))
            req=dict(work=dict(coverage="all",keep_if=dict(blocked=False,extinguisher_present=True),finish="H"),
                     action=dict(type="move",goal="S1"))
            task=cfg["instruction"]
            plan,_=bind_relation(r,req,task,typed=True)
            self.assertNotIn("S2",plan.order)
            joint=dict(req,work=dict(req["work"],on_read="together"))
            self.assertIn("S2",bind_relation(r,joint,task,typed=True)[0].order)
            self.assertIsNone(bind_relation(r,dict(req,action=dict(type="move",goal="S2")),task,typed=True))
            self.assertIsNone(bind_relation(r,req,task+"。还有额外工作。",typed=True))
            r.observation_reduction=False
            self.assertIn("S2",bind_relation(r,req,task,typed=True)[0].order)
