"""A task-status reminder cannot replace any image or observation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.conditional_material import limit_payload
from research.flexed_v8.task_constraints import safe_observations
from research.flexed_v8.dual_sensor import PairLedger
from test_flexed_v8_timing_protocol import make


class ReturnAuthorization(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg,self.settings,self.r=make(Path(tmp.name),64)
        self.sites=("S1","S2","S3","S4")
        self.shown={}
        self.rows=[]
        self.questions=[]
        for i,k in enumerate(self.sites):
            pic="onboard_%04d"%(i+2)
            self.shown[pic]=dict(key=k,epoch=self.r.epoch,sha256="bound",received=2.,camera_begin=1.)
            self.questions.append(dict(view=k,field="blocked",image_id=pic,object_id=k))
            self.rows.append(dict(object_id=k,facts=dict(blocked=True),evidence_image_id=pic))

    def image_check(self,raw,count=4):
        prior=deepcopy(raw)
        book=self.r.ledger
        q=self.questions[:count]
        shown={k:self.shown[k] for k in (z["image_id"] for z in q)}
        x=safe_observations(raw,q,book,shown)
        self.assertFalse(book.rows)
        self.assertFalse(book.released)
        self.assertFalse(book.permits("H"))
        self.assertEqual(raw,prior)
        return PairLedger.matches_question(book,x,q,shown),x

    def test_reminding_about_the_end_never_performs_it(self):
        for note in ("H","返回起点 H 并恢复原朝向","回到 H","返回出发点 H 并恢复起始朝向"):
            for key in ("未完成","pending","missing","incomplete","unresolved"):
                accepted,x=self.image_check({"records":self.rows,key:[note]})
                self.assertTrue(accepted)
                self.assertEqual(x,dict(records=self.rows))
        self.assertEqual(self.r.ledger.accept(x,self.shown,3.),list(self.sites))
        self.assertTrue(self.r.ledger.permits("H"))
        self.assertFalse(any(self.r.ledger.permits("D%d"%i) for i in range(1,5)))

    def test_return_cannot_mask_unread_evidence_or_authorize_a_detail(self):
        for item in ("返回起点 H，S1 不确定","S1","H?","H 暂停","返回 D1","H 不允许起飞",
                     "停止后回到 H","H 并核实 S2","返回起点 H，未确认","H及S1",False,None):
            ok,x=self.image_check(dict(records=self.rows,pending=[item]))
            self.assertFalse(ok)
            self.assertFalse(self.r.ledger.permits("D1"))
        for count in (1,2,3):
            ok,x=self.image_check(dict(records=self.rows[:count],missing=["H"]),count)
            self.assertFalse(ok)
            self.assertFalse(x["records"])
        for extra in (dict(uncertain=True),dict(note="S2"),dict(action=dict(type="stop")),dict(pending=["H"])):
            self.assertFalse(self.image_check(dict(records=self.rows,missing=["H"],**extra))[0])
        for update in (dict(facts=dict(blocked=False)),dict(facts=dict(blocked=None)),
                       dict(evidence_image_id="onboard_0003"),dict(object_id="S3"),dict(note="unknown")):
            bad=[dict(self.rows[0],**update),*self.rows[1:]]
            ok,x=self.image_check(dict(records=bad,missing=["H"]))
            self.assertFalse(ok)
            self.assertFalse(x["records"])

    def test_text_review_keeps_exact_task_and_no_photo_authority(self):
        data=dict(task=self.cfg["instruction"],scene={},plan_xml="",evaluation={})
        for msg in (data,dict(data,analysis={},constraints=[])):
            self.assertEqual(limit_payload(self.r,msg,[],{}),(msg,[]))
        for extra in (dict(task="another user instruction"),dict(authorized_task="different"),
                      dict(analysis={}),dict(current_image_id="onboard_0002"),dict(question_photos=[])):
            with self.assertRaises(ValueError):
                limit_payload(self.r,dict(data,**extra),[],{})
        with self.assertRaises(ValueError):
            limit_payload(self.r,data,[{}],{})
        with self.assertRaises(ValueError):
            limit_payload(self.r,data,[],self.shown)
        self.r.flight.platform.evidence_scene_epoch=lambda:"changed"
        with self.assertRaises(ValueError):
            limit_payload(self.r,data,[],{})
