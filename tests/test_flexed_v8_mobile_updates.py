"""Active-scope reconciliation and explicit conditional authority."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from research.flexed_v8.inbound import capacity
from research.flexed_v8.mobile import Ledger,State
from research.flexed_v8.intent import Intention,local_action,release_finish
from research.flexed_v8.referee import read
from scripts.flexed_v8_mobile_rollforward import omission_check
from scripts.flexed_v8_mobile_limits import limits


SITES=tuple("S%d"%i for i in range(1,7))
PLAN=dict(sweep=list(SITES),detail_if="cracked",finish="H")
FULL=dict(PLAN,on_record="local_detail",on_finish="return_verified")
OPTS=read("config/flexed_v8_mobile_05.json")["policy"]


class Updates(unittest.TestCase):
    def test_every_partial_list(self):
        self.assertEqual(omission_check(),dict(complete=729,incomplete=3367,false_accept=0,false_reject=0))

    def test_residual_needs_previous_plan_and_does_not_release(self):
        initial=Intention()
        suffix=dict(PLAN,sweep=["S4","S5","S6"])
        facts={"S1":True,"S2":False,"S3":False}
        self.assertFalse(initial.update(SITES,dict(work=suffix),facts,False).order)
        before=initial.update(SITES,dict(work=PLAN),{},False)
        after=before.update(SITES,dict(work=suffix),facts,False)
        self.assertEqual(after.order,SITES)
        self.assertFalse(after.on_record or after.on_finish)
        self.assertFalse(before.update(SITES,dict(work=suffix),dict(S1=True,S2=False),False).order)
        self.assertFalse(before.update(SITES,dict(work=dict(suffix,sweep=["D2","S4","S5","S6"])),facts,False).order)
        self.assertFalse(before.update(SITES,dict(work=suffix),facts,True).order)
        self.assertFalse(before.update(SITES,dict(work=None),facts,False).order)

    def test_authority_cannot_be_inferred_or_self_granted(self):
        past=Intention().update(SITES,dict(work=FULL),{},False)
        vanilla=Intention().update(SITES,dict(work=PLAN),{},False)
        revoke=past.update(SITES,dict(work=dict(PLAN,on_finish="cancel",on_record="cancel")),{},False)
        self.assertTrue(past.on_record and past.on_finish)
        self.assertFalse(revoke.on_record or revoke.on_finish or vanilla.on_record or vanilla.on_finish)
        ledger=Ledger(SITES,"v")
        row=dict(object_id="S1",facts=dict(cracked=True),evidence_image_id="photo")
        answer=dict(action=dict(type="record"),records=[row])
        ledger.accept(answer,{"photo":dict(epoch="v",sha256="a",key="S1",received=1)},2)
        self.assertEqual(local_action(past,past,"S1",answer,ledger,"photo"),"D1")
        for a,b in ((past,revoke),(revoke,past),(vanilla,past)):
            self.assertIsNone(local_action(a,b,"S1",answer,ledger,"photo"))
        self.assertIsNone(local_action(past,past,"S1",answer,ledger,"old"))
        self.assertIsNone(local_action(past,past,"S2",answer,ledger,"photo"))
        self.assertFalse(release_finish(past,past,answer,ledger,None))
        ready=SimpleNamespace(violations=[],conflict=set(),permits=lambda k:k=="H")
        self.assertTrue(release_finish(past,past,answer,ready,None))
        for a,b in ((past,revoke),(revoke,past),(vanilla,past)):
            self.assertFalse(release_finish(a,b,answer,ready,None))
        self.assertFalse(release_finish(past,past,dict(answer,report=dict(outcome="incomplete")),ready,None))
        self.assertFalse(release_finish(past,past,dict(action=dict(type="observe")),ready,None))

    def test_commitment_does_not_buy_an_extra_request(self):
        state=State(SITES,{},"S1",.01,710.,12,2,220.)
        unpaid=capacity(state,"S2",OPTS)
        active=capacity(replace(state,verified_finish=True),"S2",OPTS)
        self.assertFalse(unpaid["ok"])
        self.assertFalse(active["ok"])
        self.assertEqual(unpaid,active)
        self.assertEqual(active["sends"],13)
        later=replace(state,at="S5",facts=dict.fromkeys(SITES[:4],False),verified_finish=True,sends=4)
        self.assertFalse(capacity(later,"S6",OPTS)["ok"])
        self.assertEqual(capacity(later,"S6",OPTS)["sends"],5)
        self.assertTrue(capacity(replace(later,sends=5),"S6",OPTS)["ok"])
        self.assertFalse(capacity(replace(state,verified_finish=True,sends=11),"S2",OPTS)["ok"])
        self.assertFalse(capacity(replace(state,verified_finish=True),"D1",OPTS)["ok"])
        for consent in (True,False):
            tested=limits(OPTS,verified_finish=consent)
            self.assertEqual(tested["decisions"],612)
            self.assertEqual(tested["lost"]+tested["unsafe"],0)
