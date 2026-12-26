"""A planner claim alone is never a receipt for reuse."""
import unittest
from copy import deepcopy
from hashlib import sha256
from research.flexed_v8.mobile_referee import admitted_time
from research.flexed_v8.reuse_referee import valid
from research.flexed_v8.inspection_referee import item


class Audit(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(receipt_guard=True,same_exposure_lookup=True,instruction="Count containers")
        self.run=dict(started=0.,elapsed=30.,method="srdrone")
        self.events=[dict(event="receipt",call=1,t=7.05,accepted=["S1"],source_ids=["pic"]),
                     dict(event="reuse-accepted",calls=[1],t=10.,sites=["S1"],images=["pic"],
                          exposures=["ex1"],scope=sha256(self.cfg["instruction"].encode()).hexdigest(),after=1)]
        self.packet=dict(input={"current_image_id":"pic"},return_monotonic_seconds=7.,
                         dispatched_monotonic_seconds=2.,image_sha256=["hash"],
                         output={"records":[dict(object_id="S1",evidence_image_id="pic",facts={"box_count":4})]})
        self.source=dict(key="S1",exposure="ex1",start=.5,finish=1.,valid=True,sha256="hash")
        self.step=dict(event="action",op="p",args=["S1"],started=9.,ended=11.,ok=True)
        self.kw=dict(cfg=self.cfg,run=self.run,events=self.events,calls=[self.packet],bound={"pic":self.source},
                     actions=[self.step],admitted_time=admitted_time,
                     parse=lambda r,sites:item(r,sites,"shortage"),sites={"S1"})

    def test_ordinary_replan_must_have_exactly_one_accepted_receipt(self):
        self.assertTrue(valid(**self.kw))
        e=self.events
        for broken in (e[:1],e[1:],e[:1]+e,e+[e[-1]],
                       [dict(e[0],accepted=[]),e[-1]],[dict(e[0],t=11.),e[-1]],
                       [dict(e[0],source_ids=["pic2"]),e[-1]],
                       [e[0],dict(e[-1],after=0)]):
            self.assertFalse(valid(**dict(self.kw,events=broken)))
        for f,v in (("exposures",["ex2"]),("calls",[2]),("scope","stale"),("images",["pic2"])):
            self.assertFalse(valid(**dict(self.kw,events=[e[0],dict(e[-1],**{f:v})])))
        for key,value in (("same_exposure_lookup",False),("instruction","new command")):
            self.assertFalse(valid(**dict(self.kw,cfg=dict(self.cfg,**{key:value}))))
        self.assertFalse(valid(**dict(self.kw,actions=[dict(self.step,args=["fresh:S1"])])))

    def test_content_time_and_observation(self):
        for change in (dict(valid=False),dict(sha256="different"),dict(finish=5.)):
            self.assertFalse(valid(**dict(self.kw,bound={"pic":dict(self.source,**change)})))
        k=deepcopy(self.kw)
        k["calls"][0]["output"]["records"][0]["facts"]={"asset_id":"no"}
        self.assertFalse(valid(**k))
        for change in (dict(output={}),dict(image_sha256=[]),dict(error={"code":"timeout"})):
            self.assertFalse(valid(**dict(self.kw,calls=[dict(self.packet,**change)])))

    def test_explicit_reread_may_not_use_the_saved_fact(self):
        e=dict(event="fresh-observation",sites=["S1"],images=["pic"],after=0,t=1.9)
        done=dict(e,event="fresh-accepted",after=1,t=7.06)
        self.step.update(args=["fresh:S1"],started=1.8)
        self.assertTrue(valid(**dict(self.kw,events=[e,self.events[0],done])))
        self.assertFalse(valid(**dict(self.kw,events=[e,self.events[0]])))
        self.assertFalse(valid(**dict(self.kw,events=[e,done])))
        self.assertFalse(valid(**dict(self.kw,events=[e,dict(self.events[0],accepted=[]),done])))
