"""Sensor scope, paired timing and genuine receipt-driven width changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import detail_timing,scalar_history,scalar_read
from research.flexed_v8.mobile_baselines import MobileSkills
from research.flexed_v8.mobile_execution import RowRobot
from research.flexed_v8.referee import lines
from scripts.flexed_v8_scalar_control import evaluate
from scripts.flexed_v8_joint_protocol import study
from scripts.flexed_v8_material_protocol import controls
from scripts.flexed_v8_sensor_projection import packet
from test_flexed_v8_paired import Flight,GOALS,costs


def fixture(n=74):
    opts=controls(study(n))
    return opts["inspection"],opts["policy"]


def pairs(together=4.,each=5.,written=3.,*,n=74):
    camera,_=fixture(n)
    def event(t,u):
        return dict(status="complete",duration=t,write_s=u)
    return [dict(block=str(i),field=camera.second,shape=scalar_read.shape(camera,camera.second),
            each=[event(each,written),event(each,written)],together=[event(together,1.)],agree=True)
            for i in range(4)]


def history():
    return dict(costs([]),stage_series=[],series=[],two_views=[])


class Clocks(TestCase):
    def setUp(self):
        self.sensor,self.opt=fixture()

    def test_decide_both_directions(self):
        def at(previous,rows):
            return detail_timing.estimate(rows,previous,5.,self.opt)["selected"]
        self.assertEqual(at("each",pairs()),"together")
        self.assertEqual(at("together",pairs(13.)),"each")
        self.assertEqual(at("each",pairs()[:3]),"each")
        with self.assertRaises(ValueError):
            at("each",pairs()+pairs()[:1])
        for k,v in (("status","timeout"),("write_s",None),("write_s",6.)):
            data=pairs()
            data[0]["together"][0][k]=v
            self.assertEqual(at("each",data),"each")
        data=pairs()
        data[0]["agree"]=False
        self.assertEqual(at("each",data),"each")

    def test_fastest_overlap_stress_and_nonparallel_case(self):
        # The point estimate at one second would save 1.2 s. If either
        # leg hides all three seconds of waiting, a joint read loses .8 s.
        rows=pairs(5.8,4.,1.)
        estimate=detail_timing.estimate(rows,"each",1.,self.opt)
        self.assertAlmostEqual(estimate["gain_over_predicted_s"],1.2)
        self.assertAlmostEqual(estimate["gain_over_stream_s"],-.8)
        self.assertEqual(estimate["selected"],"each")
        self.assertEqual(detail_timing.estimate(rows,"each",0.,self.opt,parallel=False)["selected"],"together")

    def test_shapes_and_sensor_role_isolation(self):
        sensor=self.sensor
        drawer=NS(scalar_camera=True,typed_camera=True,dual_reader=True,inspection=sensor)
        q=[dict(view=k,object_id=k,image_id="observed"+k,field=sensor.name(k)) for k in ("S1","D2")]
        for qs in (q,q[::-1]):
            self.assertFalse(scalar_read.applies(drawer,dict(question_photos=qs)))
        self.assertTrue(scalar_read.applies(drawer,dict(question_photos=q[:1])))
        self.assertFalse(scalar_read.applies(drawer,dict(action="move")))
        drawer.scalar_shapes=()
        self.assertFalse(scalar_read.applies(drawer,dict(question_photos=q[:1])))
        self.assertNotEqual(scalar_read.shape(sensor,"asset_id"),scalar_read.shape(fixture(78)[0],"asset_id"))
        old=dict(two_views=[{"field":sensor.first}],stage_series=[1])
        b=dict(series=[],services=[],detail=pairs())
        c=scalar_history.calibration(old,b,sensor,dict(scalar_camera=True))
        self.assertFalse(c["two_views"] or c["stage_series"])
        self.assertEqual(len(c["detail_pairs"]),4)
        c=scalar_history.calibration(old,b,sensor,dict(scalar_camera=True,scalar_shapes=()))
        self.assertEqual(c["two_views"],old["two_views"])
        self.assertEqual(len(c["detail_pairs"]),0)

    def test_full_semantic_loop_and_actual_evidence(self):
        b=dict(series=[],detail=pairs(),services=[])
        with patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h):
            for n in (74,80):
                with self.subTest(n=n):
                    bits=(True,True,False,False)
                    r=evaluate(n,bits,"ordinary","supported-pair",history(),b)
                    self.assertTrue(r["duo"])
                    self.assertEqual(r["projected"],1)
                    sep=evaluate(n,bits,"ordinary","supported",history(),b)
                    self.assertEqual(sep["calls"],r["calls"]+1)
                    self.assertFalse(sep["duo"])
                    for flag in ("disable_grouping","disable_experience"):
                        r=evaluate(n,bits,"ordinary","supported-pair",history(),b,
                                   options={flag:True} if flag=="disable_grouping" else {},
                                   mode="full" if flag=="disable_grouping" else "fixed")
                        self.assertFalse(r["duo"])
            for n in (76,78):
                # With no primary timing support the ordinary local plan
                # clears each new detail immediately, so none form a pair.
                r=evaluate(n,(True,True,False,False),"ordinary","supported-pair",history(),b)
                self.assertFalse(r["duo"])
                self.assertEqual(r["detail_why"],"not-applicable")

    def test_pair_after_two_deferred_real_releases(self):
        h=history()
        def events(field,value):
            return [dict(status="complete",field=field,n=1,outcome=[value],block=str(i),
                         duration=6.,write_s=2.) for i in range(4)]
        h["two_views"]=events("box_count",1)
        b=dict(series=[],detail=pairs(),services=[dict(v,shape=pairs()[0]["shape"])
                    for v in events("asset_id",True)])
        with patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h):
            r=evaluate(76,(False,True,True,False),"ordinary","supported-pair",h,b)
            self.assertTrue(r["duo"])
            self.assertGreater(r["delayed"],0)
            self.assertEqual(r["calls"],6)

    def test_image_and_release_bindings(self):
        sensor=self.sensor
        qs=[dict(view=k,object_id=k,image_id="p"+k,field=sensor.name(k)) for k in ("D2","D4")]
        r=[dict(object_id=q["view"],evidence_image_id=q["image_id"],facts={"asset_id":"test"}) for q in qs]
        def read(o):
            return scalar_read.validated(sensor,qs,o)
        self.assertEqual(read(dict(records=r[:1])),{"D2":"test"})
        self.assertIsNone(read(dict(records=r+r)))
        self.assertIsNone(read(dict(records=r,action={})))
        self.assertIsNone(read(dict(records=[dict(r[0],evidence_image_id="pD4")])))
        self.assertIsNone(read(dict(records=[dict(r[0],facts={"asset_id":3})])))
        with self.assertRaises(ValueError):
            packet(sensor,[qs[0],qs[0]])

    def test_malformed_does_not_release_a_paid_repair(self):
        from research.flexed_v8.task_constraints import repair
        from experiments.flexible_execution.timeline import Timeline
        from time import monotonic
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            cfg=study(74)
            settings=controls(cfg)
            settings["policy"]["scalar_camera"]=True
            flight=Flight(p/"flight")
            flight.goals=GOALS
            b=dict(series=[],detail=[],services=[])
            r=RowRobot(flight,dict(history(),scalar_bank=b),settings,p)
            r.update_work=False
            class Read:
                calls=0
                deadline_monotonic=flight.until
                request_budget=NS(limit=14)
                def request(self,prompt,data,images):
                    self.calls+=1
                    self.input=data
                    return dict(records=[],action=dict(type="stop"))
            m=Read()
            r.bind(m)
            api=MobileSkills(r,cfg["instruction"],p,m,Timeline(p/"timing.jsonl"),monotonic())
            api.move("S1")
            api.capture()
            data,pics=api.payload(["S1"])
            result=m.request("sensor",data,pics)
            self.assertIn("invalid_camera_contract",result)
            self.assertNotIn("action",result)
            self.assertNotIn("authorized_task",m.input)
            self.assertFalse(r.packet_ok[1])
            self.assertFalse(r.ledger.rows)
            self.assertEqual(repair(r,m,(data,pics),result,lambda *a:self.fail("unapproved repair")),result)
            self.assertEqual(m.calls,1)
            self.assertEqual(sum(e["event"]=="invalid-camera-contract" for e in lines(p/"scheduler.jsonl")),1)
