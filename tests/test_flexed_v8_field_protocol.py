"""Preflight the metered confirmation, version and checks on actual receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as NS
from time import monotonic
from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8.mobile_referee import admitted_time
from research.flexed_v8.mobile_baselines import MobileSkills
from research.flexed_v8.mobile_execution import RowRobot
from research.flexed_v8.task_constraints import repair
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_field_protocol import admission,study,controls,GROUPS,PREVIOUS,LIMIT
from scripts.flexed_v8_generalization import path,validate
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_scalar_loop import Flight,GOALS,history


class Lock(TestCase):
    def test_fresh_and_no_new_role_authority(self):
        for n in GROUPS:
            cfg=study(n)
            self.assertEqual(validate(cfg),n)
            self.assertEqual(cfg,read(path(n)))
            info=public_controls(cfg)
            self.assertEqual(info,controls(cfg))
            self.assertTrue(info["policy"]["confirm_status"])
            self.assertTrue(info["timing_scope"].independent_follow)
            self.assertFalse(info["policy"].get("finite_search"))
            self.assertFalse(info["policy"].get("scalar_camera"))
            self.assertEqual(cfg["effort"],"medium")
            self.assertEqual(cfg["model"],"gpt-6.1-terra")
            self.assertEqual(cfg["order"].count("original"),1)
            self.assertEqual(cfg["seed"],610840+n)
            if getattr(info["inspection"],"single_target",False):
                self.assertIn(info["inspection"].target,cfg["instruction"])
            with self.assertRaises(ValueError):
                controls(dict(cfg,receipt_guard=False))
            with self.assertRaises(ValueError):
                validate(dict(cfg,instruction=cfg["instruction"]+" Extra instruction."))

    def test_cumulative_old_new_and_worker_boundaries(self):
        rows=[(n,m,"new",0) for n in GROUPS for m in study(n)["order"]]
        first=rows[0][:2]
        self.assertEqual(PREVIOUS,895)
        self.assertEqual(admission(PREVIOUS,rows,first)["required"],56)
        for bad in (rows[1:],rows[::-1],rows[:2]+rows[1:]):
            with self.assertRaises(ValueError):
                admission(PREVIOUS,bad)
        with self.assertRaises(ValueError):
            admission(858,rows)
        with self.assertRaises(RuntimeError):
            admission(PREVIOUS,rows,first,worker=True)
        active=[(*first,"active",0)]+rows[1:]
        self.assertTrue(admission(PREVIOUS,active,first,worker=True))
        with self.assertRaises(RuntimeError):
            admission(PREVIOUS,[(*first,"active",1)]+rows[1:],first,worker=True)
        with self.assertRaises(RuntimeError):
            admission(PREVIOUS,active,rows[1][:2])
        last=[(n,m,"sealed",14) for n,m,s,k in rows]
        self.assertEqual(admission(PREVIOUS,last)["available"],1)
        with self.assertRaises(RuntimeError):
            admission(PREVIOUS,last,first)
        with patch("scripts.flexed_v8_field_protocol.LIMIT",PREVIOUS+55):
            with self.assertRaises(RuntimeError):
                admission(PREVIOUS,rows,first)


class Corrections(TestCase):
    def build(self,*,note=None,changed=False,limit=14,version=True):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path=Path(tmp.name)
        cfg=study(83)
        opts=controls(cfg)
        opts["policy"].update(confirm_status=version,strict_search_history=False)
        flight=Flight(path/"flight")
        flight.goals=GOALS
        r=RowRobot(flight,history(),opts,path)
        r.update_work=False
        class Reader:
            calls=0
            deadline_monotonic=flight.until
            request_budget=NS(limit=limit)
            def __init__(self):
                self.inputs=[]
            def request(self,prompt,data,images):
                self.calls+=1
                self.inputs.append((data,images))
                fields=[dict(object_id=q["view"],evidence_image_id=q["image_id"],
                             facts={"box_count":4 if self.calls>1 and changed else 2})
                        for q in data["question_photos"]]
                answer={"records":fields}
                if self.calls==1:
                    answer.update({"未完成":["尚需补查入选项。","需要恢复角度。"]} if note is None else note)
                return answer
        m=Reader()
        r.bind(m)
        skills=MobileSkills(r,cfg["instruction"],path,m,Timeline(path/"timeline.jsonl"),monotonic())
        sites=["S1","S2","S3","S4"]
        for site in sites:
            skills.move(site)
            skills.capture()
        return r,m,skills,skills.payload(sites)

    def test_genuine_second_receipt_and_preservation_of_bytes(self):
        r,m,api,req=self.build()
        answer=m.request("first",*req)
        self.assertFalse(r.ledger.rows)
        self.assertFalse(r.ledger.permits("D1"))
        self.assertFalse(r.packet_ok[1])
        self.assertNotIn("action",answer)
        second=repair(r,m,req,answer,api.request)
        self.assertEqual(m.calls,2)
        self.assertTrue(r.used_clarification)
        self.assertEqual(r.packet_ok,(2,True))
        self.assertEqual(set(r.ledger.rows),set("S"+str(i) for i in range(1,5)))
        self.assertTrue(r.ledger.permits("D1"))
        self.assertEqual([v["data"] for v in m.inputs[0][1]],[v["data"] for v in m.inputs[1][1]])
        self.assertNotIn("instrument",m.inputs[0][0])
        self.assertEqual(set(m.inputs[1][0]),{"instrument","question_photos","recent_images"})
        self.assertEqual(m.inputs[0][0]["question_photos"],m.inputs[1][0]["question_photos"])
        self.assertEqual(len(second["records"]),4)
        logs=lines(r.root/"scheduler.jsonl")
        pic=m.inputs[0][0]["question_photos"][0]["image_id"]
        self.assertIsNone(admitted_time(logs,1,"S1",pic,0.))
        t=admitted_time(logs,2,"S1",pic,0.)
        self.assertTrue(t>0)
        self.assertIsNone(admitted_time(logs,2,"S1",pic,t+1.))
        self.assertIsNone(admitted_time(logs,2,"S1","unseen",0.))
        self.assertIsNone(admitted_time(logs+logs,2,"S1",pic,0.))
        repair(r,m,req,second,api.request)
        self.assertEqual(m.calls,2)

    def test_paper_client_and_one_clarification(self):
        r,m,api,_=self.build(note={"status":"未完成"})
        self.assertTrue(api.probe("S1|S2|S3|S4"))
        self.assertEqual(m.calls,2)
        self.assertEqual(len(api.records),4)

    def test_conflict_is_blocked_before_recording(self):
        r,m,api,req=self.build(changed=True)
        first=m.request("first",*req)
        repair(r,m,req,first,api.request)
        self.assertEqual(m.calls,2)
        self.assertEqual(r.ledger.conflict,{"S1","S2","S3","S4"})
        self.assertFalse(r.ledger.rows)
        self.assertFalse(r.ledger.permits("D1"))
        self.assertEqual(r.packet_ok,(2,False))

    def test_no_new_recheck_authority(self):
        for opts in (dict(limit=1),dict(version=False),dict(note={"status":"cancel"}),
                     dict(note={"未完成":"停止检查"}),dict(note={"unused":"message"}),
                     dict(note={"status":"incomplete","work":{}}),
                     dict(note={"未完成":"未核验","action":dict(type="stop")}),
                     dict(note={"pending":[dict(stop=True)]})):
            r,m,api,req=self.build(**opts)
            a=m.request("first",*req)
            repair(r,m,req,a,api.request)
            self.assertEqual(m.calls,1,opts)
            self.assertFalse(r.ledger.rows)
        for change in ("swapped","epoch","expiry","goal"):
            r,m,api,req=self.build()
            first=m.request("first",*req)
            data,photos=req
            if change=="swapped":
                data["question_photos"].reverse()
            elif change=="epoch":
                r.epoch="new"
            elif change=="expiry":
                r._end=monotonic()+1.
            else:
                data["authorized_task"]+="different"
            repair(r,m,req,first,api.request)
            self.assertEqual(m.calls,1)
            self.assertFalse(r.ledger.rows)
