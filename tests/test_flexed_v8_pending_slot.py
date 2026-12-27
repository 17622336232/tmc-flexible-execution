"""Negative controls and an independently enumerated conditional program."""
from csv import DictReader
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from research.flexed_v8.pending_slot import EventBounds,PendingSlot,live_slot
from research.flexed_v8.conditional_choice import Prefix,reserve
from research.flexed_v8.paired_choice import Window,Plan
from research.flexed_v8 import departure
from scripts.flexed_v8_inflight_bound import event_paths,timeline
from scripts.flexed_v8_joint_load import instructions,legal_outcomes,thresholds


class TwoVisits(TestCase):
    def setUp(self):
        self.terms=EventBounds(9,6,48)
        self.opt=dict(move_bound=9,photo_bound=6,service_bound=48,home_bound=22,
                   check_bound=.25,guarded_departure=True,require_write=True,cover_custody_loss=True)
        self.slot=PendingSlot(self.terms,100,102,102)
        self.p=Plan(("S1","S2","S3","S4"),("D1","D2","D3","D4"),False,False,
                True,True,True,False,(),"controlled",gated=True)
        self.a=Prefix("P+G",("D1","S2"))
        self.b=Window("S1",710,230,13,True)
        self.goals={k:dict(x=i%4,y=3*(i//4),z=2) for i,k in enumerate(self.p.order+self.p.follow)}

    def test_no_implicit_clock(self):
        ordinary=NS()
        sig=NS(sent_at=100,written_at=102)
        self.assertIsNone(live_slot(ordinary,sig,self.opt,102))
        probe=NS(event_bounds=self.terms)
        self.assertIsNone(live_slot(probe,NS(sent_at=100),self.opt,102))
        for now in (101,148,150,float("inf")):
            self.assertIsNone(live_slot(probe,sig,self.opt,now))
        self.assertEqual(self.slot,live_slot(probe,sig,self.opt,102))
        for bad in (dict(service_bound=49),dict(require_write=False),dict(guarded_departure=False),
              dict(cover_custody_loss=False),dict(disable_second_leg=True),dict(position_method=True)):
            self.assertFalse(self.slot.valid(dict(self.opt,**bad)))

    def test_no_reuse_with_other_camera_or_stage(self):
        for frame,stored,historical,action in (
             (self.b,(),True,self.a),(self.b,("D1",),False,self.a),
             (replace(self.b,pending=False),(),False,self.a),(self.b,(),False,Prefix("G",("S2",))),
             (self.b,(),False,Prefix("P+G",("D2","S2"))),
             (self.b,(),False,Prefix("P+G",("D1","D3")))):
            self.assertFalse(self.slot.eligible(self.opt,action,frame,stored,historical))
        self.assertTrue(self.slot.eligible(self.opt,self.a,self.b,(),False))

    def test_each_event_prefix_and_repair(self):
        for named,repair in product((True,False),repeat=2):
            p=replace(self.p,named=named)
            for bits in legal_outcomes(p):
                path=instructions(p,bits,False)
                events=list(event_paths(path,self.a.visits,self.goals,self.opt,repair))
                for j,_,a,b in events:
                    self.assertEqual(a.seconds-b.seconds,15 if j==2 else 0)
                    self.assertEqual(a.motion,b.motion)
                    self.assertEqual(a.sends,b.sends)
                result=reserve({path},replace(self.b,repair_available=repair),self.goals,
                         dict(self.opt,_pending_slot=self.slot),self.a)
                for attr in ("seconds","motion","sends"):
                    self.assertEqual(result[attr],max(getattr(cost,attr) for j,_,x,cost in events))
                self.assertEqual(result["slot_until"],148)

    def test_live_expiry_has_precedence(self):
        b=NS(violations=[],conflict=False,facts={},offer=())
        r=NS(ledger=b,active=lambda:"D1",intent="read",fresh=lambda:True,motion_limit=160,
             flight=NS(motion=2),execution_deadline_monotonic=1000,return_boundary=None)
        m=NS(request_budget=NS(limit=14),calls=2)
        loop=NS(robot=r,model=m,step=2)
        gate=lambda:departure.Gate(loop,NS(done=lambda:False),
                        dict(motion=148,seconds=699.5,valid_until=self.slot.deadline),None,{})
        with patch.object(departure,"monotonic",return_value=148):
            self.assertFalse(gate()())
        with patch.object(departure,"monotonic",return_value=147.99):
            self.assertTrue(gate()())
            r.execution_deadline_monotonic=847.48
            self.assertFalse(gate()())
            r.execution_deadline_monotonic=1000
            r.ledger.violations.append("revoked")
            self.assertFalse(gate()())

    def test_controlled_slots(self):
        _,cases=timeline(self.opt)
        self.assertEqual(sum(cases.values()),336)
        self.assertEqual(cases["normal",2],9)
        def data(file):
            with (Path(__file__).resolve().parents[1]/"docs"/("FLEXED_V8_"+file+".csv")).open() as f:
                return list(DictReader(f))
        a=data("JOINT_LOADS")
        self.assertEqual(sum(int(v["states"]) for v in a),1725)
        self.assertEqual(sum(v["initial_ok"]=="True" for v in a),29)
        self.assertEqual(len(data("JOINT_AXES")),3*len(a))
        self.assertTrue(all(r["joint_unsupported"]==r["joint_missed"]=="0" for r in data("INFLIGHT_FRONTIER")))
        controls=data("INFLIGHT_STOPS")
        self.assertEqual(len(controls),21)
        self.assertEqual(sum(v["flight"]=="True" for v in controls),9)
        self.assertTrue(all(v["complete"]=="True" for v in controls))

    def test_resource_axis_includes_other_limits(self):
        row=dict(task=1,offer="G",single_seconds=15.,single_motion=5.,single_sends=2,
              joint_seconds=25.,joint_motion=10.,joint_sends=3,
              all_seconds=25.,all_motion=10.,all_sends=3,
              remainder_s=23,remainder_motion=14,remainder_calls=4)
        e,b,c=thresholds(row)
        self.assertEqual((e["single_unsupported"],b["single_unsupported"],c["single_unsupported"]),(9,10,3))
