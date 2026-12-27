import csv
import json
from pathlib import Path
import unittest

from research.flexed_v8.connection import History
from research.flexed_v8.mission_policy import dump_data,load_data,install,role
from scripts.flexed_v8_mission_protocol import (PLACES,CAP,PREVIOUS,study,controls,
    admission,ARM,path,PACK,HOME,EXPERIMENT)
from scripts.flexed_v8_mission_run import labels,label_counts
from scripts.flexed_v8_mission_results import difference
from research.flexed_v8 import mobile_referee


def plan():
    return [(i,m,"new",0) for i in PLACES for m in study(i)["order"]]


class TestWholeProgram(unittest.TestCase):
    def test_preserve_typed_paired_data(self):
        network=History({"field":(.9,1.5,5)},{("a",(1.,2.),4):1.})
        original=dict(readers=(network,()),epochs={5:("a",2)},t=[1,2])
        self.assertEqual(load_data(json.loads(json.dumps(dump_data(original)))),original)
        with self.assertRaises(ValueError):
            load_data({"@":"items","data":[["x",3],["x",4]]})
        with self.assertRaises(ValueError):
            load_data({"@":"bad","data":{}})
        with self.assertRaises(ValueError):
            dump_data(float("nan"))
        with self.assertRaises(ValueError):
            dump_data(self)

    def test_different_ledger_and_full_slots(self):
        rows=plan()
        self.assertEqual(len(rows),12)
        self.assertEqual(CAP,PREVIOUS+len(rows)*14)
        self.assertEqual(admission(rows)["available"],168)
        self.assertEqual(admission(rows)["required"],56)
        a,b=rows[:2]
        with self.assertRaises(RuntimeError):
            admission(rows,b[:2])
        with self.assertRaises(ValueError):
            admission(rows[1:])
        with self.assertRaises(ValueError):
            admission([a,(*b[:2],"sealed",3)]+rows[2:])
        for spent in (1,14):
            for child in (False,True):
                with self.assertRaises(RuntimeError):
                    admission([(*a[:2],"active",spent)]+rows[1:],a[:2],worker=child)
        full=[(i,m,"sealed",14) for i,m,_,_ in rows]
        self.assertEqual(admission(full)["used"],CAP)
        self.assertFalse(admission(full)["admitted"])

    def test_real_program_authority(self):
        samples=[]
        for i in PLACES:
            cfg=study(i)
            self.assertEqual(json.loads(path(i).read_text()),cfg)
            self.assertEqual(set(cfg["order"]),set(ARM))
            self.assertEqual(cfg["model"],"gpt-6.1-terra")
            self.assertEqual(cfg["effort"],"medium")
            self.assertEqual((cfg["deadline"],cfg["motion_budget"],cfg["per_arm"],cfg["per_request"]),
                             (720,240,14,45))
            c=controls(cfg)
            self.assertEqual(c["timing_scope"].camera,c["inspection"])
            self.assertFalse(c["policy"].get("split_survey"))
            self.assertFalse(c["policy"].get("width_preference"))
            self.assertFalse(set(c)&{"seed","id","world","truth","control","task_number"})
            samples.append(role(c))
            with self.assertRaises(ValueError):
                controls(dict(cfg,seed=cfg["seed"]+1))
            p=install(cfg["instruction"],"original",c,{},None)
            self.assertIs(p.settings,c)
            with self.assertRaises(ValueError):
                install(cfg["instruction"],"flexed",c,{},dict(answers={}))
        self.assertEqual(len(set(samples)),3)
        for i in (88,91,92,93,94):
            with self.assertRaises(ValueError):
                study(i)

    def test_histogram_only(self):
        regular=mobile_referee.Counter
        before=mobile_referee.score
        with labels():
            self.assertIs(mobile_referee.score,before)
            self.assertEqual(mobile_referee.Counter(["W",[],[],["S1"],"W"]),
                             {"W":2,"[]":2,'["S1"]':1})
            with self.assertRaises(ValueError):
                label_counts([["x",{}]])
        self.assertIs(mobile_referee.Counter,regular)

    def test_failed_task_is_not_a_completed_speedup(self):
        def test_row(m):
            return dict(group="g",method=m,passed=m!="original",elapsed_s=12,body_s=6,
                    wait_s=5,other_s=1,service_s=9,overlap_s=4,restricted_s=12 if m!="original" else 720,
                    dispatched=2,fixed_3_5s=12,fixed_6s=12,fixed_9s=12)
        a=[test_row(m)for m in ARM]
        gains=list(difference(a))
        self.assertIsNone(gains[0]["time_saved"])
        self.assertEqual(gains[0]["capped_gain"],708)
        self.assertEqual(gains[1]["pct"],0.)
        a[1]["body_s"]+=1
        with self.assertRaises(ValueError):
            list(difference(a))

    @unittest.skipUnless(PACK.exists() and EXPERIMENT.exists(),"local archive")
    def test_native_installation(self):
        from scripts.flexed_v8_mission_protocol import inspect_worker
        proof=inspect_worker()
        self.assertEqual(proof["arms"],12)
        self.assertEqual([v[:2] for v in proof["checked"] if v[2]],
                         [[95,m] for m in ARM if m!="original"])
