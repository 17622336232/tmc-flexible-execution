"""Independent risk, authority and outcome counterexamples for the offline offer client."""
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from scripts import flexed_v8_obligation_study as trial
from scripts import flexed_v8_obligation_replan as adaptive
from scripts.flexed_v8_obligation_loop import (Card,CameraRequest,Flow,Work,POSITIONS,
                                                missing, reserve, execute, check)
from scripts.flexed_v8_language import example
from research.flexed_v8.requirements import Goal


SPEED = trial.Flight({(i,j):2. if i[1:]==j[1:] else 4. for i,j in product(trial.SITES,repeat=2)
                      if i!=j},{i:.25 for i in trial.SITES})
SERVICE = trial.Service(1,((5.,1.),)*4,(9.,1.))


def equipment(label,mode):
    text, devices, spec = example(label,0)
    fields = spec["required"]
    criteria = []
    rank = None
    if label == "crack_and_heat":
        criteria = [["cracked","=",True],["temperature",">",70]]
    if label == "thermal_minimum":
        rank = ["temperature","min"]
    goal = Goal.parse(dict(target=spec.get("target"),fields=fields,tests=criteria,
                           rank=rank,orders={}),text)
    return Card(goal,"temperature",mode),devices,spec


def play(card,devices,plan="G",flow=Flow(),**kw):
    io = trial.Calendar(SPEED,SERVICE,devices,**kw)
    execute(card,plan,io.port(),flow=flow)
    return io


class Permissions(unittest.TestCase):
    def test_unknown_identity_and_rank_cannot_be_guessed(self):
        card,devices,spec = equipment("thermal_minimum","either")
        state = missing(card.goal,[{"temperature":70},{"temperature":70},{"temperature":85},{}])
        self.assertEqual((state.selected,state.rejected),((),()))
        # All temperatures equal in this boundary input. All identities must be returned.
        _,devices,spec = example("thermal_minimum",4)
        io = play(card,devices,"reverse",Flow(True,1))
        self.assertTrue(trial.verify(io,card,spec))
        self.assertEqual(len(io.report["records"]),4)
        io.report["records"].pop()
        self.assertFalse(trial.verify(io,card,spec))

    def test_front_exclusion_does_not_grant_detail(self):
        card,devices,spec = equipment("crack_and_heat","released")
        self.assertFalse(devices[0]["cracked"])
        io = trial.Calendar(SPEED,SERVICE,devices)
        io.begin()
        records = []
        for i,v in enumerate(devices,1):
            k = "S"+str(i)
            io.go(k)
            q = CameraRequest(k,io.photo(k,False),("identity","cracked"))
            io.ask((q,),"primary").get()
            if i==1 or v["cracked"]:
                d = "D"+str(i)
                io.go(d)
                q = CameraRequest(d,io.photo(d,False),("temperature",))
                io.ask((q,),"follow").get()
            if v["cracked"] and v["temperature"]>70:
                records.append(dict(object_id=v["identity"],facts=dict(cracked=True,temperature=v["temperature"])))
        io.go("H")
        io.submit(dict(outcome="accepted",records=records))
        self.assertTrue(trial.evaluate(dict(devices=devices,score_spec=spec),io.report)["correct"])
        self.assertFalse(trial.verify(io,card,spec))

    def test_no_early_field_and_no_duplicate(self):
        card,devices,spec = equipment("locate_crack","shared")
        io = play(card,devices)
        self.assertTrue(trial.verify(io,card,spec))
        self.assertFalse(trial.verify(io,replace(card,reuse=False),spec))
        self.assertFalse(trial.verify(io,replace(card,advance=False),spec))
        changed = replace(card,reuse=False)
        other = play(changed,devices)
        self.assertTrue(trial.verify(other,changed,spec))
        self.assertEqual(len(other.pictures),len(io.pictures)+1)
        wrong = [dict(d,identity="EQ-88") if d["identity"]==card.goal.target else d for d in devices]
        failure = trial.run(card,"G",SPEED,SERVICE,wrong,spec)
        self.assertEqual((failure["failure"],failure["seconds"]),("target-unconfirmed",720))

    def test_early_image_not_a_read_or_a_release(self):
        early,devices,spec = equipment("crack_and_heat","local")
        ledger = Work(early)
        self.assertFalse(ledger.photo_allowed("D1"))
        ledger.frames["S1"] = 1
        self.assertTrue(ledger.photo_allowed("D1"))
        ledger.frames["D1"] = 2
        self.assertFalse(ledger.authorized("D1"))
        self.assertRaises(ValueError,ledger.request,"D1")
        late = replace(early,mode="released")
        self.assertNotIn("P",late.dispatchable())
        self.assertNotIn("P",replace(early,advance=False).dispatchable())
        io = play(early,devices,"batch",Flow(True,1))
        self.assertTrue(trial.verify(io,early,spec))
        for denied in (late,replace(early,batch=False),replace(early,advance=False)):
            self.assertFalse(trial.verify(io,denied,spec))

    def test_requests_reserve_a_whole_task_and_one_repair(self):
        card,devices,spec = equipment("crack_and_heat","local")
        certificate = reserve(card,"G",SPEED.bound)
        self.assertTrue(certificate.admitted)
        # Each individual service fits 9. The opening, four main, four
        # possible follow-ups and one missing response need 10 together.
        self.assertFalse(reserve(card,"G",SPEED.bound,requests=9).admitted)
        self.assertTrue(reserve(card,"G",SPEED.bound,requests=10).admitted)
        self.assertFalse(reserve(card,"G",SPEED.bound,horizon=100).admitted)
        self.assertFalse(reserve(card,"G",SPEED.bound,motion=16).admitted)
        all_hot = [dict(v,temperature=88,cracked=True) for v in devices]
        test = trial.run(card,"G",SPEED,SERVICE,all_hot,spec,fault="once")
        self.assertEqual((test["requests"],test["passed"],test["repair"]),(10,1,1))
        self.assertLessEqual(test["seconds"],certificate.bound)

    def test_no_repair_can_be_expected_after_an_outage(self):
        card,devices,spec = equipment("locate","local")
        for fault,ok,repairs in (("persistent",0,1),("loss",0,0),("once",1,1)):
            v = trial.run(card,"G",SPEED,SERVICE,devices,spec,fault=fault,
                          flow=Flow(True,0,("G","W","P","P")))
            self.assertEqual((v["passed"],v["repair"]),(ok,repairs))
            self.assertEqual(v["seconds"]==720,not ok)
            self.assertTrue(v["envelopes"])

    def test_symmetric_offer_no_unseen_label_or_time_in_motion(self):
        card,devices,spec = equipment("crack_and_heat","local")
        flip = [dict(r,cracked=not r["cracked"]) for r in devices]
        first = play(card,devices,"batch",Flow(True,4))
        later = play(card,flip,"batch",Flow(True,4))
        cut = first.asks[0][3]
        for name in ("pictures","moves"):
            accessor = 2 if name=="moves" else 1
            self.assertEqual(*[[r for r in getattr(x,name) if r[accessor]<cut] for x in (first,later)])
        self.assertTrue(all(trial.verify(x,card,spec) for x in (first,later)))

    def test_no_priors_preserves_incumbent(self):
        card,_,_ = equipment("locate_condition","local")
        frozen = trial.select(card,SPEED.bound,{})
        self.assertEqual(frozen["selected"],"G")
        self.assertIsNone(trial.select(card,SPEED.bound,{},requests=1)["selected"])
        self.assertRaises(ValueError,play,card,[],"batch",Flow(True,4))
        self.assertFalse(Flow(True,0,("W","P","G","P")).allowed(replace(card,mode="released"),"G"))

    def test_source_and_physical_time_checked(self):
        card,devices,spec = equipment("crack_and_heat","local")
        io = play(card,devices,"batch")
        self.assertTrue(trial.verify(io,card,spec))
        k,a,b,flag=io.pictures[1]
        io.pictures[1]=(k,a+.01,b+.01,flag)
        self.assertFalse(trial.verify(io,card,spec))

    def test_public_panels_do_not_open_camera_or_history(self):
        with patch.object(trial,"library",side_effect=AssertionError("private access")), \
                patch.object(trial,"vehicle",side_effect=AssertionError("raw log")), \
                redirect_stdout(StringIO()) as out:
            trial.check_public()
        self.assertIn("66480",out.getvalue())

    def test_published_replanning_controls_preserve_all_old_routes(self):
        with patch.object(adaptive,"build",side_effect=AssertionError("reissued")), \
                redirect_stdout(StringIO()) as out:
            adaptive.verify()
        self.assertIn("118560",out.getvalue())

    def test_exactly_the_original_last_target_decision(self):
        card,rows,spec = equipment("locate","local")
        for position in range(4):
            devices = [dict(v) for v in rows]
            hit = next(i for i,v in enumerate(devices) if v["identity"]==card.goal.target)
            devices[hit],devices[position] = devices[position],devices[hit]
            base = play(card,devices,"G",Flow(True))
            new = play(card,devices,"G",Flow(True,0,("G","G","G","P")))
            self.assertTrue(trial.verify(new,card,spec))
            self.assertEqual(new.report,base.report)
            if position==3:
                self.assertLess(new.now,base.now)
            else:
                self.assertEqual(new.now,base.now)

    def test_short_when_waiting_may_stop_before_an_extra_shutter(self):
        card,rows,spec = equipment("crack_and_heat","local")
        short = replace(SERVICE, group=(1.1,1.))
        session = trial.Calendar(SPEED,short,rows)
        execute(card,"batch",session.port(),flow=Flow(True,4))
        self.assertFalse(any(v[-1] for v in session.pictures))
        self.assertTrue(trial.verify(session,card,spec))

    def test_pipelining_one_or_more_reuses_actual_captures_only(self):
        card,rows,spec = equipment("crack_and_heat","local")
        long = replace(SERVICE,group=(22.,1.))
        y = trial.run(card,"batch",SPEED,long,rows,spec,flow=Flow(True,4))
        self.assertEqual((y["passed"],y["prepared"]),(1,4))
        self.assertEqual(y["adopted"],sum(d["cracked"] for d in rows))
        self.assertIsNone(reserve(replace(card,mode="released"),"batch",SPEED.bound,
                                  flow=Flow(True,4)))
