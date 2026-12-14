from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import attachments as material
from research.flexed_v8 import many_released as many
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read
from scripts.flexed_v8_shown_controls import movement
from test_flexed_v8_many_released import evidence
from test_flexed_v8_released_order import SITES


OPT=read("config/flexed_v8_pressure_05.json")["policy"]
CURRENT=State(SITES,{k:True for k in SITES},"S6",0.,682.,11,4,219.)


class Approach(TestCase):
    def test_forecast_never_reduces_real_reserves(self):
        h=evidence()
        p=dict(OPT,measured_approach=True)
        order=many.available(CURRENT)
        item=h["release_routes"]["6"]["S6>D6"]
        item.update(n=8,groups=4,failed=0)
        quote=many.approach_clock(CURRENT,order,h,p,(2.7,2.9,True),(.1,.6))
        self.assertLess(quote["forecast_s"],quote["reserve_s"])
        self.assertEqual(quote["reserve_s"],15.75)
        self.assertFalse(any(many.forecast_credits(CURRENT,order,p)))
        self.assertTrue(all(many.forecast_credits(CURRENT,order,p,approach=quote)))
        self.assertEqual(many.booking(CURRENT,order,p),many.booking(CURRENT,order,OPT))
        actual=replace(CURRENT,at="D6",remaining=666.,age=.001,sends=10)
        self.assertFalse(many.flight_reserve(actual,"D5",p)["ok"])
        for change in (dict(remaining=669.25),dict(motion_left=121),dict(sends=9)):
            self.assertFalse(many.booking(replace(CURRENT,**change),order,p)["ok"])
        for d in (dict(groups=3),dict(groups=4,failed=1),dict(failed=0,groups=6,n=3)):
            item.update(**d)
            self.assertIsNone(many.approach_clock(CURRENT,order,h,p,(2.7,2.9,True),(.1,.6)))

    def test_no_binding_or_clock_does_not_waive_a_job(self):
        s=replace(CURRENT,facts=dict(CURRENT.facts,D4="seen",D3="seen"),at="D5",
                  remaining=600.,sends=7,motion_left=150.,age=.01)
        r=material.separate_reserve(s,OPT)
        self.assertEqual(r["order"],["D5","D6","D2","D1"])
        self.assertEqual((r["sends"],r["motion"],r["misses"]),(7,103,3))
        for bad in (dict(remaining=r["seconds"]),dict(motion_left=r["motion"]),dict(sends=6),
                    dict(facts=dict(s.facts,S5=False)),dict(age=48.),dict(shutter=False)):
            self.assertFalse(material.separate_reserve(replace(s,**bad),OPT)["ok"])
        self.assertNotIn("D6",s.facts)

    def test_issued_is_not_credited_before_a_response(self):
        h=evidence()
        for mode,count in (("both",1),("different",1),("urgent",2),("ignore",2),("withdraw",2)):
            t=movement(h,OPT,mode=mode)
            self.assertTrue(t["complete"])
            self.assertEqual(t["fields"],12)
            self.assertEqual(t["stops"],count)
            self.assertEqual(len(t["paused"]),int(mode!="withdraw"))
        original=movement(h,OPT,guard=False)
        self.assertTrue(original["complete"])
        self.assertEqual(original["stops"],2)
        shifted=movement(h,OPT,first=2)
        self.assertEqual((shifted["complete"],shifted["target"],shifted["stops"]),(True,"D5",1))

    def test_do_not_credit_or_hide_a_stale_image(self):
        h=evidence()
        check=material.issued
        def simulate_prior_attempt(robot,data,images,site,now):
            ids=material.shown_ids(data)
            for name in ids[:-1]:
                rec=read(robot.root/(name+".json"))
                if rec["key"]==site:
                    robot.presented.add((rec["key"],rec["received"],rec["sha256"]))
            return check(robot,data,images,site,now)
        with patch.object(material,"issued",simulate_prior_attempt):
            x=movement(h,OPT)
        self.assertEqual((x["complete"],x["stops"],x["paused"]),(True,2,[]))
class PendingControls(TestCase):
    def test_a_receipt_during_validation_cannot_fall_back_to_an_old_choice(self):
        from threading import Event
        from research.flexed_v8.mobile import Ledger
        from research.flexed_v8.departure import Pending
        attached,entered,released=Event(),Event(),Event()
        assign,check=Ledger.accept,material.issued
        def hold(robot,data,images,site,now):
            old=check(robot,data,images,site,now)
            if old:
                attached.set()
                self.assertTrue(entered.wait(1.))
            return old
        def blocked(ledger,*args):
            if attached.is_set() and not released.is_set():
                entered.set()
                self.assertTrue(released.wait(1.))
            return assign(ledger,*args)
        def consume(job):
            if entered.is_set():
                released.set()
            return job.worker.result()
        from scripts import flexed_v8_sweep_lab as model
        from time import sleep
        waits=[]
        def release_after_validation(t):
            waits.append(t)
            if len(waits)==2:
                self.assertTrue(attached.wait(1.))
            else:
                sleep(t)
        with patch.object(material,"issued",hold),patch.object(Ledger,"accept",blocked),patch.object(
                Pending,"result",consume,create=True),patch.object(model,"sleep",release_after_validation):
            q=movement(evidence(),OPT,mode="different")
        self.assertTrue(entered.is_set() and released.is_set() and q["complete"])
        self.assertEqual(q["stops"],1)
        self.assertEqual(q["later"][-1][2],"received-before-commit")

    def test_invalid_return_after_budget_is_a_wait(self):
        from time import sleep
        check=material.issued
        def slow(*args):
            if check(*args):
                sleep(.048)
            return None
        with patch.object(material,"issued",slow):
            x=movement(evidence(),OPT,delay=.125)
        self.assertTrue(x["complete"])
        self.assertEqual(x["stops"],1)
        self.assertEqual(x["later"][-1][2],"calculation-limit")

    def test_no_movement_credit_when_receipt_arrives_during_preparation(self):
        from types import SimpleNamespace as Obj
        from time import monotonic
        from research.flexed_v8.departure import launch
        from research.flexed_v8.pair_transit import Superseded
        events=[]
        ledger=Obj(facts={},offer=("S1","S2"),violations=[],conflict=False)
        flight=Obj(gate_at_departure=True,motion=0.)
        robot=Obj(flight=flight,active=lambda:"D1",fresh=lambda:True,ledger=ledger,
                motion_limit=100.,execution_deadline_monotonic=monotonic()+60.,intent=None,
                return_boundary=None,log=lambda event,**kw:events.append(event))
        model=Obj(request_budget=Obj(limit=14),calls=2)
        loop=Obj(options=dict(pause_shown=True),model=model,robot=robot,step=2)
        def go():
            robot.return_boundary=(2,monotonic())
            if not flight.provisional_guard():
                raise Superseded
            flight.provisional_guard.issued()
            events.append("move")
        task=Obj(done=lambda:False)
        self.assertEqual(launch(loop,task,go,event="advance",step=2),(False,None))
        self.assertEqual(events,["advance-intent","advance-withdrawn"])
        self.assertIsNone(flight.provisional_guard)
