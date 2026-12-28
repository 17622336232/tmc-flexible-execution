"""Decision, risk, exposure and chronological pricing checks without a live service."""
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch
from dataclasses import replace
from copy import deepcopy
from research.flexed_v8.mobile import Costs
from scripts import flexed_v8_whole_program as programs
from scripts import flexed_v8_whole_contract as guard
from scripts import flexed_v8_before_offer as catalog
from scripts import flexed_v8_catalog_source as earlier
from scripts import flexed_v8_whole_report as report
from scripts import flexed_v8_shift_prices as shift
from scripts import flexed_v8_shift_report as analysis

OPT = dict(compute_ms=40,margin=.25,min_rows=4)
CAMERA = programs.INSTRUMENT
Price = programs.Price


def matrix(value=Price(45,45), size=4):
    return [(str(i),str(j),Price(50,50),value) for i in range(size) for j in range(4)]


def answer(fit, key="contract", sensor=CAMERA):
    return programs.vote(fit,key,OPT,instrument=sensor)["selected"]


def key():
    return guard.StartKey("contract",CAMERA,"build",("S1",708,235,13,False,True),"history",("orders",))


def opening():
    p = Obj(named=False,batch=False,width_implicit=True,follow_open=True,order=("S1","S2"),
            follow=("D1","D2"),epoch="session")
    f = Obj(at="S1",pending=False,repair_available=True,seconds=708.36,motion=235,sends=13)
    s = "sensor"
    t = Obj(camera=s,instruction_hash="first",parallel=True,combine=True,defer=True,
            independent_follow=True,reusable=False)
    c = Obj(**{k:[] for k in catalog.FIELDS})
    c.opening_tls = 1.4
    c.goals = {"S1":(0,0),"S2":(1,1)}
    c.prior = {"weight":1}
    c.shots = [.2]
    o = dict(OPT)
    leg = dict(ok=True,seconds=520,motion=184,sends=9)
    q = dict(changed=True,selected="together",program="survey",branches=4,
             signature=programs.binding(p,t,o,c.goals),return_order=("D2","D1"),
             reference=dict(leg),stream=dict(leg),proof=dict(leg))
    return p,f,s,c,o,t,q


def certificate(args, instance="build"):
    return guard.certificate(*args,runtime=instance,instrument=CAMERA)


class Prices(TestCase):
    def test_full_marginals(self):
        values = matrix()
        fit = programs.fit("contract",values)
        self.assertEqual((fit.clock_count,fit.source_count),(4,4))
        self.assertEqual(answer(fit),"survey")
        self.assertEqual(answer(fit,sensor=None),"stream")
        self.assertEqual(answer(fit,key="other"),"stream")
        self.assertEqual(answer(fit,sensor="live"),"stream")
        self.assertEqual(answer(report.penalty(fit)),"stream")
        self.assertIsNone(programs.fit("contract",values[:-1]))
        self.assertIsNone(programs.fit("contract",matrix(size=3)))
        self.assertRaises(ValueError,programs.fit,"contract",values+[values[0]])

    def test_failure_gate_and_uncertainty(self):
        for bad in (Price(1,25,0,.001),Price.unknown(720),Price(49.75,49.75)):
            self.assertEqual(answer(programs.fit("contract",matrix(bad))),"stream")
        values = matrix()
        # Each reset of a layout leaves its clock block intact.
        values[:4]=[(a,b,p,Price(90,90)) for a,b,p,q in values[:4]]
        self.assertEqual(answer(programs.fit("contract",values)),"stream")
        self.assertRaises(ValueError,report.penalty,programs.fit("contract",matrix(Price.unknown(720))))

    def test_charges_are_complete_and_capped(self):
        row = dict(complete=True,calls=13,elapsed=42.,observed=[["S1","S2","S3","S4"],["D1"]])
        self.assertEqual(report.receipt_cost(row,7),49.)
        self.assertEqual(report.receipt_cost(dict(row,calls=14),7),720.)
        self.assertEqual(report.receipt_cost(dict(row,complete=False),7),720.)
        self.assertEqual(report.receipt_cost(dict(row,observed=[["S1"],["S2"]]),7),42.)


class PriceContract(TestCase):
    def test_binding_prices_budgets_and_software(self):
        args = opening()
        valid = certificate(args)
        self.assertIsNotNone(valid)
        self.assertNotEqual(certificate(args,"other-release"),valid)
        for alter in (lambda p,f,s,c,o,t,q:c.shots.append(.5),
                lambda p,f,s,c,o,t,q:c.prior.update(weight=2),
                lambda p,f,s,c,o,t,q:c.legs.append((2,3.)),
                lambda p,f,s,c,o,t,q:setattr(c,"opening_tls",1.5),
                lambda p,f,s,c,o,t,q:setattr(f,"sends",11),
                lambda p,f,s,c,o,t,q:setattr(f,"seconds",505),
                lambda p,f,s,c,o,t,q:setattr(f,"pending",True),
                lambda p,f,s,c,o,t,q:setattr(t,"defer",False),
                lambda p,f,s,c,o,t,q:setattr(p,"named",True),
                lambda p,f,s,c,o,t,q:q.pop("return_order"),
                lambda p,f,s,c,o,t,q:q.update(return_order=("D2","D2")),
                lambda p,f,s,c,o,t,q:q["stream"].update(ok=False)):
            mutated = deepcopy(args)
            alter(*mutated)
            self.assertNotEqual(certificate(mutated),valid)

    def test_binding_rejects_second_model_under_old_stamp(self):
        k = key()
        fit = programs.fit(k.intent,matrix())
        item = guard.bind(k,fit)
        self.assertEqual(guard.select(k,item,OPT)["selected"],"survey")
        self.assertEqual(guard.select(replace(k,prices="alt"),item,OPT)["selected"],"stream")
        self.assertEqual(guard.select(k,replace(item,estimate=replace(fit,clock_count=30)),
                                      OPT)["selected"],"stream")
        self.assertRaises(ValueError,guard.bind,k,replace(fit,contract="other"))

    def test_wrong_history_and_forecast_do_not_match(self):
        k = key()
        profile = programs.fit(k.intent,matrix())
        source = catalog.Manifest("past-a","fitted-a",k.runtime)
        receipt = catalog.pack(guard.stamp(k),source,profile)
        snapshot = catalog.snapshot([receipt])
        self.assertIs(snapshot.lookup(k),receipt)
        wrong = catalog.pack(guard.stamp(k),replace(source,observed="past-b"),profile)
        self.assertIsNone(replace(snapshot,items=(wrong,)).lookup(k))
        other = catalog.pack(guard.stamp(k),source,report.penalty(profile))
        self.assertIsNone(replace(snapshot,items=(other,)).lookup(k))
        self.assertIsNone(snapshot.lookup(replace(k,runtime="old")))
        self.assertIsNone(snapshot.lookup(replace(k,instrument="live")))
        self.assertRaises(ValueError,catalog.snapshot,[receipt,wrong])
        self.assertRaises(ValueError,catalog.snapshot,[receipt,receipt])

    def test_planner_must_not_read_live_connection(self):
        with earlier.without_opening_clock():
            c = Costs.__new__(Costs)
            c.opening_tls = 1.5
            with self.assertRaises(AssertionError):
                _ = c.opening_tls

    def test_preserve_without_support(self):
        p,f,s,c,o,t,q = opening()
        q.update(preferred="each")
        fit = programs.fit("contract",matrix())
        entry = catalog.pack("new",catalog.Manifest("past","fitted","build"),fit)
        with patch.object(guard,"_STANDARD",return_value=q):
            call = catalog.opener("build",catalog=catalog.snapshot([entry]))
            proposal = call(p,f,s,c,o,t,instrument=CAMERA)
        self.assertEqual(proposal["selected"],"each")
        self.assertNotIn("return_order",proposal)
        self.assertFalse(proposal["historical"])


class Sensitivity(TestCase):
    def test_throttle_applies_after_write(self):
        self.assertEqual(shift.shift(5,1,"single-slow",("S1",)),(9.75,1,1))
        self.assertEqual(shift.shift(5,1,"group-slow",("S1",)),(5,1,0))
        self.assertEqual(shift.shift(4,2,"group-slow",("D1",)),(4,2,0))
        self.assertRaises(ValueError,shift.shift,47,1,"single-slow",("S2",))
        self.assertRaises(ValueError,shift.delay,"single-slow",("S1","D1"))
        self.assertRaises(ValueError,shift.delay,"unregistered",("S2",))

    def test_source_counts_not_question_multiplicity(self):
        clocks = {"a":1,"b":1,"c":2}
        items = [(k,"0","","base/"+tag) for k in (1,2) for tag in clocks]
        w = analysis.weights(items,{1:{"0":4},2:{"0":1}},clocks)
        self.assertAlmostEqual(sum(w.values()),1.)
        self.assertEqual(w[items[0]],.125)
        self.assertEqual(w[items[2]],.25)
        self.assertEqual(w[items[-1]],.25)
