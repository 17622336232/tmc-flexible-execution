from dataclasses import replace
from itertools import permutations
from statistics import mean
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch
from scripts import flexed_v8_position_control as locations
from scripts import flexed_v8_recent_times as times
from scripts import flexed_v8_run_sequence as series
from scripts import flexed_v8_role_report as roles
from scripts import flexed_v8_stale_trial as reply
from scripts import flexed_v8_ordinal as cost
from scripts import flexed_v8_role_support as gate
from research.flexed_v8.experience import Price,Sample

CLOCK = {"k":(81,((6,1),(7,1),(8,1),(9,1)),(10,1))}


class HonestClocks(TestCase):
    def test_ordinal_depends_on_request_number_only(self):
        with patch.object(cost.environment,"held",return_value=CLOCK):
            f = lambda group,past:cost.ordinal(82,"base/k",group,past)
            self.assertEqual(f(["S2"],[]),f(["S1"],[]))
            self.assertEqual(f(["S3"],[["S1"],["D1"]]),(7,1,0))
            self.assertEqual(f(["S3"],[["S2"],["D2"],["S1"]]),(8,1,0))
            self.assertEqual(f(["S2","S3","S4","S1"],[]),(10,1,0))
            self.assertRaises(ValueError,f,["S2","D1"],[])
            self.assertRaises(ValueError,f,["S1","S2","S3","S4"],[["S1"]])

    def test_first_identical_even_when_second_differs(self):
        with patch.object(reply.timing,"held",return_value=CLOCK):
            def earlier(tag,stage):
                return reply.charge(81,tag+"/k",["S"+str(stage)],[] if stage==1 else [["S1"]])
            self.assertEqual(earlier("isolated",1),earlier("single-slow",1))
            self.assertEqual(earlier("isolated",2),(7,1,0))
            self.assertEqual(earlier("single-slow",2),(11.75,1,1))
            self.assertEqual(reply.charge(81,"group-slow/k",["S2","S3","S4"],[["S1"]]),(14.75,1,1))
            self.assertRaises(ValueError,reply.charge,81,"group-slow/k",["S3","S4"],[["S1"]])

    def test_count_permutation_preserves_timing_and_total_mass(self):
        plan = Obj(collective=False,gated=True,order=("S1","S2","S3","S4"))
        sensor = Obj(valid=lambda k,v: type(v) is int,matches=lambda v:v<2,first="boxes")
        x = Sample("first","source",6.,(1,0,2,3),weight=.75)
        groups = {"empirical":[x],"bootstrap":[x,x]}
        result = locations.exchange(groups,plan,sensor,plan.order,"boxes")
        self.assertEqual(len(result["empirical"]),6)
        self.assertEqual(sum(v.weight for v in result["bootstrap"]),1.5)
        for v in result["empirical"]:
            self.assertEqual((v.duration,v.block),(6.,"source"))
            self.assertEqual(sorted(v.outcome),[0,1,2,3])
        for pos in range(4):
            self.assertAlmostEqual(sum(v.weight*(v.outcome[pos]<2) for v in result["empirical"]),.375)
        self.assertEqual(x.outcome,(1,0,2,3))


class Feedback(TestCase):
    def test_only_credentialed_local_receipts(self):
        tags = [["S"+str(i+1)] for i in range(4)]
        success = [(sites,6,1,None) for sites in tags]
        self.assertEqual(times.receipt(success,tags,returned=True),(5,)*4)
        self.assertIsNone(times.receipt(success,tags,returned=False))
        self.assertIsNone(times.receipt(success,tags[::-1],returned=True))
        self.assertIsNone(times.receipt(success[:-1],tags,returned=True))
        self.assertIsNone(times.receipt(success[:2]+[(["D2"],5,1,None)]+success[2:],tags,returned=True))

    def test_alarm_precondition_and_recovery(self):
        source = [(i,((5.,1.),)*4,(10.,2.)) for i in range(4)]
        self.assertIsNone(times.calibrate(source[:3],4.75))
        gate = times.calibrate(source,4.75)
        self.assertFalse(times.update(False,(4,4,4,30),gate))
        self.assertTrue(times.update(False,(7,7,7,7),gate))
        self.assertTrue(times.update(True,None,gate))
        self.assertFalse(times.update(True,(4,5,4,4),gate))

    def test_sequence_charges_first_loss_and_no_lookahead(self):
        roles = (1,2,3)
        data = {(n,s,state):dict(total=100. if not state else 50.,next=float(s=="bad"))
                for n in roles for s in ("bad","ok") for state in (False,True)}
        def metrics(states):
            return [v["total"] for v in series.evolve(roles,states,data)]
        self.assertEqual(metrics(["bad","ok","ok"]),[100.,50.,100.])
        self.assertEqual(metrics(["bad","bad","bad"]),[100.,50.,50.])
        self.assertEqual(metrics(["ok","bad","bad"]),[100.,100.,50.])
        self.assertEqual(set(series.orders(roles)),set(permutations(roles)))
        self.assertRaises(ValueError,list,series.orders((1,2,2)))


class SupportedReadings(TestCase):
    def test_lost_reference_cannot_inflate_support(self):
        opt = {"min_rows":4,"resamples":8}
        pairs = {str(i):(Price(60,60),Price(55,55)) for i in range(3)}
        valid = frozenset(pairs)
        pairs["lost"] = gate.CENSOR
        self.assertIsNone(gate.paired_profile("domain",pairs,valid,opt))
        pairs["3"] = (Price(60,60),Price(55,55))
        p = gate.paired_profile("domain",pairs,valid|{"3"},opt).profile()
        self.assertEqual(p.source_count,4)
        self.assertEqual(p.clock_count,4)
        _,a,b = next(z for z in p.gains if z[0].endswith("/empirical"))
        self.assertAlmostEqual(a.lower-b.upper,4.)
        self.assertEqual(gate.CENSOR[0].lower-gate.CENSOR[1].upper,0.)

    def test_failure_breakpoint_at_cap(self):
        p = roles.breakpoint(52.,57.)
        self.assertAlmostEqual((1-p)*52+p*720,57)
        self.assertEqual(roles.breakpoint(70,50),0.)
        self.assertEqual(roles.breakpoint(720,720),0.)
        self.assertRaises(ValueError,roles.breakpoint,721,700)
