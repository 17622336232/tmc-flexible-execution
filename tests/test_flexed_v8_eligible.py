from csv import DictReader
from pathlib import Path
from random import Random
from types import SimpleNamespace as NS
from unittest import TestCase
from research.flexed_v8.mobile import Costs
from research.flexed_v8.release_count import (fit_competing,competing,represented,
                                                prepare_policy,estimate)
from scripts.flexed_v8_eligible import calendar


def table(name):
    with Path("docs/FLEXED_V8_ELIGIBLE_"+name+".csv").open() as f:
        return list(DictReader(f))


def samples():
    return [(i,tuple(j==i%4 for j in range(4))) for i in range(6)]


class Eligible(TestCase):
    def test_seen_before_current_reply(self):
        self.assertFalse(competing((True,None)))
        self.assertFalse(competing((False,False)))
        self.assertTrue(competing((False,True)))
        data=samples()
        model,counts=fit_competing(data)
        self.assertEqual(counts["active"],5)
        self.assertEqual(model.method,"total")
        self.assertTrue(represented(model,(False,True,False)))
        self.assertTrue(represented(model,(False,False,False)))
        self.assertFalse(represented(model,(True,True,False)))
        self.assertGreater(model.probability((False,True,False)),0.)
        self.assertIsNone(fit_competing(data[:-1])[0])
        with self.assertRaises(ValueError):
            fit_competing(data+[data[1]])
        with self.assertRaises(ValueError):
            represented(model,(False,False,False,False))

    def test_retrain_never_keeps_unmatched_facts(self):
        prior=dict(last_reading="stale",bad_clocks=[None])
        opt={"compute_ms":40,"margin":.25}
        sites=("S1","S2","S3","S4")
        costs,options,report=prepare_policy(NS(),sites,samples(),prior,opt)
        self.assertEqual(prior["last_reading"],"stale")
        self.assertEqual(len(opt),2)
        self.assertEqual(costs["bad_clocks"],prior["bad_clocks"])
        self.assertTrue(options["require_count_witness"] and options["last_reading"])
        self.assertEqual(options["margin"],.25)
        reset,options,_=prepare_policy(NS(),sites,(),costs,options)
        self.assertNotIn("last_reading",reset)
        self.assertFalse(options["last_reading"])
        for spec in (NS(collective=True),NS(single_target=True)):
            with self.assertRaises(ValueError):
                prepare_policy(spec,sites,samples(),prior,opt)

    def test_witness_support_is_compatible_not_exact_location(self):
        for total in range(5):
            panel=tuple(i<total for i in range(4))
            m=estimate([panel]*8,"total")
            for n in (0,1,2,3):
                for r in range(n+1):
                    seen=(True,)*r+(False,)*(n-r)
                    self.assertEqual(represented(m,seen),r<=total<=r+4-n)

    def test_cost_cache_retains_original_order_of_ties(self):
        costs=Costs({},dict(legs=[],photos=[],rolling_neighbors=True))
        rng=Random(198)
        for home in (False,True):
            rows=costs.home if home else costs.legs
            for x in range(80):
                rows.append((rng.choice([1.,2.,3.,3.1,4.]),float(x)))
                for query in (1.,1.5,2.5,3.1,3.2,3.5):
                    reference=sorted(rows,key=lambda k:abs(query-k[0]))[:3]
                    self.assertEqual(list(costs.nearest_measured(home,query)),reference)
        costs.legs=[(3.,2.),(5.,1.)]
        self.assertEqual(list(costs.nearest_measured(False,3.5)),costs.legs)

    def test_paired_development_grid(self):
        self.assertEqual(calendar("S4",1),calendar("D4",1))
        self.assertNotEqual(calendar("S3",0),calendar("S3",1))
        p=table("PAIR")
        self.assertEqual(len(p),128)
        self.assertEqual(sum(x["revision"]=="True" for x in p),16)
        self.assertEqual(sum(int(x["original_timeout"]) for x in p),1)
        self.assertEqual(sum(int(x["optimized_timeout"]) for x in p),0)
        self.assertEqual(sum(x["same_after_gate"]=="False" for x in p),2)
        self.assertTrue(all(x["same_after_reduction"]=="True" or x["original_timeout"]=="1" for x in p))
        self.assertTrue(all(x["equal"]=="True" for x in table("CALC")))
        self.assertEqual(len(table("CALC")),152)
