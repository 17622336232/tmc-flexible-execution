"""Decision equivalence keys must not contain a future outcome."""
from csv import DictReader
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from scripts.flexed_v8_branch_trials import deploy,apply
from scripts.flexed_v8_branch_omit import signature
from scripts.flexed_v8_custody_prior import receipt_pattern


def read(name):
    with Path("docs/FLEXED_V8_BRANCH_"+name+".csv").open() as f:
        return list(DictReader(f))


class Branch(TestCase):
    def test_minimum_and_history_are_immutable(self):
        rows=[(str(i),tuple(j==i%4 for j in range(4))) for i in range(6)]
        cfg=({},dict(prior_failed=3),{"work":"unchanged"},None),[],{},{}
        item=apply(cfg,deploy("test",rows))
        self.assertEqual(cfg[0][1],{"prior_failed":3})
        self.assertEqual(item[0][1]["prior_failed"],3)
        self.assertEqual(item[0][2],cfg[0][2])
        self.assertEqual(len(item[0][1]["last_reading"].forecast.counts),6)
        self.assertIsNone(deploy("test",rows[:5],"1"))
        self.assertEqual(signature(apply(cfg,None),()),("off",None))
        self.assertNotEqual(signature(item,(True,False,False)),signature(item,(False,False,False)))
        with self.assertRaises(ValueError):
            deploy("test",rows,"unobserved")

    def test_observed_only(self):
        sensor=NS(name=lambda k:"reading",single_target=False)
        self.assertEqual(receipt_pattern(sensor,[False,True]),(True,False))
        with self.assertRaises(ValueError):
            receipt_pattern(sensor,[False,None])

    def test_development_census(self):
        a=read("FIRST")
        self.assertEqual({u["task"] for u in a if u["eligible"]=="True"},{"82","83","85"})
        self.assertEqual(sum(x["same"]=="True" for x in read("MATCH")),200)
        self.assertEqual(len(read("OMIT")),42)
        pairs=read("PAIRS")
        self.assertEqual((len(pairs),sum(x["flight"]=="True" for x in pairs)),(180,22))
        self.assertTrue(all(x["complete"]=="True" and x["query"]=="False" for x in pairs))
        rows=[x for x in read("COSTS") if (x["task"],x["clock"],x["weight"])==("all","all","design")]
        self.assertEqual(len(rows),7)
        self.assertTrue(all(x["cells"]==x["completed"]=="490" for x in rows))
        updated=next(x for x in rows if x["method"]=="on")
        self.assertLess(float(updated["vs_tree"]),0.)
        self.assertGreater(float(updated["vs_script"]),0.)
