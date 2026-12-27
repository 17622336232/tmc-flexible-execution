from csv import DictReader
from unittest import TestCase
from itertools import product

from research.flexed_v8.capacity_cost import RowClock,Service
from scripts.flexed_v8_late_branch import S,end,side,compatible


def toy(stalled=False):
    names=("H",*S,"D3","D4")
    legs={(a,b):2. for a,b in product(names,names) if a!=b}
    costs={"S":3.,"D":5.}
    timing={(k,1):Service(v,v if stalled else 1.) for k,v in costs.items()}
    timing["S",4]=Service(6.,6. if stalled else 1.)
    return RowClock(legs,frozenset(legs),dict.fromkeys(names,.5),timing,0.,.04)


class TestLate(TestCase):
    def test_group_cannot_spend_a_future_release(self):
        with self.assertRaises(ValueError):
            end(toy(),False,"G",False)
        for last in (False,True):
            g=end(toy(),True,"G",last)
            w=end(toy(),False,"P",last)
            self.assertEqual(g.sequence[:4],[(k,) for k in S])
            self.assertEqual(g.sequence[4],("D3",))
            self.assertEqual(w.sequence[0],S)
            self.assertEqual(w.sequence[1],("D4" if last else "D3",))
            self.assertEqual(g.calls-w.calls,3)
            self.assertEqual(g.at,"H")
            self.assertEqual(w.at,"H")

    def test_no_overlap_when_signal_is_late(self):
        for first,need in product(("S4","D4"),(True,False)):
            self.assertEqual(side(toy(True),first,False,need),side(toy(True),first,True,need))
            self.assertLess(side(toy(),first,True,True),side(toy(),first,False,True))
            self.assertEqual(len({end(toy(True),True,k,need).now for k in "WPG"}),1)

    def test_missing_evidence_is_not_a_negative(self):
        observed=[dict(S1=False,S2=False,S3=False,S4=True),dict(S1=True),dict(S1=False,D4=False)]
        self.assertEqual(compatible(observed),[(1,1,0),(1,1,1),(2,1,0),(2,1,1),(2,2,0),(2,2,1)])
        with self.assertRaises(ValueError):
            compatible([{"S1":False}])

    def test_all_tasks_have_one_vote(self):
        def data(t):
            with open("docs/FLEXED_V8_LATE_"+t+".csv") as f:
                return list(DictReader(f))
        for summary in data("BOUNDS"):
            rows=[r for r in data("BRANCH") if r["profile"]==summary["profile"]]
            self.assertEqual(len(rows),7)
            self.assertTrue(all(r["weight"]=="0.0" for r in rows if r["family"] in ("collective","named")))
            for k in ("weight","vs_P","vs_group_P","perfect_vs_P"):
                self.assertAlmostEqual(sum(float(v[k]) for v in rows)/7.,float(summary[k]),5)
            self.assertLessEqual(float(summary["vs_P"]),float(summary["perfect_vs_P"]))
        for r in data("SIDE"):
            self.assertLess(float(r["range_low"]),0.)
            self.assertGreater(float(r["range_high"]),0.)
