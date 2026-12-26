"""A fast contingency must never authorize an expired or unscored motion."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import conditional_choice as choices
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.task_constraints import partial_plan
from test_flexed_v8_timing_protocol import make,proposal,clock,SITES,SIDES


class ScoreBudget(TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.rows=clock("box_count",[4,4,4,4,4,4],9)
        cfg,params,robot=make(Path(t.name),39,history=self.rows)
        self.policy=dict(params["policy"],staged_quotes=True)
        self.plan=partial_plan(robot,proposal(robot.inspection),cfg["instruction"])
        self.r=robot
        self.time=10.
        self.calls=[]
        self.frame=Window("S1",719.,239.,13,True)

    def choice(self,**opts):
        return choices.select(self.plan,{},False,self.frame,self.r.inspection,self.r.costs,
                         dict(self.policy,**opts),0.,SITES+SIDES,until=10.04)

    def drive(self,advanced,**opts):
        compare=choices.compare
        def service(ref,cand,*a,**kw):
            calendar=a[-1]
            self.calls.append((calendar.frame.at,cand.label))
            if calendar.stored:
                self.time+=advanced
            return compare(ref,cand,*a,**kw)
        with patch.object(choices,"perf_counter",lambda:self.time),patch.object(choices,"compare",service), \
                patch("research.flexed_v8.proof.perf_counter",lambda:self.time):
            return self.choice(**opts)

    def test_unlimited_scores_identical(self):
        old=self.drive(0.,staged_quotes=False)
        new=self.drive(0.)
        for k in ("selected","why","proof","checks","scores","target","alternatives"):
            self.assertEqual(new[k],old[k],k)
        self.assertEqual(new["selected"][0],"G")
        self.assertIn("P+G",new["alternatives"])

    def test_second_leg_loses_its_quote_without_expiring_earlier_proof(self):
        new=self.drive(.039)
        self.assertTrue(any(site!="S1" for site,_ in self.calls))
        self.assertTrue(new["selected"].startswith("G"))
        self.assertNotIn("+",new["selected"])
        self.assertTrue(new["proof"]["ok"])
        self.assertTrue(new["scores"][new["selected"]]["accepted"])
        self.assertLess(new["compute_s"],.04)
        self.assertEqual(new["after_local"]["selected"],"W")

    def test_never_execute_on_expired_proof(self):
        got=self.drive(.041)
        self.assertEqual((got["why"],got["selected"]),("calculation-limit","W"))

    def test_no_row_no_lookahead(self):
        rows=clock("box_count",[2,1,1,2],20.)
        rows[0]["duration"]=.01
        self.r.costs.prior["two_views"]=rows
        got=self.drive(.05)
        self.assertEqual(got["after_local"]["why"],"no-history-support")
        self.assertFalse(any(site!="S1" for site,_ in self.calls))
        self.assertNotIn("+",got["selected"])

    def test_credit_not_granted_with_infeasible_return(self):
        self.frame=replace(self.frame,motion=1.)
        self.assertEqual(self.drive(0.)["selected"],"W")
        self.assertFalse(self.calls)
