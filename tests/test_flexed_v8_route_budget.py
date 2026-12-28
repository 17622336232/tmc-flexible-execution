"""Small synthetic counterexamples. No model, files, history or vehicle."""
from types import SimpleNamespace
from unittest import TestCase

from research.flexed_v8.requirements import Goal
from scripts.flexed_v8_obligation_loop import Flow, Card
from scripts.flexed_v8_route_budget import INDEX, compile_limits, prepare, routes


def uniform():
    return SimpleNamespace(moves={(a,b):1. for a in INDEX for b in INDEX if a!=b},
                           photos={a:.1 for a in INDEX})


def condition(mode="released"):
    goal = Goal.parse(dict(target=None, fields=["blocked","extinguisher_present"],
                          tests=[["blocked","=",False],["extinguisher_present","=",True]],
                          rank=None, orders={}),"Find clear stations with an extinguisher.")
    return Card(goal,"extinguisher_present",mode)


class Budget(TestCase):
    def test_short_first_leg_does_not_justify_all_later_stops(self):
        # First visit and immediate return cost two. The full condition may
        # require all four extra visits, one retry and a return home.
        card, graph = condition(), uniform()
        proof = compile_limits(card,"batch",graph)
        self.assertEqual((proof.motion,proof.paths,proof.asks),(9.,16,7))
        self.assertFalse(proof.prove(motion=2).admitted)
        self.assertFalse(proof.prove(requests=6).admitted)
        self.assertFalse(proof.prove(horizon=proof.seconds-.001).admitted)
        self.assertTrue(proof.prove(motion=9,requests=7,horizon=proof.seconds).admitted)

    def test_an_early_stop_can_cost_more_than_finishing(self):
        graph = uniform()
        graph.moves["S3","H"] = 17.
        budget = compile_limits(condition("shared"),"batch",graph)
        self.assertEqual((budget.full,budget.motion),(5.,20.))
        self.assertFalse(budget.prove(motion=19.).admitted)

    def test_budget_does_not_grant_observation_rights(self):
        card = condition()
        self.assertRaises(ValueError,prepare,card,"P",uniform(),Flow())
        self.assertRaises(ValueError,prepare,card,"reverse",uniform(),Flow())
        self.assertRaises(ValueError,prepare,card,"batch",uniform(),Flow(True,4))
        for path,_ in routes(card,"batch",Flow()):
            self.assertEqual([s for s,_ in path[:4]],["S1","S2","S3","S4"])

    def test_missing_motion_time_stays_unknown(self):
        graph = uniform()
        del graph.moves["S4","D4"]
        self.assertRaises(ValueError,compile_limits,condition(),"batch",graph)
