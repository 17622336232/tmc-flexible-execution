from unittest import TestCase

from scripts.flexed_v8_native_limits import limits
from scripts.flexed_v8_milestones import reached
from scripts.flexed_v8_read_windows import price


def decision(call,kind,at,accepted=(),remaining=()):
    return dict(call=call,kind=kind,at=at,accepted=list(accepted),remaining=list(remaining),
                image="img"+str(call),seconds=4.)


class Milestones(TestCase):
    def test_hiding_unreleased_tasks_preserves_the_conditional_floor(self):
        moves=[decision(1,"move","H"),decision(2,"record","S1",["S1"],["D1"]),
               decision(3,"move","S1",[],["D1"])]
        easy,hard=(limits(6,n,14,moves) for n in (8,12))
        self.assertEqual(hard["initial_floor"],14)
        self.assertEqual(hard["after_prefix_floor"],15)
        self.assertEqual(hard["first_unavoidable_after"],2)
        self.assertIsNone(hard["first_over_on_released"])
        self.assertEqual(hard["prefixes"][-1]["conditional_floor"],easy["prefixes"][-1]["conditional_floor"])
        self.assertEqual(easy["spent_on_these_moves_s"],4.)
        moves[-1]["accepted"]=["S2"]
        self.assertEqual(limits(6,12,14,moves)["spent_on_these_moves_s"],0.)

    def test_do_not_charge_move_and_fact_as_two_actions(self):
        moves=[decision(1,"move","H"),decision(2,"move","S1",["S1"],["D1"]),
               decision(3,"move","D1",["D1"]),decision(4,"submit","H")]
        q=limits(1,2,4,moves)
        self.assertEqual(q["record_or_observe"],0)
        self.assertIsNone(q["first_unavoidable_after"])
        self.assertIsNone(reached(["S1","D1"],{"S1":2.}))
        self.assertEqual(reached(["S1","D1"],{"S1":2.,"D1":5.}),5.)
        with self.assertRaises(ValueError):
            limits(1,2,3,moves)

    def test_grouped_wait_has_no_third_shutter_credit(self):
        s=dict(prepare=0.,departure=0.,first=4.,second=4.,between=0.,next_leg=0.,to_shutter=0.)
        p=dict(prepare=0.,between=0.,joint=5.,departure=0.,to_shutter=0.)
        b=dict(across=4.,onward=3.,shutter=1.)
        v=price(s,p,b)
        self.assertEqual((v["single_s"],v["pair_s"],v["gain_s"]),(8.,10.,-2.))
        self.assertIsNone(v["break_even_s"])
        self.assertEqual(v["pair_without_advance_s"],13.)
        self.assertGreater(price(s,p,b,common=6.)["gain_s"],0.)
        last=price(s,p,dict(b,onward=0.,shutter=0.))
        self.assertEqual((last["single_s"],last["pair_s"]),(8.,9.))
        with self.assertRaises(ValueError):
            price(s,p,dict(b,onward=0.))
        with self.assertRaises(ValueError):
            price(s,p,b,common=float("nan"))
