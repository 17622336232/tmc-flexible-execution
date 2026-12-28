from copy import deepcopy
from csv import DictReader
from pathlib import Path
from unittest import TestCase

from scripts.flexed_v8_compare_checks import check
from scripts.flexed_v8_chronology import before


def condition(mask):
    return dict(cut=80,task=3,variant="examined",phase="normal",mask=mask,fixture="",
                actual_requests=0,complete=True,reviewed=True,elapsed=57.,travel=39.,
                observed=[["s"]],legs=["H"],calls=2,transferred=True,timely=0,
                used=0,P=0,G=0,width=1,decisions_live=[
                    dict(stage="pending",step=2,group=["s"],seen=[],selected="W",proven=True,at="s")])


class Verified(TestCase):
    def test_earlier_row_cannot_contain_later_layout(self):
        self.assertRaises(ValueError,before,80,[dict(block="past-082")])

    def test_initial_decision_must_be_checked(self):
        a,b=condition("0"),condition("1")
        self.assertEqual(check([a,b],1)[0]["rows"],2)
        b["decisions_live"][0]["selected"]="G"
        self.assertRaises(ValueError,check,[a,b],1)
        self.assertRaises(ValueError,check,[],0)
        self.assertRaises(ValueError,check,[a],2)
        self.assertRaises(ValueError,check,[a,deepcopy(a)],1)

    def test_cannot_use_a_later_view_or_fabricate_adoption(self):
        a=condition("0")
        a["decisions_live"][0]["seen"]=["s"]
        self.assertRaises(ValueError,check,[a],1)
        self.assertRaises(ValueError,check,[dict(condition("0"),used=1)],1)

    def test_three_panels_are_nonempty(self):
        with Path("docs/FLEXED_V8_SAME_PLAN_VALIDATION.csv").open() as f:
            x=list(DictReader(f))
        self.assertEqual(len(x),195)
        self.assertEqual(sum(int(r["rows"]) for r in x),2830)
        self.assertTrue(all(int(r["supported"])==1 for r in x))
