from csv import DictReader
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest import TestCase

from scripts.flexed_v8_prefix_evidence import Cut,ORDER,key
from scripts.flexed_v8_supported_cost import counterpart,risk
from test_flexed_v8_prefix_cost import each


def together(values):
    return dict(scope="instrument",observations=[dict(scope="instrument",status="complete",
                outcome=list(values))],duration=[8.5],write_s=[1.],values=list(values),status="complete")


class UnobservedGroups(TestCase):
    def setUp(self):
        self.p=Bag(order=ORDER,gated=True)
        self.s=Bag(matches=bool,first="event",valid=lambda k,v:type(v) is bool,
                   released=lambda sites,d:{k for k,v in d.items() if v})
        self.opt=dict(service_bound=48.)
        self.x=each([False],missing="unresolved")
        self.row=dict(block="a",field="event",disagreement=False,
                   each=[each([False]*4),self.x],together=[])
        self.cut=Cut(2,True,"matched")
        self.cuts={key("event","a",self.x):self.cut}

    def exposure(self,*additional):
        return risk([self.row,*additional],"event",self.p,self.s,self.opt,self.cuts)

    def test_identical_complete_singles_are_not_a_group(self):
        self.assertEqual(self.exposure()["upper"],.5)
        self.assertEqual(self.exposure()["flags"],{"no-same-layout-group":1})
        self.row["together"]=[together([False]*4)]
        self.assertEqual(self.exposure()["upper"],0.)
        self.assertEqual(self.exposure()["flags"],{"measured-empty-tail":1})
        # Reordering the arguments cannot turn a lost observation into a success.
        self.assertEqual(self.x["values"],[])

    def test_measured_empty_tail_does_not_cover_a_different_outcome(self):
        self.row["together"]=[together([False]*4)]
        alternative=dict(block="b",field="event",each=[each([True]*4)],
                         together=[together([True]*4)],disagreement=False)
        result=self.exposure(alternative)
        self.assertEqual(result["unidentified"],0.)
        self.assertEqual(result["opposite_tail"],.125)
        self.assertEqual(result["upper"],.125)
        self.row["together"]=alternative["together"]
        self.assertEqual(self.exposure()["flags"],{"nonempty-tail":1})

    def test_conflict_changed_prefix_and_failure_restore_risk(self):
        self.row["together"]=[together([False]*4)]
        self.row["disagreement"]=True
        self.assertEqual(self.exposure()["upper"],.5)
        self.row["disagreement"]=False
        self.row["together"][0]["status"]="timeout"
        self.assertEqual(self.exposure()["upper"],.5)
        self.cuts.clear()
        self.assertEqual(self.exposure()["flags"],{"changed-prefix":1})

    def test_guard_does_not_repurpose_unobserved_programs(self):
        with Path("docs/FLEXED_V8_PREFIX_REVIEW_LIMITS.csv").open() as f:
            rows=list(DictReader(f))
        probe=[x for x in rows if int(x["task"])==82]
        self.assertEqual(sum(int(x["cases"]) for x in probe),160)
        self.assertTrue(all(x["width"]=="1" and float(x["unidentified"])>0 for x in probe))
        self.assertEqual(sum(int(x["cases"]) for x in rows),174)
        self.assertEqual([x["excluding_own"] for x in rows if x["opening"]=="82"],["3"])
