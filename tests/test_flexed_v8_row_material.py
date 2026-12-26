"""A pending photograph may bind one candidate pose, never its meaning."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import conditional_choice as chooser
from research.flexed_v8.mobile import Costs
from test_flexed_v8_paired import P,PENDING,SPEC,GOALS,OPT,SIDES,costs


class Entry(TestCase):
    def setUp(self):
        self.p=replace(P,follow=SIDES[::-1],batch=True,follow_implicit=True)
        self.f=replace(PENDING,at="S4")
        self.o=dict(OPT,row_material=True,staged_quotes=True,compute_ms=240)

    def offered(self,p=None,*,allowed=SIDES,where="S4",stored=(),facts=None,**opt):
        p=p or self.p
        truth=facts or {}
        routes=[p.route(truth,w,False) for w in p.active_bits(truth)]
        return chooser.candidates(p,p.next(truth),truth,routes,set(allowed),where,False,
                                  stored,dict(self.o,**opt))

    def test_consider_alternatives_only_with_permission_and_open_order(self):
        options=self.offered(allowed=("D2","D3","D4"))
        self.assertEqual([c.label for c in options],["P","P-D3","P-D2"])
        for options in (self.offered(disable_defer=True),self.offered(row_material=False),
                    self.offered(disable_material=True),self.offered(facts={"S1":False}),
                    self.offered(stored=("D1",)),self.offered(where="S1"),
                    *(self.offered(replace(self.p,**attr)) for attr in (
                        dict(advance=False),dict(follow_implicit=False),dict(delay=False),
                        dict(batch=False),dict(combine_follow=True),dict(collective=True)))):
            self.assertFalse(any(isinstance(c,chooser.SurveyVisit) for c in options))

    def test_an_early_visit_preserves_even_a_surprising_set_of_obligations(self):
        p=self.p
        for op in self.offered():
            alt=chooser.local_order(p,p.order,op,self.o)
            self.assertEqual(alt.follow[0],op.visits[0])
            for w in p.active_bits({}):
                a,b=p.route({},w,False),alt.route({},w,False)
                self.assertEqual(a[0],b[0])
                self.assertEqual(a[0],p.order)
                self.assertCountEqual(a[1:],b[1:])
                self.assertEqual((op.visits[0],) in b[1:],w["S"+op.visits[0][1:]])

    def decision(self,history,frame=None,allowed=SIDES,age=.1):
        return chooser.select(self.p,{},False,frame or self.f,SPEC,Costs(GOALS,costs(history)),
                              self.o,age,set(allowed))

    def test_reference_and_all_visits_get_separate_independent_proofs(self):
        def past(value):
            return [dict(block="o%d"%i,duration=10.,status="complete",outcome=4*[value],
                         n=4,field="blocked") for i in range(8)]
        a=self.decision(past(True))
        b=self.decision(past(False))
        self.assertNotEqual(a["selected"],b["selected"])
        self.assertEqual(a["alternatives"],b["alternatives"])
        self.assertEqual(set(a["checks"]),{"W","P","P-D3","P-D2","P-D1"})
        self.assertFalse("P-D1" in self.decision(past(True),allowed=("D2","D4"))["checks"])
        for r in (self.decision([]),self.decision(past(True),age=11.),
                self.decision(past(True),replace(self.f,seconds=6.)),
                self.decision(past(True),replace(self.f,pending=False))):
            self.assertEqual(r["selected"],"W")

    def test_score_does_not_depend_on_candidate_enumeration(self):
        h=[dict(block="z%d"%i,duration=9.,status="complete",outcome=[True,True,False,True],
                n=4,field="blocked") for i in range(8)]
        a=self.decision(h)
        original=chooser.candidates
        def flipped(*args):
            return tuple(reversed(original(*args)))
        with patch.object(chooser,"candidates",flipped):
            b=self.decision(h)
        self.assertEqual(a["scores"],b["scores"])
        self.assertEqual(a["selected"],b["selected"])
