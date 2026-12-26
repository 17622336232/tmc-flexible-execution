"""Reduction preserves all branches, rare faults and deployment thresholds."""
from random import Random
from types import SimpleNamespace as NS
from unittest import TestCase

from research.flexed_v8.conditional_choice import price_cell
from research.flexed_v8.paired_cells import dominated,weighted
from research.flexed_v8.experience import Sample,windows
from research.flexed_v8.recent_pace import receipt
from scripts.flexed_v8_width_support import spend
from test_flexed_v8_prefix_history import row


class Price(TestCase):
    def test_no_omission_at_a_deadline_or_near_a_numeric_tie(self):
        a=(0.,80.,3.,60.,2.,.4,1.)
        b=(0.,80.,3.,65.,2.,.4,1.)
        self.assertEqual(dominated((a,b),720.,40.,48.),(b,))
        self.assertEqual(dominated((a,b),160.,40.,48.),(a,b))
        c=(0.,80.,3.,65.00000001,2.,.4,1.)
        self.assertEqual(dominated((b,c),720.,40.,48.),(b,c))
        for j in (0,2,4,5,6):
            d=tuple(v if i!=j else v+.01 for i,v in enumerate(b))
            self.assertEqual(dominated((a,d),720.,40.,48.),(a,d))

    def test_randomized_full_price_equivalence(self):
        rng=Random(13015)
        for i in range(150):
            terms=tuple((0.,rng.random()*100.,4.,rng.random()*100.,4.,
                         rng.choice((0.,.6,1.)),rng.choice((3.,4.))) for _ in range(12))
            for deadline in (62.,720.):
                frame=NS(seconds=deadline,repair_available=True)
                short=dominated(terms,deadline,48.,48.)
                for t in (.0001,4.,7.,48.):
                    for state in ("complete","unresolved","censored"):
                        item=Sample("i","a",t,(),state)
                        self.assertEqual(price_cell(terms,item,t,frame,48.),price_cell(short,item,t,frame,48.))

    def test_layout_resampling_sums_preserve_the_order(self):
        rng=Random(129)
        items=[Sample(str(i),str(i//6),rng.random()*12,(),weight=rng.random()) for i in range(400)]
        scores={r.key:(rng.uniform(-100.,100.),rng.uniform(-1.,1.)) for r in items}
        bank=windows(items,n=16)
        g,r=weighted(bank,scores)
        for s,v in enumerate((g,r)):
            for name,rows in bank.items():
                self.assertEqual(v[name],sum(x.weight*scores[x.key][s] for x in rows)/sum(x.weight for x in rows))

    def test_observable_time_is_return_not_later_arrival(self):
        signal=NS(sent_at=10.,written_at=11.)
        def receive(clock,ack=(4,True)):
            return receipt(signal,clock,20.,4,ack)
        self.assertEqual(receive((4,10.,15.)),4.)
        for clock in (None,(3,10.,15.),(4,10.,21.),(4,9.,15.),(4,10.,11.),(4,10.,10.8)):
            self.assertIsNone(receive(clock))
        self.assertIsNone(receive((4,10.,15.),(4,False)))

    def test_break_even_keeps_unresolved_mass_and_incomplete_reference(self):
        good=row(1,t=5.)
        bad=row(2,t=5.)
        for r in (good,bad):
            r["together"]=[dict(scope="instrument",observations=[{"scope":"instrument"}],
                      duration=[6.],status="complete" if r is good else "unresolved")]
        bad["each"][0]["status"]="unresolved"
        both=spend([good,bad],4.)
        self.assertEqual((both["layouts"],both["raw_s"],both["unresolved"]),(2,1.,.5))
        self.assertAlmostEqual(both["break_even_s"],1.42)
        good['disagreement']=True
        self.assertRaises(ValueError,spend,[good],3.)
