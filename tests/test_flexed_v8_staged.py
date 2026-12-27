"""Packet capacity, full history support and non-anticipative scheduling."""
from csv import DictReader
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest import TestCase,skipUnless
from math import fsum
from itertools import product

from research.flexed_v8.staged import Staged,apply,routes,reserve
from research.flexed_v8.capacity_cost import (Job,choices,Edit,evaluate,RowClock,Service)
from research.flexed_v8.stage_pricing import stage_price,Panel
from research.flexed_v8.stage_enum import enumerate_actions
from research.flexed_v8.release_count import fit,estimate
from research.flexed_v8.paired_choice import Window
from scripts.flexed_v8_capacity_bounds import SIX,goals,services
from scripts.flexed_v8_field_protocol import study,controls


def program(width=4,cut=4):
    return Staged(SIX,tuple("D"+s[1:] for s in reversed(SIX)),False,False,True,True,True,False,(),"fresh",
                  gated=True,follow_implicit=True,width_implicit=True,cut=cut,width=width)


def prices():
    names=(*SIX,*program().follow,"H")
    legs={(a,b):3.+.2*abs(i-j) for i,a in enumerate(names) for j,b in enumerate(names) if a!=b}
    return tuple(RowClock(legs,frozenset(legs),{k:.27 for k in names},services(t))
                 for t in ("short","ordinary","long","group-tail","no-window"))


def training():
    return tuple((v,tuple(i in (v%6,(v+3)%6) for i in range(6))) for v in range(12))


class StagedTests(TestCase):
    def test_forecast_remains_an_estimate_for_all_conditional_tails(self):
        h=training()
        forecast,l=fit(h)
        self.assertEqual(forecast.method,"total")
        self.assertLess(l["total"],l["positive"])
        self.assertGreater(forecast.probability((False,)*3),.5)
        self.assertLess(forecast.probability((False,True,True)),.1)
        for count in range(6):
            for observed in product((False,True),repeat=count):
                entries=list(forecast.tails(observed))
                self.assertEqual(len(entries),2**(6-count))
                self.assertAlmostEqual(fsum(p for suffix,p in entries),1.)
                self.assertTrue(all(p>0 for suffix,p in entries))
        self.assertIsNone(fit(h[:4])[0])
        with self.assertRaises(ValueError):
            fit(h+h)
        with self.assertRaises(ValueError):
            estimate([(0,1)],"total")

    def test_filter_with_no_location_signal_does_not_invent_a_conclusive_answer(self):
        uniform=tuple((i,r) for i,r in enumerate(product((False,True),repeat=4)))
        model,data=fit(uniform)
        self.assertGreater(model.probability((False,True)),0.)
        self.assertLess(model.probability((False,True)),1.)
        self.assertAlmostEqual(sum(model.totals),1.)
        self.assertEqual(set(data),{"position","pooled","total","positive"})

    def test_mixture_needs_confirmed_authorization_and_preserves_all_suffixes(self):
        p=program()
        prefix=dict(zip(p.head,(False,True,False,True)))
        job=Job(SIX,4,4,True)
        options=list(choices(job,prefix,"S5",prices()[0].stops))
        self.assertEqual({v.kind for v in options},{"P","G","W","combine","separate"})
        for edit in options:
            if edit.target:
                continue
            path=apply(p,edit,prefix,"S5",True)
            for sequence in routes(path,prefix):
                self.assertTrue(all(len(g)<=4 for g in sequence))
                self.assertTrue({"S5","S6","D2","D4"}<=set(k for g in sequence for k in g))
                self.assertTrue(all(k in p.order or prefix.get("S"+k[1:]) for k in sequence[0]))
        with self.assertRaises(ValueError):
            apply(p,Edit("combine",("D6",)),prefix,"S5",True)
        with self.assertRaises(ValueError):
            replace(p,bundle=("D4","S5"))
        with self.assertRaises(ValueError):
            program(3,4)
        with self.assertRaises(ValueError):
            p.next({"S1":True})

    def test_leave_unseen_extrema_in_the_feasible_set_and_never_infer_a_release(self):
        p=replace(program(),collective=True)
        self.assertEqual(len(routes(p,{})),63)
        prefix=dict.fromkeys(p.head,False)
        self.assertEqual(p.next(prefix),p.tail)
        self.assertEqual(list(choices(Job(SIX,4,4,False,True),prefix,"S5",())),[Edit("W")])
        self.assertTrue(any("D1" in a for seq in routes(p,prefix) for a in seq))
        with self.assertRaises(ValueError):
            replace(p,ahead=("D3",))

    def test_joint_reserve_never_discards_low_likelihood_world(self):
        opt=controls(study(82))["policy"]
        p=program()
        frame=Window("S1",708.,235.,13)
        full=routes(p,{})
        self.assertEqual(len(full),64)
        safe=reserve(full,frame,goals("campus"),opt)
        self.assertTrue(safe["ok"])
        for k in ("seconds","sends","motion"):
            short=replace(frame,**{k:safe[k]-1})
            self.assertFalse(reserve(full,short,goals("campus"),opt)["ok"])

    def test_independent_enumerator_agrees_at_each_information_set(self):
        calendars=prices()
        q,_=fit(training())
        panel=Panel(controls(study(85))["timing_scope"],SIX,4,4,calendars,q)
        p=program()
        for prefix in product((False,True),repeat=4):
            state=dict(zip(p.head,prefix))
            targets={"W":"","P":"D6"}
            if any(prefix):
                targets["G"]=next(k for k in p.follow if state.get("S"+k[1:]))
            for age in (0.,3.,7.,80.):
                args=panel,p,state,p.tail,targets,age,"S6",perf_counter()+1.
                a,_=stage_price(*args)
                b,_=enumerate_actions(*args)
                self.assertEqual(set(a),set(b))
                for key in a:
                    self.assertAlmostEqual(a[key],b[key])
                if age==80.:
                    self.assertFalse(a)

    def test_incomplete_or_unlicensed_exposure_is_not_a_choice(self):
        plan=Job(SIX,4,4,False)
        partial=dict.fromkeys(plan.head,False)
        for profile in prices():
            with self.assertRaises(ValueError):
                evaluate(plan,profile,partial,Edit("P",target="D6"),dict.fromkeys(plan.tail,True))
            with self.assertRaises(ValueError):
                evaluate(plan,profile,partial,Edit("W"),{"S5":False})
        with self.assertRaises(ValueError):
            Service(4.,4.1)

    def test_stored_summary_includes_shifted_and_neutral_comparisons(self):
        with open("docs/FLEXED_V8_SIX_COUNTS.csv") as f:
            rows={v["positive"]:v for v in DictReader(f) if v["early"]=="True"}
        self.assertGreater(float(rows["2"]["gain_p"]),0.)
        self.assertLess(float(rows["all"]["gain_p"]),0.)
        self.assertEqual(sum(int(v["cells"]) for k,v in rows.items() if k!="all"),64)

    @skipUnless(Path("outputs/flexed-v8/row-cross85/flexed/digests.json").exists(),"Archived proposals")
    def test_same_prefix_keeps_the_same_physical_decision(self):
        from scripts.flexed_v8_stage_missions import run
        def trial(mask):
            return run("equipment",True,False,4,4,"experience",mask,"ordinary")
        branches=[trial("0011"+bits) for bits in ("00","01","10","11")]
        self.assertTrue(all(b["complete"] for b in branches))
        self.assertTrue(all(b["policy"][:2]==branches[0]["policy"][:2] for b in branches))
        self.assertEqual(branches[0]["policy"][1][4],"D4")
        self.assertEqual(trial("110000")["policy"][1][2],"W")
        self.assertEqual(trial("000001")["used"],1)
