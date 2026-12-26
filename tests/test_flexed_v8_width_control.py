"""Controls are neither real model replies nor a license to change a task."""
from itertools import product
from unittest import TestCase

from scripts.flexed_v8_width_control import ARMS,GROUPS,SOURCES,PHASES,masks,proposal,summary,study
from scripts.flexed_v8_width_distribution import scenarios,weight,public
from scripts.flexed_v8_terminal_summary import terminal


def fixtures():
    for n,s in zip(GROUPS,SOURCES):
        for bits,p,a in product(masks(s),PHASES,ARMS):
            yield dict(group=n,mask="".join(str(int(x)) for x in bits),phase=p,arm=a,
                       elapsed=5.,travel=2.,wait=3.,best_first_s=5.,calls=2,
                       complete=True,first_width=1,missing_steps=0,sparse_steps=0)


class Width(TestCase):
    def test_no_implicit_instruction_or_change_to_target(self):
        offer=dict(action=dict(type="move",goal="S1"),work=dict(coverage="one",finish="H"))
        self.assertEqual(proposal(study(84),offer,"explicit-together"),offer)
        self.assertEqual(proposal(study(81),offer,"frozen-flexed"),offer)
        for arm,v in (("explicit-each","each"),("explicit-together","together")):
            changed=proposal(study(85),offer,arm)
            self.assertEqual(changed["work"].pop("on_read"),v)
            self.assertEqual(changed,offer)
        self.assertNotIn("on_read",offer["work"])

    def test_timing_checks_and_unsupported_replans(self):
        rows=list(fixtures())
        self.assertEqual(len(rows),3430)
        self.assertEqual(next(summary(rows))["common"],490)
        for new in (rows[1:],rows+[rows[0]],[dict(rows[0],elapsed=float("nan"))]+rows[1:],
                    [dict(rows[0],calls=15)]+rows[1:]):
            with self.assertRaises(ValueError):
                next(summary(new))
        r=rows[0]
        rows[0]=dict(r,complete=False)
        self.assertEqual(next(summary(rows))["common"],489)
        with self.assertRaises(ValueError):
            next(scenarios([r["arm"]],{(r["group"],r["mask"],p,r["arm"]):rows[0] for p in PHASES},
                           {r["group"]:[r["mask"]]},"probe",r["group"]))

    def test_unknown_never_counts_as_zero_or_a_second_observation(self):
        rows=[(n,n,"1000",[]) for n in GROUPS]+[(90,81,None,[(None,"incomplete")])]
        self.assertEqual(len(weight(rows,(*GROUPS,90))[81]),1)
        self.assertEqual(list(public(rows))[-1]["required_other_views"],"")
        for bad in (rows[:7],rows+[rows[0]],rows[:-1]+[(90,81,"01?0",[])]):
            with self.assertRaises(ValueError):
                weight(bad,(*GROUPS,90))

    def test_layout_count_does_not_reweight_families(self):
        weights={n:["1000"] for n in GROUPS}
        weights[81]=["1010"]*25
        book={(n,w[0],p,"arm"):dict(complete=True,mask=w[0],elapsed=7. if n==81 else 0.,
                                   wait=0.,calls=1,best_first_s=0.) for n,w in weights.items() for p in PHASES}
        v=next(scenarios(["arm"],book,weights,"test"))
        self.assertAlmostEqual(v["many_probability"],1/7,6)
        self.assertEqual(v["seconds"],1.)

    def test_terminal_requires_all_four_primaries_and_each_due_label(self):
        base=dict(issued=4,admitted=4,initial=1,accepted=0,ready=0,checked=0,repriced=0,
                  price=0,cpu_ms=1.,elapsed_s=10.,wait_s=1.,motion_s=2.,expired=0,calls=5,launches="")
        rows=[]
        for i,s,p,a in product(range(16),(1.,4.5,9.25,14.),range(1,5),("previous","release-only","joint")):
            bits=format(i,"04b")
            count=bits.count("1")+4
            rows.append(dict(base,mask=bits,service_s=s,panel=p,arm=a,issued=count,admitted=count))
        self.assertEqual([q["supported"] for q in terminal(rows)],[256]*3)
        for wrong in (rows[:-1],rows+[rows[0]],rows[:-1]+[dict(rows[-1],admitted=4)]):
            with self.assertRaises(ValueError):
                list(terminal(wrong))
