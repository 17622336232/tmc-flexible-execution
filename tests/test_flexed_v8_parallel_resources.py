from csv import DictReader
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase

from research.flexed_v8.panel_timing import first_resources,upper_photo_credit,direct_floor,direct_sample,photo_sample
from scripts.flexed_v8_live_slots import controls,study
from scripts.flexed_v8_parallel_quotes import MODES


def table(name):
    with Path("docs/FLEXED_V8_PARALLEL_"+name+".csv").open() as f:
        return list(DictReader(f))


def sample(values):
    return dict(duration=[5.,7.,4.,2.],write_s=[2.,1.,2.,1.],values=values,status="complete",
          scope="instrument",observations=[dict(scope="instrument") for _ in range(4)])


class Resources(TestCase):
    def test_g_is_not_implied_by_original_permission(self):
        cap=NS(parallel=True)
        x=NS(advance=True,collective=False,gated=True)
        schema=NS(precollect=True)
        for name,opt in MODES.items():
            self.assertEqual(first_resources(x,schema,cap,opt),
                          (name in ("full","forward"),name in ("full","local")))
        x.collective=True
        self.assertEqual(first_resources(x,schema,cap,MODES["local"]),(False,False))
        self.assertEqual(first_resources(x,schema,NS(parallel=False),{}),(False,False))
        x.advance=False
        self.assertEqual(first_resources(x,schema,cap,{}),(False,False))

    def test_every_legal_placement_including_unused_benefit(self):
        x=sample([0,0,1,4])
        for used in product((0.,2.,7.),repeat=4):
            for released in range(5):
                approach=(.5,0.,3.,1.)
                expected=max(sum(min(t-u,m) if b else e for b,t,u,m,e in
                       zip(mask,x["duration"],x["write_s"],used,approach))
                       for mask in product((False,True),repeat=4) if sum(mask)==released)
                self.assertAlmostEqual(upper_photo_credit(x,released,(used,approach)),expected)

    def test_unobserved_suffix_cannot_buy_photo_overlap(self):
        spec=controls(study(83))["inspection"]
        plan=NS(collective=False,gated=True,order=("S1","S2","S3","S4"))
        rec=sample([4,2,1,1])
        lim=(tuple([3.]*4),tuple([0.]*4))
        cfg=dict(service_bound=45.)
        old=photo_sample(rec,plan,spec,cfg,lim)
        new=direct_sample(old,plan,spec,cfg,lim)
        self.assertEqual(new["direct_prefix"],2)
        self.assertEqual(direct_floor(new),12.-6.)
        self.assertEqual(old["duration"],rec["duration"])
        self.assertNotIn("direct_cap",old)
        self.assertNotIn("backup_credit",rec)
        no=sample([4,3,4,2])
        self.assertIs(direct_sample(no,plan,spec,cfg),no)

    def test_fixed_policy_and_ex_post_minimum_differ(self):
        direct=(6.,-3.)
        sweep=(-3.,6.)
        deploy=min(sum(direct),sum(sweep))/2.
        impossible=sum(map(min,direct,sweep))/2.
        self.assertGreater(deploy,.25)
        self.assertLess(impossible,0.)

    def test_closed_protocol(self):
        old={(x["task"],x["option"]):x for x in table("BEFORE")}
        new={(x["task"],x["option"]):x for x in table("MATCHED")}
        self.assertEqual(len(new),28)
        for k,r in new.items():
            if r["option"] in ("full","forward"):
                self.assertEqual(old[k]["width"],r["width"])
                self.assertEqual(old[k]["estimated_gain"],r["estimated_gain"])
            if r["option"]=="stopped":
                self.assertEqual(r["estimated_gain"],r["estimated_s"])
                self.assertFalse(r["first"])
        for n in ("81","83","87"):
            self.assertEqual((old[n,"stopped"]["width"],new[n,"stopped"]["width"]),("1","4"))
        for r in table("EFFECTS"):
            self.assertFalse(float(r["other"]) or int(r["attempts"]))
            if r["mode"]=="stopped":
                self.assertFalse(float(r["first_p"]) or float(r["last_p"]))
        self.assertTrue(any(float(v["saving"])<0 for v in table("EFFECTS")))
