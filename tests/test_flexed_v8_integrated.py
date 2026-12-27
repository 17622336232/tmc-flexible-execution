"""Single-switch intervention and the unified, fail-closed method installer."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.conditional_choice import Prefix,candidates
from research.flexed_v8.development import bind,REMOVAL,COMMON
from research.flexed_v8.paired_choice import Plan
from research.flexed_v8.pending_controls import permitted
from research.flexed_v8.receipt_swap import order_released
from scripts.flexed_v8_factor_report import corrected,changed


class Installer(TestCase):
    def setUp(self):
        self.task="Check all released plates."
        scope=SimpleNamespace(instruction_hash=sha256(self.task.encode()).hexdigest(),camera="one")
        self.options=dict(material_schedule=True,program_calendar=True,typed_guards=True,
                 require_write=True,strict_search_history=True,guarded_departure=True,
                 min_rows=4,compute_ms=40)
        self.settings=dict(timing_scope=scope,inspection="one",policy=self.options)
        self.prior=dict(first_streams=dict(order=("S1",),network={}))
        self.p=Plan(("S1","S2"),("D1","D2"),False,False,True,True,True,False,(),"epoch")

    def install(self,method="flexed",**kw):
        return bind(self.task,self.settings,self.prior,method=method,**kw)

    def test_reference_untouched_shared_receivers(self):
        self.assertIs(self.install("original").settings,self.settings)
        before=deepcopy(self.settings)
        for name in ("srdrone","typefly"):
            q=self.install(name)
            self.assertEqual(q.method,name)
            self.assertEqual(q.settings["policy"],dict(self.options,**COMMON))
            self.assertIs(q.history,self.prior)
        self.assertEqual(before,self.settings)

    def test_scope_before_costs(self):
        with self.assertRaises(ValueError):
            bind(self.task+" again",self.settings,self.prior,method="srdrone")
        with self.assertRaises(ValueError):
            self.install(capabilities={"allow_extra_reads":True})
        with self.assertRaises(ValueError):
            self.install("unknown")
        for field,value in (("min_rows",3),("compute_ms",41),("split_survey",True),
                       ("require_write",False),("width_preference","group")):
            with patch.dict(self.options,{field:value}),self.assertRaises(ValueError):
                self.install()
        self.assertIs(self.install("original").history,self.prior)
        with patch.dict(self.prior,{},clear=True),self.assertRaises(ValueError):
            self.install()

    def test_keep_original_information_with_every_arm(self):
        def same(camera,order,observations,history,options):
            self.assertEqual((camera,order),("one",("S1",)))
            return history,dict(options),{}
        with patch("research.flexed_v8.development.prepare_policy",same):
            for name,flags in REMOVAL.items():
                v=self.install(name)
                self.assertEqual(v.method,"flexed")
                self.assertEqual(v.settings["timing_scope"],self.settings["timing_scope"])
                self.assertTrue(v.settings["policy"]["verify_remaining"])
                self.assertEqual({k:v.settings["policy"][k] for k in flags},flags)
        self.assertNotIn("observation_reduction",self.options)

    def test_waiting_does_not_close_later_ordering(self):
        def offers(**opt):
            tours={self.p.route({},b,False) for b in self.p.active_bits({})}
            return candidates(self.p,("S1",),{},tours,{"D1","S2"},"S1",False,(),opt)
        all_choices=offers(return_sweep=True)
        self.assertTrue(any(c.later for c in all_choices))
        self.assertEqual(offers(return_sweep=True,keep_pending_order=True),
                         tuple(c for c in all_choices if not c.later))
        self.assertEqual(offers(return_sweep=True,keep_released_order=True),all_choices)
        q=order_released(self.p,{},False,SimpleNamespace(at="S1"),None,None,
                  dict(keep_released_order=True),ready=(),until=float("inf"))
        self.assertEqual((q["selected"],q["why"]),("hold-order","fixed-after-release"))

    def test_fixed_controls_do_not_guess_the_result(self):
        site=("S1",)
        p,g,late=Prefix("P",("D1",)),Prefix("G",("S2",)),Prefix("G",("S2",),True,("D2","D1"))
        cases=((site,("S2",)),(site,("D1",),("S2",)))
        menu={p:cases,g:cases,late:cases}
        self.assertIs(permitted(menu,"forward-first",site),late)
        self.assertIs(permitted(menu,"necessary",site),late)
        self.assertIs(permitted(menu,"local-first",site),p)
        optional={p:cases,g:((site,("S2",)),(site,("D1",)))}
        self.assertIsNone(permitted(optional,"necessary",site))
        self.assertIsNone(permitted({Prefix("P+G",("D1","S2")):cases},"local-first",site))
        with self.assertRaises(ValueError):
            permitted(menu,"unknown",site)
        with self.assertRaises(ValueError):
            permitted({p:((("S3",),),)},"local-first",site)

    def test_late_pricing_never_changes_a_pending_action(self):
        r=dict(task=84,missing=1,thin=0,arm="forward-first",elapsed=31.,travel=15.,
                legs="S2 S1 S3 D1 H".split(),observed=[["S2"],["S1"],["D1"]],
                pending_actions=["S1","S3"],decisions_live=[dict(seen={"S1":True},selected="W")])
        old={("H","S2"):1.,("S2","S1"):2.,("S1","S3"):3.,("D1","H"):4.}
        now={("S3","D1"):7.}
        v=corrected(r,old,now)
        self.assertEqual((v["travel"],v["elapsed"]),(17.,33.))
        self.assertFalse(changed((v,r),("legs","observed","pending_actions")))
        with self.assertRaises(ValueError):
            corrected(dict(r,pending_actions=["S1","D1"]),old,now)
        with self.assertRaises(ValueError):
            corrected(dict(r,elapsed=719.),old,now)
