"""Same information, one changed prefix, no reuse of unobserved truth."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from scripts.flexed_v8_shared_clock import ClockBook
from scripts.flexed_v8_last_window import PACE
from scripts.flexed_v8_window_control import mission
from scripts.flexed_v8_opportunity_bounds import statistic
from test_flexed_v8_prefix_history import row
from test_flexed_v8_scalar_loop import history


class Mechanism(TestCase):
    def scene(self,scope,overlap="ordinary",bits=(True,True,False,False),mode="current",
              extra=None,watch=None,site="S2",tape=None):
        series=[row(i,t=5.) for i in range(5)]
        bank=dict(history(),stage_bank=dict(series=series,legs=[]))
        motion=[dict(scene="equipment",source="H",target="H",kind="photo",median_s=.28,
                     high_s=.36,layouts=5,indirect=0)]
        offer=dict(action={"type":"move","goal":"S1"},records=[],work=dict(coverage="all",
             detail_if=dict(field="cracked",op="eq",value=True),finish="H"))
        with ExitStack() as stack:
            stack.enter_context(patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h))
            stack.enter_context(patch("scripts.flexed_v8_field_protocol.calibrate",
                                    lambda cfg,h,m:dict(h,identity_bank={})))
            counts=stack.enter_context(scope.apply(site,mode))
            v=mission(85,bits,overlap,bank,motion,site,mode,offer=offer,
                      extra=extra,tape=tape,monitor=watch)
            return v,counts

    def test_future_bit_cannot_change_a_cached_prefix_or_serve_as_evidence(self):
        b=ClockBook(85,"ordinary")
        yes,_=self.scene(b,mode="local")
        no,q=self.scene(b,bits=(True,False,False,False),mode="local")
        self.assertEqual(yes["decisions"],no["decisions"])
        self.assertGreater(q["paired"],0)
        self.assertIn("D2",yes["question_order"].split())
        self.assertNotIn("D2",no["question_order"].split())
        self.assertEqual(yes["calls"],no["calls"]+1)
        wait,_=self.scene(b,mode="wait")
        self.assertFalse(wait["started"])
        self.assertEqual(yes["primary_at"],wait["primary_at"])

    def test_observed_clock_includes_no_wait_for_motion_after_reply(self):
        b=ClockBook(85,"ordinary")
        paid=[]
        def audit(events,cam):
            paid.extend((q["step"],q["residual"]) for q in events
                        if q["event"]=="completed-primary-service")
        tape=((2.,1.),(7.,2.),(3.,1.),(9.,2.))
        v,_=self.scene(b,mode="local",extra=PACE["recent"],tape=tape,watch=audit)
        self.assertEqual([x for j,x in paid],[1.,5.,2.,7.])
        self.assertEqual(v["past_clocks"],4)
        zero,_=self.scene(ClockBook(85,"no-window"),overlap="no-window",extra=PACE["recent"])
        self.assertEqual((zero["G"],zero["P"],zero["past_clocks"]),(0,0,0))

    def test_disallow_live_or_mixed_world_clock_reuse(self):
        b=ClockBook(85,"ordinary")
        f=NS(robot=NS(flight=NS()))
        with self.assertRaises(ValueError):
            b.inputs(f,{},None,None,(),"S1","wait")

    def test_hindsight_exceeds_every_causal_action_if_it_needs_the_reply(self):
        cases={}
        for first in ("0","1"):
            key=85,"short",first+"000"
            cases[key]={}
            for action in ("current","wait","forward","continue","local"):
                time=(6. if first=="1" else 14.) if action=="local" else 10.
                cases[key][action]=dict(elapsed=time,local_shot=0,adopted=0,second="")
        answer=statistic(cases,{k:.5 for k in cases},"S1")
        self.assertEqual((answer["prefix_s"],answer["known_clock_s"],answer["oracle_s"]),(0.,0.,2.))
