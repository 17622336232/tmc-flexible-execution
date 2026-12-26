"""Full conditional histories for the unaltered next mandatory job."""
from copy import deepcopy
from dataclasses import replace
from math import inf
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.prefix_history import applicable,conditional
from research.flexed_v8.conditional_choice import Prefix
from scripts.flexed_v8_retained_control import one
from scripts.flexed_v8_calibrated_follow import independent,overlaid,causal
from scripts.flexed_v8_field_protocol import controls,study
from test_flexed_v8_paired import P
from test_flexed_v8_scalar_loop import history


def row(i,t=10.,values=(False,False,False,True)):
    a=dict(scope="instrument",duration=[t]*4,write_s=[1.]*4,status="complete",values=list(values),
            observations=[dict(scope="instrument",status="complete",outcome=[v]) for v in values])
    return dict(field="cracked",block=str(i),disagreement=False,each=[a],together=[])


def cell(series,mask=(1,1,1,1),arm='order',clock=8.,*,joint=True,**kw):
    motion=[dict(scene='equipment',source="H",target="H",kind="photo",
                 median_s=.28,high_s=.36,layouts=5,indirect=0)]
    p=dict(action={"type":"move","goal":"S1"},records=[],work=dict(coverage="all",
           detail_if=dict(field="cracked",op="eq",value=True),finish="H",**kw))
    with patch('scripts.flexed_v8_material_protocol.mission_costs',lambda cfg,h:h), \
            patch('scripts.flexed_v8_field_protocol.calibrate',lambda cfg,h,m:dict(h,identity_bank={})), \
            patch('scripts.flexed_v8_retained_control.entry',return_value=p), \
            patch('scripts.flexed_v8_retained_control.prior',return_value=history()):
        return one(85,tuple(map(bool,mask)),((clock,1.),)*4,arm,{},motion,constructed=True,
            decision_history=dict(stage_series=series),custom=dict(support_groups=True,prefix_history=joint))


class Conditional(TestCase):
    def setUp(self):
        config=controls(study(85))
        self.plan=replace(P,gated=True,combine_follow=True)
        self.sensor=config["inspection"]
        self.settings=dict(config["policy"],support_groups=True,prefix_history=True,compute_ms=100.)
        self.data=[row(i,t=5.+i) for i in range(5)]

    def infer(self,known,age=0.,until=inf):
        return conditional(self.plan,known,self.sensor,self.data,age,self.settings,until,written=True)

    def test_rank_and_sign_are_one_unit_with_the_service_clock(self):
        self.data[0]=row(0,t=15.,values=(False,True,False,True))
        groups,info=self.infer(dict(S1=False))
        self.assertEqual((info["rank"],info["matched"]),(2,5))
        pair=next(v for v in groups["empirical"] if v.block=="0")
        self.assertEqual((pair.duration,pair.outcome,pair.context),(14.,(True,),(2,)))
        self.assertEqual(self.infer(dict(S1=False,S2=True))[1]["matched"],1)
        self.assertFalse(self.infer(dict(S1=True))[0])
        self.assertFalse(self.infer({},age=6.)[0])
        self.assertFalse(self.infer({},until=0.)[0])

    def test_repeat_no_extra_mass_or_missing_as_negative(self):
        self.data[0]["each"]*=2
        panels,info=self.infer({})
        self.assertEqual(info["matched"],5)
        self.assertEqual(sum(s.weight for s in panels["empirical"]),5.)
        self.data[0]["disagreement"]=True
        blocks,detail=self.infer({})
        self.assertEqual(detail["incomplete"],2)
        self.assertEqual([v.context for v in blocks["empirical"] if v.block=="0"],[(),()])
        self.data.append(deepcopy(self.data[1]))
        self.assertRaises(ValueError,self.infer,{})

    def test_no_unmeasured_current_recovery_credit(self):
        bad=self.data[1]["each"][0]
        bad["status"]="unresolved"
        bad["observations"][0].update(status="unresolved",outcome=[])
        self.assertEqual(self.infer({})[1]["status"],"uncertain-recovery")
        bad["observations"][0].update(status="timeout")
        self.assertEqual(self.infer({},age=5.)[1]["ambiguous"],1)
        bad["observations"][0].update(status="complete",outcome=[False])
        bad["write_s"][0]=None
        self.assertEqual(self.infer({})[1]["status"],"missing-write")

    def test_a_late_controller_handoff_never_removes_the_early_job(self):
        self.data[-1]["each"][0]["observations"][-1]["scope"]="controller"
        groups,info=self.infer({})
        self.assertEqual((info["rows"],info["matched"],info["incomplete"]),(5,4,1))
        old=next(v for v in groups["empirical"] if v.block=="4")
        self.assertEqual((old.duration,old.context),(8.,()))

    def test_unknown_or_sparse_group_never_earns_positive_time(self):
        from research.flexed_v8.conditional_choice import Calendar
        from research.flexed_v8.scalar_read import shape
        from types import SimpleNamespace as NS
        self.settings.update(scalar_camera=True)
        sensor=self.sensor
        sig=shape(sensor,sensor.second)
        group=("D1","D2")
        for count in (0,1,3,4,5):
            rows=[dict(shape=sig,field=sensor.second,n=2,status="complete",duration=5.,
                       write_s=.5,block=str(j)) for j in range(count)]
            comps=[dict(shape=sig,agree=True,each=[{},{}],block=r["block"]) for r in rows]
            prior=dict(camera_shapes={sensor.second:sig},two_views=rows*2,detail_pairs=comps)
            def risk():
                x=Calendar(self.plan,sensor,None,NS(shots=[.2],prior=prior),self.settings,0.)
                return x.exposure_risk((group,))
            self.assertEqual(risk(),float(count<4))
            prior["detail_pairs"]=[]
            self.assertEqual(risk(),1.)

    def test_options_never_create_a_new_route_or_weaken_permissions(self):
        p=self.plan
        paths=tuple(p.route({},w,True) for w in p.active_bits({}))
        move=Prefix("G",("S2",),True)
        def allowed(x=move,tour=paths):
            return applicable(p,("S1",),{},x,paths,tour,self.settings)
        self.assertTrue(allowed())
        self.assertFalse(allowed(Prefix("P",("D1",),True)))
        self.assertFalse(allowed(Prefix("G",("S3",),True)))
        self.assertFalse(allowed(tour=paths[:-1]))

    def test_only_mandatory_next_before_the_real_release(self):
        x=cell(self.data,(0,0,0,1))
        y=cell(self.data,(0,0,0,1),joint=False)
        self.assertEqual((x["joint_prefix"],y["joint_prefix"]),(3,0))
        self.assertGreater(y["elapsed"],x["elapsed"])
        self.assertEqual((x["evidence"],x["calls"]),(y["evidence"],y["calls"]))
        # A changed sign blocks later uses of the same cohort.
        later=cell(self.data)
        self.assertEqual(later["joint_prefix"],1)
        self.assertFalse(later["remote"])
        self.assertGreater(later["unsupported"],0)
        # The opposite experience changes the *first* decision too.
        pressure=cell([row(i,values=(True,)*4) for i in range(6)])
        self.assertFalse(pressure["joint_prefix"])


class TimingSupport(TestCase):
    def test_all_four_decisions_have_the_same_visible_prefix(self):
        import itertools
        values=[]
        for bits in itertools.product("01",repeat=4):
            word="".join(bits)
            values.append(dict(mode="cold",group=82,arm="joint",clock=1,mask=word,
                               decisions=[word[:i] for i in range(4)]))
        self.assertEqual(causal(values),15)
        for rank in range(4):
            broken=deepcopy(values)
            broken[-1]["decisions"][rank]="future"
            self.assertRaises(ValueError,causal,broken)

    def test_per_layout_weight_and_hop_role(self):
        def one(t,legs,c):
            return dict(kind="move",source="D1",target="D3",seconds=t,legs=legs,circuit=c)
        raw=dict(a=dict(scene="equipment",calls=0,intervals=[one(2,1,1),one(8,1,2)]),
                 b=dict(scene="equipment",calls=0,intervals=[one(9,2,1)]))
        full,=independent(raw)
        cold,=independent(raw,True)
        self.assertEqual((full["median_s"],full["layouts"],full["indirect"]),(7.,2,1))
        self.assertEqual(cold["median_s"],5.5)
        old=[dict(full,layouts=5,median_s=7.7)]
        self.assertEqual(overlaid(old,[full],"backfill"),old)
        self.assertEqual(overlaid(old,[full],"fresh"),[full])
        self.assertRaises(ValueError,overlaid,old*2,[full],"fresh")
