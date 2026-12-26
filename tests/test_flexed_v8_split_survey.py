"""Black-box checks of scheduling, shape identity and the enrollment boundary."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from research.flexed_v8.split_survey import cases,price,residual
from research.flexed_v8.paired_choice import Plan
from research.flexed_v8.release_context import gate,measure,predict,comparisons
from scripts.flexed_v8_segment_limits import thresholds
from scripts.flexed_v8_split_gate import evaluate,passed
from scripts.flexed_v8_split_resume import position
from scripts.flexed_v8_split_protocol import admission,choose,PLACES
from test_flexed_v8_scalar_loop import history
from scripts.flexed_v8_split_rehearsal import *
from scripts.flexed_v8_split_calibration import prepare

def fakes(sensor,*,each=6.,joint=7.,front=5.,setup=1.):
    def panel(i):
        sites=[("S%d"%j,"p%d"%j,"h%d"%j) for j in range(1,5)]
        def turn(sources,length):
            return dict(shape=shape(sensor,sensor.first),field=sensor.first,block="sim-%d"%i,side="S",
                       scope="instrument",sources=sources,duration=length,write_s=setup,status="complete",
                       answers=[bool(int(k[1:])<=i) for k,_,_ in sources])
        return [("A",turn([s],each)) for s in sites]+[("B",turn(sites[:3],front)),("C",turn(sites,joint))]
    return prepare({i:sensor for i in range(4)},{i:panel(i) for i in range(4)})


class Cuts(TestCase):
    def test_all_continuations_preserve_duties_including_ties(self):
        p=Plan(tuple("S1 S2 S3 S4".split()),tuple("D4 D3 D2 D1".split()),False,False,
                True,True,True,False,(),"epoch",gated=True,width_implicit=True)
        for cut,c in product((1,2,3),(True,False)):
            v=replace(p,split_at=cut,collective=c)
            u=replace(p,collective=c,batch=True)
            for w in v.active_bits({}):
                a=v.route({},w,True)
                self.assertEqual(a[:2],(v.order[:cut],v.order[cut:]))
                self.assertEqual(a[2:],u.route({},w,False)[1:])
        for flag in [dict(batch=True),dict(named=True),dict(combine_follow=True),
                     dict(advance=False),dict(finish=False),dict(delay=False),dict(width_implicit=False)]:
            with self.assertRaises(ValueError):
                replace(p,split_at=3,**flag)
        for cut in (True,1.5,-1,4):
            with self.assertRaises(ValueError):
                replace(p,split_at=cut)

    def test_same_s4_service_is_estimated_once(self):
        schema=controls(study(85))["inspection"]
        x=fakes(schema)
        self.assertEqual(len(x["scalar_bank"]["services"]),20)
        def ready(s=True):
            return cases(x["split_history"],schema,("S1","S2","S3","S4"),3,45.,scalar=s)[0]
        self.assertFalse(ready(False))
        self.assertEqual(len(ready()),4)
        x["split_history"][0]["split"]["duration"][1]+=.001
        self.assertFalse(ready())

    def test_contract_conflict_and_source_partial_veto(self):
        schema=controls(study(82))["inspection"]
        rows=fakes(schema)["split_history"]
        def ok(changed):
            return cases(changed,schema,rows[0]["order"],3,45.,scalar=True)[0]
        self.assertEqual(len(ok(rows)),4)
        for edit in (dict(agree=False),dict(shared_last=False),dict(bound=False)):
            self.assertFalse(ok([dict(rows[0],**edit)]+rows[1:]))
        self.assertFalse(ok(rows+rows[:1]))
        bad=deepcopy(rows)
        bad[2]["joint"]["status"]="timeout"
        self.assertFalse(ok(bad))
        bad=deepcopy(rows)
        bad[1]["split"]["values"][0]=not bad[1]["split"]["values"][0]
        self.assertFalse(ok(bad))

    def test_short_postwrite_interval_cannot_be_credited(self):
        opts=dict(min_rows=4,resamples=8,margin=.25,compute_ms=40)
        rows=fakes(controls(study(85))["inspection"],each=5.,joint=8.5,front=6.)["split_history"]
        for v in rows:
            v["each"]["write_s"]=[2.,2.,2.,2.]
            v["split"]["write_s"]=[1.,2.]
        rows[0]["split"]["duration"][0]=1.2
        self.assertIsNone(residual(rows,4.,0.,opts))
        self.assertIsNone(residual(rows,4.,.3,opts))
        result=price(rows,dict(full=[4.]*3,motion=[4.]*3),3,0.,0.,opts)
        self.assertEqual(result["selected"],"keep")
        self.assertLess(result["scores"]["split"]["gain_s"],0.)

    def test_grouped_last_response_can_hide_more_travel(self):
        rows=fakes(controls(study(85))["inspection"],each=5.,joint=9.,front=6.)["split_history"]
        for v in rows:
            v["each"]["write_s"]=[3.7]*4
            v["split"]["write_s"]=[1.,3.7]
        opts=dict(min_rows=4,resamples=8,margin=.25,compute_ms=40)
        def score(terminal):
            return price(rows,dict(full=[4.]*3,motion=[4.]*3),3,0.,0.,opts,terminal_credit=terminal)
        self.assertEqual(score(False)["selected"],"split")
        self.assertEqual(score(True)["selected"],"keep")

    def demo(self,mode,nums=(False,True,True,False),**prices):
        schema=controls(study(85))["inspection"]
        h=history()
        samples=fakes(schema,**prices)
        motion=[dict(scene="equipment",source="H",target="H",kind="photo",
                     median_s=.3,high_s=.36,layouts=4,indirect=0)]
        offer=dict(action={"type":"move","goal":"S1"},records=[],work=dict(coverage="all",
                   detail_if=dict(field="cracked",op="eq",value=True),finish="H"))
        with patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h), \
                patch("scripts.flexed_v8_field_protocol.calibrate",lambda cfg,h,m:dict(h,identity_bank={})):
            return mission(85,nums,"ordinary",mode,offer,h,samples,samples["split_history"][0],motion)

    def test_full_camera_loop_cannot_answer_for_an_unreleased_tag(self):
        for mode,width in (("each","each"),("all-four","all-four"),("three-one","three-one")):
            no=self.demo(mode,(False,)*4)
            yes=self.demo(mode,(True,)*4)
            self.assertEqual(no["width"],width)
            self.assertEqual(yes["width"],width)
            self.assertEqual((no["delivered"],yes["delivered"]),(4,8))
        self.assertEqual(self.demo("policy",each=8.,front=14.,joint=4.)["width"],"all-four")
        self.assertEqual(self.demo("policy",each=3.,front=14.,joint=13.)["width"],"each")


class Context(TestCase):
    def test_surrogate_threshold_matches_explicit_service_schedule(self):
        rows=fakes(controls(study(82))["inspection"],each=4.,joint=7.)["split_history"]
        line=rows[0]
        for u in (0.,1.1,3.1):
            for ds in ([4.,3.,2.],[1.,6.,5.]):
                r=thresholds(line["each"],line["joint"],ds,u)
                v=min(r["separate"],r["joint"])-.29
                for t in (u+.01,u+1.,u+3.,u+5.,u+9.):
                    self.assertEqual(t<r["two_two"],max(t-sum(ds[1:]),u)+t<v)
                    self.assertEqual(t<r["three_one"],max(t-ds[-1],u)+4.<v)
                    self.assertEqual(t<r["one_three"],max(4.-sum(ds),1.)+t<v)

    def test_operator_and_site_cutoff_are_observable(self):
        self.assertEqual([gate(controls(study(i))["inspection"]) for i in (81,82,83,85,86,87)],
                         ["row","local","local","local","independent","row"])
        with self.assertRaises(ValueError):
            gate(controls(study(84))["inspection"])
        s=controls(study(85))["inspection"]
        rows=list(measure(i,s,v,(4.,4.,4.)) for i,v in enumerate(fakes(s)["scalar_bank"]["series"]))
        data=[next(it) for it in rows]
        target=replace(data[-1],position=11)
        self.assertEqual(predict(data,target,"release")["blocks"],4)
        self.assertIsNone(predict(data,replace(target,release="row"),"release")["wall"])
        self.assertIsNotNone(predict(data,replace(target,release="row"),"field")["wall"])
        for bad in (data+[target],data+data[-1:]):
            with self.assertRaises(ValueError):
                list(comparisons(bad,[target]))

    def test_stage_gate_requires_every_accepted_judgment_and_complete_controls(self):
        from scripts.flexed_v8_split_calibration import REGISTRATION
        q=dict(eligible=True,blocks=4,services=24,valid=44,measured=44,correct=44,agreement=4)
        record=dict(registration=REGISTRATION,spent=1076,quality={"cracked":q,"blocked":dict(q,eligible=False)})
        self.assertEqual(passed(record),["cracked"])
        q["correct"]=43
        with self.assertRaises(ValueError):
            passed(record)
        with self.assertRaises(ValueError):
            evaluate([],{"blocked":["A","B","C","D"]})
        self.assertFalse(evaluate([],{})[0]["eligible"])
        self.assertNotEqual(position(24).parent,position(25).parent)

    def test_budget_guards_do_not_reopen_old_jobs(self):
        v=[(n,m,"new",0) for n in PLACES for m in choose(n)["order"]]
        self.assertEqual(admission(v)["available"],168)
        with self.assertRaises(RuntimeError):
            admission(v,v[1][:2])
        with self.assertRaises(ValueError):
            admission(v[:1]+v[2:])
        with self.assertRaises(ValueError):
            choose(88)
        v[0]=(v[0][0],v[0][1],"active",1)
        with self.assertRaises(RuntimeError):
            admission(v,v[0][:2],worker=True)
